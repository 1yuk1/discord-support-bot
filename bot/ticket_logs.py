"""Журналирование тикетов: дублирование в SQLite + атомарные JSON для выгрузки в zip-архивы.

Каждый открытый тикет пишется в SQLite (таблица ticket_entries) и синхронизируется
с logs/active/ticket-<channel_id>.json через атомарную замену .tmp-файла.
При удалении канала лог привычно переезжает в zip-архив logs/archives/<категория>/,
а временные записи закрытого тикета очищаются из SQLite.
"""

from datetime import datetime
from collections import Counter
import json
import shutil
import threading
import tempfile
from pathlib import Path
import time
import zipfile

from bot import settings
from bot.logging_setup import log_exception, logger
from bot.storage import get_storage
from bot.text_utils import sanitize_filename_part

_log_lock = threading.RLock()
_ACTIVE_LOG_GLOB = "ticket-*.json"


def ensure_directories() -> None:
    for path in (settings.LOGS_PATH, settings.LOG_ACTIVE_DIR, settings.LOG_ARCHIVE_DIR):
        try:
            Path(path).mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            log_exception("Не удалось создать каталог логов", exc, path=str(path))


def get_log_path(channel) -> Path:
    channel_id = getattr(channel, "id", "unknown")
    return Path(settings.LOG_ACTIVE_DIR) / f"ticket-{channel_id}.json"


def resolve_category(channel_name: str) -> str:
    """Категория тикета по имени канала, из [logs.categories] в конфиге."""
    name_lower = (channel_name or "").lower()
    for category, patterns in settings.LOG_TICKET_CATEGORIES.items():
        if patterns and any(pattern in name_lower for pattern in patterns):
            return category
    return "other"


def load_log(channel) -> list[dict]:
    path = get_log_path(channel)
    if path.exists():
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return data if isinstance(data, list) else []
        except (OSError, json.JSONDecodeError) as exc:
            log_exception(
                "Не удалось прочитать лог тикета",
                exc,
                channel_id=getattr(channel, "id", "unknown"),
                file=str(path),
            )
            return []

    channel_id = getattr(channel, "id", None)
    if isinstance(channel_id, int):
        try:
            return get_storage().load_ticket_entries(channel_id)
        except Exception:
            return []
    return []


def save_log(channel, log_data: list[dict]) -> None:
    path = get_log_path(channel)
    tmp_path = path.with_suffix(".json.tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(log_data, f, ensure_ascii=False, indent=2)
        tmp_path.replace(path)
    except OSError as exc:
        log_exception(
            "Не удалось сохранить лог тикета",
            exc,
            channel_id=getattr(channel, "id", "unknown"),
            file=str(path),
        )


def append_entry(
    channel,
    user_id,
    username: str,
    message: str,
    bot_response: str | None = None,
    is_human_transfer: bool = False,
    transfer_reason: str | None = None,
    image_urls: list[str] | None = None,
) -> None:
    """Добавляет запись в SQLite и в активный файл тикета (для последующей zip-архивации)."""
    entry = {
        "timestamp": datetime.now().isoformat(),
        "channel_id": str(getattr(channel, "id", "unknown")),
        "channel_name": getattr(channel, "name", "unknown"),
        "user_id": str(user_id),
        "username": username,
        "message": message,
        "bot_response": bot_response,
        "is_human_transfer": is_human_transfer,
    }
    if transfer_reason:
        entry["transfer_reason"] = transfer_reason
    if image_urls:
        entry["image_urls"] = image_urls

    with _log_lock:
        log_data = load_log(channel)
        log_data.append(entry)
        save_log(channel, log_data)
        try:
            get_storage().append_ticket_entry(entry)
        except Exception as exc:
            log_exception("Не удалось записать событие тикета в SQLite", exc)


def _channel_name_from_log(log_path: Path) -> str:
    """Достаёт имя канала из содержимого лога для корректной категории при safety-net архивации."""
    try:
        with open(log_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError):
        return ""

    if not isinstance(data, list):
        return ""
    for entry in reversed(data):
        if isinstance(entry, dict):
            name = entry.get("channel_name")
            if name and name != "unknown":
                return str(name)
    return ""


def _archive_path_for(category: str, date_key: str) -> Path:
    category_dir = Path(settings.LOG_ARCHIVE_DIR) / sanitize_filename_part(category, "other")
    category_dir.mkdir(parents=True, exist_ok=True)

    name = settings.LOG_ARCHIVE_FILENAME_TEMPLATE.format(date=date_key, count=1)
    name = sanitize_filename_part(name, f"tickets-{date_key}.zip")
    if not name.lower().endswith(".zip"):
        name = f"{name}.zip"
    return category_dir / name


def _move_log_into_archive(log_path: Path, category: str, date_key: str) -> Path | None:
    """Кладёт лог в zip и удаляет исходник. Возвращает путь к архиву."""
    archive_path = _archive_path_for(category, date_key)
    raw_id = log_path.stem.removeprefix("ticket-")
    if not raw_id.isdigit():
        return None
    channel_id = int(raw_id)
    with _log_lock:
        try:
            db = get_storage()
            stored = db.load_ticket_entries(channel_id)
            entries = []
            if log_path.is_file():
                entries = json.loads(log_path.read_text(encoding="utf-8"))
                if not isinstance(entries, list):
                    raise ValueError("Ожидался список записей тикета")
            if not stored and not entries:
                return None

            # Either mirror can lag after an I/O failure. Preserve multiplicity.
            mirror_counts = Counter(json.dumps(e, sort_keys=True) for e in entries)
            for entry in stored:
                key = json.dumps(entry, sort_keys=True)
                if mirror_counts[key]:
                    mirror_counts[key] -= 1
                else:
                    entries.append(entry)
            entries.sort(key=lambda e: str(e.get("timestamp", "")))

            with tempfile.TemporaryDirectory(dir=archive_path.parent) as temp_dir:
                staged = Path(temp_dir) / archive_path.name
                if archive_path.exists():
                    shutil.copyfile(archive_path, staged)
                with zipfile.ZipFile(staged, "a", zipfile.ZIP_DEFLATED) as archive:
                    name = log_path.name
                    if name in archive.namelist():
                        name = f"{log_path.stem}-{time.time_ns()}.json"
                    archive.writestr(name, json.dumps(entries, ensure_ascii=False, indent=2))
                staged.replace(archive_path)
            db.delete_ticket_entries(channel_id)
            log_path.unlink(missing_ok=True)
            return archive_path
        except Exception as exc:
            log_exception("Не удалось заархивировать лог тикета", exc, file=str(log_path))
            return None


def archive_closed_ticket(channel) -> None:
    if not settings.LOG_ARCHIVE_ENABLED:
        return
    category = resolve_category(getattr(channel, "name", "") or "")
    date_key = datetime.now().strftime(settings.LOG_ARCHIVE_DATE_FORMAT)
    _move_log_into_archive(get_log_path(channel), category, date_key)


def archive_orphaned_logs() -> None:
    """Архивирует логи без активности дольше archive_safety_net_days."""
    if not settings.LOG_ARCHIVE_ENABLED or settings.LOG_ARCHIVE_SAFETY_NET_DAYS <= 0:
        return

    active_dir = Path(settings.LOG_ACTIVE_DIR)
    if not active_dir.is_dir():
        return

    cutoff = time.time() - settings.LOG_ARCHIVE_SAFETY_NET_DAYS * 24 * 3600
    archived = 0

    for log_path in sorted(active_dir.glob(_ACTIVE_LOG_GLOB)):
        try:
            modified_at = log_path.stat().st_mtime
        except OSError:
            continue
        if modified_at > cutoff:
            continue

        category = resolve_category(_channel_name_from_log(log_path))
        date_key = datetime.fromtimestamp(modified_at).strftime(
            settings.LOG_ARCHIVE_DATE_FORMAT
        )
        if _move_log_into_archive(log_path, category, date_key):
            archived += 1
            logger.info(
                "Safety-net архивирование | file=%s | category=%s",
                log_path.name,
                category,
            )

    if archived:
        logger.info("Заархивировано брошенных логов: %s", archived)
