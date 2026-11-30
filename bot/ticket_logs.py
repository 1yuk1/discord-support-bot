"""Журналирование тикетов: дублирование в SQLite + атомарные JSON для выгрузки в zip-архивы.

Каждый открытый тикет пишется в SQLite (таблица ticket_entries) и синхронизируется
с logs/active/ticket-<channel_id>.json через атомарную замену .tmp-файла.
При удалении канала лог привычно переезжает в zip-архив logs/archives/<категория>/,
а временные записи закрытого тикета очищаются из SQLite.
"""

from datetime import datetime
import json
from pathlib import Path
import time
import zipfile

from bot import settings
from bot.logging_setup import log_exception, logger
from bot.storage import get_storage
from bot.text_utils import sanitize_filename_part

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

    log_data = load_log(channel)
    log_data.append(entry)
    save_log(channel, log_data)

    try:
        default_active = (Path(settings.LOGS_PATH) / "active").resolve()
        if Path(settings.LOG_ACTIVE_DIR).resolve() == default_active:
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
    try:
        arcname = log_path.name
        with zipfile.ZipFile(archive_path, "a", zipfile.ZIP_DEFLATED) as archive:
            if arcname in archive.namelist():
                arcname = f"{log_path.stem}-{int(time.time())}.json"
            archive.write(log_path, arcname=arcname)
        log_path.unlink(missing_ok=True)
        return archive_path
    except (OSError, zipfile.BadZipFile) as exc:
        log_exception(
            "Не удалось заархивировать лог тикета",
            exc,
            file=str(log_path),
            archive=str(archive_path),
        )
        return None


def archive_closed_ticket(channel) -> None:
    """Архивирует лог закрытого тикета при удалении канала."""
    if not settings.LOG_ARCHIVE_ENABLED:
        return

    channel_id = getattr(channel, "id", None)
    log_path = get_log_path(channel)
    if not log_path.exists() and isinstance(channel_id, int):
        # Страховка: если JSON-файл отсутствовал, но записи есть в SQLite — материализуем перед упаковкой
        entries = load_log(channel)
        if entries:
            save_log(channel, entries)

    if not log_path.exists():
        return

    channel_name = getattr(channel, "name", "") or ""
    category = resolve_category(channel_name)
    date_key = datetime.now().strftime(settings.LOG_ARCHIVE_DATE_FORMAT)

    archive_path = _move_log_into_archive(log_path, category, date_key)
    if archive_path:
        if isinstance(channel_id, int):
            try:
                default_active = (Path(settings.LOGS_PATH) / "active").resolve()
                if Path(settings.LOG_ACTIVE_DIR).resolve() == default_active:
                    get_storage().delete_ticket_entries(channel_id)
            except Exception:
                pass
        logger.info(
            "Тикет заархивирован | channel_id=%s | category=%s | archive=%s",
            getattr(channel, "id", "unknown"),
            category,
            archive_path,
        )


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
            stem_id = log_path.stem.replace("ticket-", "")
            if stem_id.isdigit():
                try:
                    default_active = (Path(settings.LOGS_PATH) / "active").resolve()
                    if Path(settings.LOG_ACTIVE_DIR).resolve() == default_active:
                        get_storage().delete_ticket_entries(int(stem_id))
                except Exception:
                    pass
            logger.info(
                "Safety-net архивирование | file=%s | category=%s",
                log_path.name,
                category,
            )

    if archived:
        logger.info("Заархивировано брошенных логов: %s", archived)
