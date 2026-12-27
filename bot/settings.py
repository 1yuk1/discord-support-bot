"""Загрузка и валидация settings.toml.

Единственный источник правды по настройкам. BASE_DIR считается от расположения
пакета, а не от cwd: иначе при запуске из другого каталога бот и indexer.py
разъезжаются по путям к базе знаний и ChromaDB.
"""

import os
import re
import sys
import tomllib
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path

BASE_DIR = Path(os.environ.get("APP_BASE_DIR") or Path(__file__).resolve().parent.parent)
SETTINGS_PATH = BASE_DIR / "settings.toml"
# Необязательный файл для ручных правок на сервере. settings.toml
# перегенерируется при каждом старте, а этот — нет.
OVERRIDE_PATH = BASE_DIR / "settings.local.toml"


def _fail(message: str) -> "None":
    """Печатает ошибку в stderr и завершает процесс."""
    print(message, file=sys.stderr)
    raise SystemExit(1)


_MISSING_SETTINGS_FILE = False


def _read_toml(path: Path, required: bool) -> dict:
    global _MISSING_SETTINGS_FILE
    if not path.exists():
        if required:
            # Не роняем интерпретатор в момент import (утилиты/тесты/CLI могут работать
            # на дефолтах), а проверяем наличие боевого конфига явно в validate_runtime_settings().
            _MISSING_SETTINGS_FILE = True
        return {}

    try:
        # utf-8-sig, а не rb: файл правят руками, и редакторы на Windows
        # дописывают BOM. tomllib на нём падает с невнятным
        # «Invalid statement at line 1», хотя содержимое корректно.
        return tomllib.loads(path.read_text(encoding="utf-8-sig"))
    except tomllib.TOMLDecodeError as exc:
        if required:
            _fail(f"{path.name} содержит синтаксическую ошибку: {exc}")
        print(f"{path.name} содержит ошибку и пропущен: {exc}", file=sys.stderr)
    except OSError as exc:
        if required:
            _fail(f"Не удалось прочитать {path.name}: {exc}")
    return {}


def _deep_merge(base: dict, override: dict) -> dict:
    """Рекурсивно накладывает override на base, не мутируя аргументы."""
    result = dict(base)
    for key, value in override.items():
        current = result.get(key)
        if isinstance(current, dict) and isinstance(value, dict):
            result[key] = _deep_merge(current, value)
        else:
            result[key] = value
    return result


def _load_config() -> dict:
    config = _read_toml(SETTINGS_PATH, required=True)
    override = _read_toml(OVERRIDE_PATH, required=False)
    if override:
        print(f"Применены ручные настройки из {OVERRIDE_PATH.name}")
        return _deep_merge(config, override)
    return config


_cfg = _load_config()


def _section(name: str) -> dict:
    value = _cfg.get(name)
    return value if isinstance(value, dict) else {}


def _require(section: str, key: str):
    value = _section(section).get(key)
    if value in (None, ""):
        if _MISSING_SETTINGS_FILE:
            return ""
        _fail(f"settings.toml: обязательный параметр [{section}].{key} не задан")
    return value


def validate_runtime_settings() -> None:
    """Проверяет наличие settings.toml и обязательных секретов непосредственно перед запуском бота."""
    if _MISSING_SETTINGS_FILE and not SETTINGS_PATH.exists():
        _fail(
            f"Файл настроек не найден: {SETTINGS_PATH}\n"
            "   На сервере он создаётся автоматически из переменных окружения.\n"
            "   Локально: заполните settings.toml по образцу из README."
        )
    if not DISCORD_TOKEN:
        _fail("settings.toml: обязательный параметр [discord].token не задан")


def _parse_id_list(value) -> list[int]:
    """Принимает int, список или строку с запятыми. Нули и мусор отбрасывает."""
    if value is None:
        return []

    raw_items: list = []
    if isinstance(value, bool):
        return []
    if isinstance(value, int):
        raw_items = [value]
    elif isinstance(value, list):
        raw_items = value
    elif isinstance(value, str):
        raw_items = value.split(",")

    result: list[int] = []
    for item in raw_items:
        if isinstance(item, bool):
            continue
        if isinstance(item, int):
            parsed = item
        else:
            stripped = str(item).strip()
            if not stripped:
                continue
            try:
                parsed = int(stripped)
            except ValueError:
                continue
        if parsed != 0 and parsed not in result:
            result.append(parsed)
    return result


def parse_duration_string(value: str | int | float | timedelta) -> timedelta:
    """Парсит строку длительности (напр. '10s', '1m', '10m', '1h', '1d', '30d') в timedelta."""
    if isinstance(value, timedelta):
        return value
    if isinstance(value, (int, float)):
        return timedelta(seconds=float(value))
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Некорректный формат длительности: {value!r}")
    
    text = value.strip().lower()
    match = re.fullmatch(r"^(\d+(?:\.\d+)?)\s*([smhd])$", text)
    if not match:
        raise ValueError(f"Некорректная длительность '{value}', ожидается формат вида '30s', '5m', '2h', '7d'")
    
    num_str, unit = match.groups()
    num = float(num_str)
    if unit == "s":
        return timedelta(seconds=num)
    elif unit == "m":
        return timedelta(minutes=num)
    elif unit == "h":
        return timedelta(hours=num)
    elif unit == "d":
        return timedelta(days=num)
    raise ValueError(f"Неизвестная единица измерения времени: '{unit}'")


def parse_durations_list(value) -> list[timedelta]:
    """Парсит список или строку с длительностями в list[timedelta]."""
    if value is None:
        return []
    raw_list = []
    if isinstance(value, (str, int, float, timedelta)):
        if isinstance(value, str) and "," in value:
            raw_list = value.split(",")
        else:
            raw_list = [value]
    elif isinstance(value, (list, tuple)):
        raw_list = list(value)
    
    result = []
    for item in raw_list:
        if isinstance(item, str) and not item.strip():
            continue
        result.append(parse_duration_string(item))
    return result


def _as_path(raw: str, default: str) -> str:
    """Относительные пути разрешаются от BASE_DIR, абсолютные остаются как есть."""
    candidate = Path(str(raw or default))
    return str(candidate if candidate.is_absolute() else BASE_DIR / candidate)


# ── Discord & Permissions ───────────────────────────────────────────────────
_discord_cfg = _section("discord")
_admins_cfg = _section("admins")
DISCORD_TOKEN: str = _require("discord", "token")
COMMAND_PREFIX: str = _discord_cfg.get("command_prefix", "!")
TICKET_CATEGORY_IDS: list[int] = _parse_id_list(
    _discord_cfg.get("ticket_category_ids", _discord_cfg.get("ticket_category_id"))
)
TICKET_EXCLUDED_CATEGORY_IDS: list[int] = _parse_id_list(
    _discord_cfg.get("excluded_category_ids", _discord_cfg.get("ticket_excluded_category_ids"))
)
BOT_ROLE_IDS: list[int] = _parse_id_list(
    _discord_cfg.get("bot_role_ids", _discord_cfg.get("bot_role_id"))
)
IGNORED_ROLE_IDS: list[int] = _parse_id_list(_discord_cfg.get("ignored_role_ids"))
ADMIN_ROLE_IDS: list[int] = _parse_id_list(_admins_cfg.get("role_ids", _discord_cfg.get("admin_role_ids")))
ADMIN_USER_IDS: list[int] = _parse_id_list(_admins_cfg.get("user_ids", _discord_cfg.get("admin_user_ids")))
BOT_REPLY_FOOTER: str = _discord_cfg.get(
    "reply_footer",
    "Этот бот только обучается, поэтому может неправильно отвечать на вопросы. "
    "Чтобы позвать человека, напишите: позови человека",
)

# ── AI ───────────────────────────────────────────────────────────────────────
_ai_cfg = _section("ai")
EMBEDDING_MODEL: str = _ai_cfg.get("embedding_model", "intfloat/multilingual-e5-large-instruct")
EMBEDDING_MODEL_TYPE: str = _ai_cfg.get("embedding_model_type", "e5-instruct")
SEARCH_TOP_K: int = int(_ai_cfg.get("search_top_k", 2))
AI_REQUEST_TIMEOUT_SECONDS: int = int(_ai_cfg.get("request_timeout_seconds", 90))
AI_MAX_CONCURRENT_REQUESTS: int = int(_ai_cfg.get("max_concurrent_requests", 2))
AI_TEMPERATURE: float = float(_ai_cfg.get("temperature", 0.3))
AI_MAX_TOKENS: int = int(_ai_cfg.get("max_tokens", 1024))
CIRCUIT_BREAKER_COOLDOWN_SECONDS: int = int(_ai_cfg.get("circuit_breaker_cooldown_seconds", 600))
CIRCUIT_BREAKER_THRESHOLD: int = int(_ai_cfg.get("circuit_breaker_threshold", 3))
IMAGE_DOWNLOAD_TIMEOUT_SECONDS: int = int(_ai_cfg.get("image_download_timeout_seconds", 30))
IMAGE_MAX_BYTES: int = int(_ai_cfg.get("image_max_bytes", 8 * 1024 * 1024))
IMAGE_MAX_PER_REQUEST: int = int(_ai_cfg.get("image_max_per_request", 2))
IMAGE_DETAIL: str = str(_ai_cfg.get("image_detail", "auto")).strip().lower()

_openrouter_cfg = _ai_cfg.get("openrouter")
_openrouter_cfg = _openrouter_cfg if isinstance(_openrouter_cfg, dict) else {}
OPENROUTER_API_KEY: str = _openrouter_cfg.get("api_key", "")
OPENROUTER_MODEL: str = _openrouter_cfg.get("model", "")
OPENROUTER_API_URL: str = _openrouter_cfg.get("api_url", "https://openrouter.ai/api/v1")
OPENROUTER_SITE_URL: str = _openrouter_cfg.get("site_url", "")
OPENROUTER_APP_NAME: str = _openrouter_cfg.get("app_name", "SinusSMP Support Bot")
OPENROUTER_USE_PROXY: bool = bool(_openrouter_cfg.get("use_proxy", True))
OPENROUTER_REASONING_EFFORT: str = str(_openrouter_cfg.get("reasoning_effort", "low")).strip().lower()

_fallback_cfg = _ai_cfg.get("fallback")
_fallback_cfg = _fallback_cfg if isinstance(_fallback_cfg, dict) else {}
FALLBACK_AI_ENABLED: bool = bool(_fallback_cfg.get("enabled", False))
FALLBACK_AI_API_KEY: str = _fallback_cfg.get("api_key", "")
FALLBACK_AI_MODEL: str = _fallback_cfg.get("model", "")
FALLBACK_AI_API_URL: str = _fallback_cfg.get("api_url", "")
FALLBACK_AI_USE_PROXY: bool = bool(_fallback_cfg.get("use_proxy", False))

# ── Proxy & Multi-Proxy Pool ────────────────────────────────────────────────
_proxy_cfg = _section("proxy")
USE_PROXY: bool = bool(_proxy_cfg.get("enabled", False))
PROXY_TYPE: str = str(_proxy_cfg.get("type", "http")).strip().lower()
PROXY_HOST: str = str(_proxy_cfg.get("host", "127.0.0.1")).strip()
PROXY_PORT: int = int(_proxy_cfg.get("port", 10808))
PROXY_USERNAME: str = str(_proxy_cfg.get("username", "")).strip()
PROXY_PASSWORD: str = str(_proxy_cfg.get("password", "")).strip()

_raw_proxy_urls = _proxy_cfg.get("urls") or _proxy_cfg.get("proxies") or []
if isinstance(_raw_proxy_urls, str):
    PROXY_URLS: list[str] = [u.strip() for u in _raw_proxy_urls.replace(";", ",").split(",") if u.strip()]
elif isinstance(_raw_proxy_urls, (list, tuple)):
    PROXY_URLS: list[str] = [str(u).strip() for u in _raw_proxy_urls if str(u).strip()]
else:
    PROXY_URLS: list[str] = []

PROXY_STRATEGY: str = str(_proxy_cfg.get("strategy", "failover")).strip().lower()
PROXY_COOLDOWN_SECONDS: int = int(_proxy_cfg.get("cooldown_seconds", 60))
DISCORD_USE_PROXY: bool = bool(_proxy_cfg.get("discord_use_proxy", False))

# ── Paths ────────────────────────────────────────────────────────────────────
_paths_cfg = _section("paths")
MODEL_CACHE_PATH: str = _as_path(_paths_cfg.get("model_cache"), "model_cache")
DB_PATH: str = _as_path(_paths_cfg.get("database"), "chroma_db")
LOGS_PATH: str = _as_path(_paths_cfg.get("logs"), "logs")
KNOWLEDGE_DIR: str = _as_path(
    os.environ.get("KNOWLEDGE_DIR") or _paths_cfg.get("knowledge"), "knowledge"
)
PROMPTS_DIR: str = _as_path(_paths_cfg.get("prompts"), "prompts")
AUTO_UPDATE_CHROMA_DB: bool = bool(_paths_cfg.get("auto_update_chroma_db", True))
# data/ — то, что бот пишет сам. Автообновление кода этот каталог не трогает,
# в отличие от knowledge/ и prompts/, которые перезаливаются из репозитория.
DATA_DIR: str = _as_path(_paths_cfg.get("data"), "data")
SQLITE_DB_PATH: str = _as_path(_paths_cfg.get("sqlite_db"), "data/bot.db")

# ── Incidents ────────────────────────────────────────────────────────────────
# Известные проблемы («сервер лежит», «не работает вход»). Живут часы-дни,
# поэтому не индексируются, а подмешиваются в системный промпт напрямую.
_incidents_cfg = _section("incidents")
INCIDENTS_ENABLED: bool = bool(_incidents_cfg.get("enabled", True))
INCIDENTS_FILE: str = _as_path(_incidents_cfg.get("file"), "data/incidents.md")

# ── Knowledge base ───────────────────────────────────────────────────────────
_kb_cfg = _section("knowledge")
CHROMA_COLLECTION_NAME: str = _kb_cfg.get("collection_name", "sinussmp_support")
CHROMA_DISTANCE_METRIC: str = _kb_cfg.get("distance_metric", "cosine")
CHROMA_DISTANCE_THRESHOLD: float = float(_kb_cfg.get("distance_threshold", 0.25))
ENABLE_HYBRID_SEARCH: bool = bool(_kb_cfg.get("hybrid_search", True))
EMBEDDING_BATCH_SIZE: int = int(_kb_cfg.get("batch_size", 32))
# Совместимость векторов: бот отказывается работать с базой, собранной другой
# моделью. Без этой проверки поиск тихо возвращает мусор.
STRICT_EMBEDDING_CHECK: bool = bool(_kb_cfg.get("strict_embedding_check", True))

# ── Developer logs ───────────────────────────────────────────────────────────
_dev_logs_cfg = _section("developer_logs")
DEV_LOG_FILENAME: str = _dev_logs_cfg.get("filename", "latest.log")
DEV_LOG_LEVEL: str = str(_dev_logs_cfg.get("level", "INFO")).upper()
DEV_LOG_MAX_BYTES: int = int(_dev_logs_cfg.get("max_bytes", 5 * 1024 * 1024))
DEV_LOG_BACKUP_COUNT: int = int(_dev_logs_cfg.get("backup_count", 5))

# ── Ticket logs ──────────────────────────────────────────────────────────────
_logs_cfg = _section("logs")
LOG_ACTIVE_DIR: str = _as_path(_logs_cfg.get("active_dir"), "logs/active")
LOG_ARCHIVE_ENABLED: bool = bool(_logs_cfg.get("archive_enabled", True))
LOG_ARCHIVE_DIR: str = _as_path(_logs_cfg.get("archive_dir"), "logs/archives")
LOG_ARCHIVE_INTERVAL_HOURS: int = int(_logs_cfg.get("archive_interval_hours", 24))
LOG_ARCHIVE_SAFETY_NET_DAYS: int = int(_logs_cfg.get("archive_safety_net_days", 7))
LOG_ARCHIVE_DATE_FORMAT: str = _logs_cfg.get("archive_date_format", "%d.%m")
LOG_ARCHIVE_FILENAME_TEMPLATE: str = _logs_cfg.get(
    "archive_filename_template", "tickets-{date}-{count}tickets.zip"
)

_categories_raw = _logs_cfg.get("categories")
_categories_raw = _categories_raw if isinstance(_categories_raw, dict) else {}
LOG_TICKET_CATEGORIES: dict[str, list[str]] = {
    category: [str(pattern).lower() for pattern in patterns]
    for category, patterns in _categories_raw.items()
    if isinstance(patterns, list)
}

# ── Rate limit ───────────────────────────────────────────────────────────────
_rate_limit_cfg = _section("rate_limit")
RATE_LIMIT_ENABLED: bool = bool(_rate_limit_cfg.get("enabled", True))
RATE_LIMIT: int = int(_rate_limit_cfg.get("global_limit", 30))
RATE_WINDOW: int = int(_rate_limit_cfg.get("global_window", 60))
CHANNEL_COOLDOWN: int = int(_rate_limit_cfg.get("channel_cooldown", 5))
DUPLICATE_CHECK_TIME: int = int(_rate_limit_cfg.get("duplicate_check_time", 5))
USER_MESSAGE_LIMIT: int = int(_rate_limit_cfg.get("user_message_limit", 3))
USER_MESSAGE_WINDOW: int = int(_rate_limit_cfg.get("user_message_window", 10))
MAX_HISTORY: int = int(_rate_limit_cfg.get("max_history", 6))
# Склейка быстрых сообщений в один запрос к AI (0 = выкл).
MESSAGE_DEBOUNCE_SECONDS: float = float(_rate_limit_cfg.get("message_debounce_seconds", 2.5))
PING_SPAM_LIMIT: int = int(_rate_limit_cfg.get("ping_spam_limit", 3))
PING_SPAM_WINDOW: int = int(_rate_limit_cfg.get("ping_spam_window", 300))

# ── Reminders ────────────────────────────────────────────────────────────────
# Напоминание персоналу, если игрок ждёт ответа слишком долго. Роли задаются
# и глобально, и по категориям: на тестовом сервере роли ticket support может
# не быть вовсе, и пинговать там нечего.
_reminders_cfg = _section("reminders")
REMINDERS_ENABLED: bool = bool(_reminders_cfg.get("enabled", True))
REMINDER_STAFF_ROLE_IDS: list[int] = _parse_id_list(_reminders_cfg.get("staff_role_ids"))
REMINDER_PING_ROLE_IDS: list[int] = _parse_id_list(_reminders_cfg.get("ping_role_ids"))
REMINDER_IDLE_HOURS: float = float(_reminders_cfg.get("idle_hours", 1))
REMINDER_REPEAT_HOURS: float = float(_reminders_cfg.get("repeat_hours", 6))
REMINDER_MAX_PER_DAY: int = int(_reminders_cfg.get("max_per_day", 3))
REMINDER_MAX_CONSECUTIVE: int = int(_reminders_cfg.get("max_consecutive", 3))
_DEFAULT_REMINDER_SCHEDULE = ["1h", "6h", "1d"]
_raw_reminder_schedule = _reminders_cfg.get("schedule", _DEFAULT_REMINDER_SCHEDULE)
try:
    REMINDER_SCHEDULE: list[timedelta] = (
        parse_durations_list(_raw_reminder_schedule)
        if _raw_reminder_schedule not in (None, "", [])
        else []
    )
except Exception:
    REMINDER_SCHEDULE = parse_durations_list(_DEFAULT_REMINDER_SCHEDULE)
REMINDER_CHECK_INTERVAL_MINUTES: int = int(_reminders_cfg.get("check_interval_minutes", 10))
REMINDER_EXCLUDED_CATEGORY_IDS: list[int] = _parse_id_list(
    _reminders_cfg.get("excluded_category_ids")
)
# static — заготовленная фраза (0 токенов); llm — текст пишет модель под тикет.
REMINDER_MESSAGE_MODE: str = str(_reminders_cfg.get("message_mode", "static")).lower()
REMINDER_HISTORY_LIMIT: int = int(_reminders_cfg.get("history_limit", 25))

# Ночное окно тишины для напоминаний
QUIET_HOURS_TIMEZONE: str = str(_reminders_cfg.get("quiet_hours_timezone", "Europe/Moscow")).strip()
QUIET_HOURS_START: str = str(_reminders_cfg.get("quiet_hours_start", "23:00")).strip()
QUIET_HOURS_END: str = str(_reminders_cfg.get("quiet_hours_end", "09:00")).strip()

_DEFAULT_REMINDER_PHRASES = [
    "Благодарим за обращение. Ваш вопрос всё ещё в работе — решение занимает "
    "чуть больше времени, чем мы рассчитывали. Спасибо за терпение.",
    "Ваш тикет не забыт: мы продолжаем разбираться с обращением. "
    "Благодарим за ожидание.",
    "Обращение всё ещё в обработке. Спасибо, что ждёте — вам ответят, "
    "как только появится свободное время.",
]
_phrases_raw = _reminders_cfg.get("phrases")
REMINDER_PHRASES: list[str] = [
    str(phrase).strip()
    for phrase in (_phrases_raw if isinstance(_phrases_raw, list) else [])
    if str(phrase).strip()
] or _DEFAULT_REMINDER_PHRASES

# ── Multi-server & Category configurations ──────────────────────────────────
@dataclass
class GuildConfig:
    """Конфигурация бота для конкретного сервера (гильдии) Discord."""

    guild_id: int | None = None
    name: str = ""

    # Роли и права (Admin / Staff / Bot / Ping)
    admin_role_ids: list[int] = field(default_factory=list)
    admin_user_ids: list[int] = field(default_factory=list)
    staff_role_ids: list[int] = field(default_factory=list)
    bot_role_ids: list[int] = field(default_factory=list)
    ping_role_ids: list[int] = field(default_factory=list)

    # Категории каналов (Whitelist / Blacklist)
    ticket_category_ids: list[int] = field(default_factory=list)  # Whitelist: нигде кроме этих
    excluded_category_ids: list[int] = field(default_factory=list)  # Blacklist: везде кроме этих

    # Модерация упоминаний
    mention_timeout_enabled: bool = True
    protected_user_ids: list[int] = field(default_factory=list)
    protected_role_ids: list[int] = field(default_factory=list)
    mention_timeout_durations: list[timedelta] = field(default_factory=list)
    mention_escalation_reset_days: int = 30
    mention_timeout_reason: str = "Запрещённый пинг участника или роли поддержки"

    # Напоминания
    reminders_enabled: bool = True
    reminder_idle_hours: float = 1.0
    reminder_repeat_hours: float = 6.0
    reminder_max_per_day: int = 3
    reminder_max_consecutive: int = 3
    reminder_schedule: list[timedelta] = field(default_factory=list)
    reminder_message_mode: str = "static"
    reminder_phrases: list[str] = field(default_factory=list)
    quiet_hours_timezone: str = "Europe/Moscow"
    quiet_hours_start: str = "23:00"
    quiet_hours_end: str = "09:00"


def _parse_servers_config(raw_cfg: dict) -> dict[int, dict]:
    """Парсит секции [servers.<guild_id>] или [guilds.<guild_id>]."""
    servers = raw_cfg.get("servers") or raw_cfg.get("guilds") or {}
    if not isinstance(servers, dict):
        return {}

    result = {}
    for key, val in servers.items():
        if not isinstance(val, dict):
            continue
        try:
            guild_id = int(str(key).strip())
            result[guild_id] = val
        except (TypeError, ValueError):
            continue
    return result


SERVERS_CONFIG: dict[int, dict] = _parse_servers_config(_cfg)


def get_guild_config(guild_id: int | None = None) -> GuildConfig:
    """Возвращает настройки для конкретного сервера (с наследованием от глобальных)."""
    server_override = SERVERS_CONFIG.get(guild_id, {}) if guild_id is not None else {}

    def pick(key: str, fallback):
        val = server_override.get(key)
        return val if val is not None else fallback

    admin_roles = _parse_id_list(pick("admin_role_ids", ADMIN_ROLE_IDS))
    admin_users = _parse_id_list(pick("admin_user_ids", ADMIN_USER_IDS))

    # Персонал: если не указан, берет staff_role_ids или ignored_role_ids
    staff_roles = _parse_id_list(pick("staff_role_ids", REMINDER_STAFF_ROLE_IDS or IGNORED_ROLE_IDS))
    if not staff_roles:
        staff_roles = list(IGNORED_ROLE_IDS)

    # Защищенные роли и пользователи для модерации упоминаний:
    # По умолчанию автоматически защищает персонал и админов!
    protected_roles = _parse_id_list(pick("protected_role_ids", MENTION_PROTECTED_ROLE_IDS))
    if not protected_roles and (staff_roles or admin_roles):
        protected_roles = list(set(staff_roles + admin_roles))

    protected_users = _parse_id_list(pick("protected_user_ids", MENTION_PROTECTED_USER_IDS))
    if not protected_users and admin_users:
        protected_users = list(admin_users)

    # Категории
    whitelist_cats = _parse_id_list(pick("ticket_category_ids", TICKET_CATEGORY_IDS))
    blacklist_cats = _parse_id_list(
        pick("excluded_category_ids", TICKET_EXCLUDED_CATEGORY_IDS)
    )

    # Длительности таймаутов
    raw_durations = pick("mention_timeout_durations", None)
    if raw_durations is not None:
        try:
            durations = parse_durations_list(raw_durations) or list(MENTION_TIMEOUT_DURATIONS)
        except Exception:
            durations = list(MENTION_TIMEOUT_DURATIONS)
    else:
        durations = list(MENTION_TIMEOUT_DURATIONS)

    raw_rem_schedule = pick("reminder_schedule", pick("schedule", None))
    if raw_rem_schedule is not None:
        try:
            rem_schedule = (
                parse_durations_list(raw_rem_schedule)
                if raw_rem_schedule not in ("", [])
                else []
            )
        except Exception:
            rem_schedule = list(REMINDER_SCHEDULE)
    else:
        rem_schedule = list(REMINDER_SCHEDULE)

    return GuildConfig(
        guild_id=guild_id,
        name=str(pick("name", "")),
        admin_role_ids=admin_roles,
        admin_user_ids=admin_users,
        staff_role_ids=staff_roles,
        bot_role_ids=_parse_id_list(pick("bot_role_ids", pick("bot_role_id", BOT_ROLE_IDS))),
        ping_role_ids=_parse_id_list(pick("ping_role_ids", pick("ping_role_id", REMINDER_PING_ROLE_IDS))),
        ticket_category_ids=whitelist_cats,
        excluded_category_ids=blacklist_cats,
        mention_timeout_enabled=bool(pick("mention_timeout_enabled", MENTION_TIMEOUT_ENABLED)),
        protected_user_ids=protected_users,
        protected_role_ids=protected_roles,
        mention_timeout_durations=durations,
        mention_escalation_reset_days=int(pick("mention_escalation_reset_days", MENTION_ESCALATION_RESET_DAYS)),
        mention_timeout_reason=str(pick("mention_timeout_reason", MENTION_TIMEOUT_REASON)),
        reminders_enabled=bool(pick("reminders_enabled", REMINDERS_ENABLED)),
        reminder_idle_hours=float(pick("reminder_idle_hours", pick("idle_hours", REMINDER_IDLE_HOURS))),
        reminder_repeat_hours=float(pick("reminder_repeat_hours", pick("repeat_hours", REMINDER_REPEAT_HOURS))),
        reminder_max_per_day=int(pick("reminder_max_per_day", pick("max_per_day", REMINDER_MAX_PER_DAY))),
        reminder_max_consecutive=int(
            pick("reminder_max_consecutive", pick("max_consecutive", REMINDER_MAX_CONSECUTIVE))
        ),
        reminder_schedule=rem_schedule,
        reminder_message_mode=str(pick("reminder_message_mode", pick("message_mode", REMINDER_MESSAGE_MODE))).lower(),
        reminder_phrases=pick("reminder_phrases", pick("phrases", REMINDER_PHRASES)) or _DEFAULT_REMINDER_PHRASES,
        quiet_hours_timezone=str(pick("quiet_hours_timezone", QUIET_HOURS_TIMEZONE)).strip(),
        quiet_hours_start=str(pick("quiet_hours_start", QUIET_HOURS_START)).strip(),
        quiet_hours_end=str(pick("quiet_hours_end", QUIET_HOURS_END)).strip(),
    )


# Переопределения по категориям: {category_id: {ключ: значение}}.
_overrides_raw = _reminders_cfg.get("categories")
_overrides_raw = _overrides_raw if isinstance(_overrides_raw, dict) else {}
REMINDER_CATEGORY_OVERRIDES: dict[int, dict] = {}
for _raw_key, _override in _overrides_raw.items():
    if not isinstance(_override, dict):
        continue
    try:
        _category_id = int(str(_raw_key).strip())
    except (TypeError, ValueError):
        continue
    REMINDER_CATEGORY_OVERRIDES[_category_id] = _override


def reminder_config_for(category_id, guild_id: int | None = None) -> dict:
    """Итоговые настройки напоминаний для категории канала с учётом сервера.

    Значения из [reminders.categories.<id>] перекрывают глобальные и серверные.
    """
    guild_cfg = get_guild_config(guild_id)
    override = REMINDER_CATEGORY_OVERRIDES.get(category_id, {})

    def pick(key: str, fallback):
        return override.get(key, fallback) if isinstance(override, dict) else fallback

    staff_roles = _parse_id_list(pick("staff_role_ids", guild_cfg.staff_role_ids))
    if not staff_roles:
        staff_roles = list(guild_cfg.staff_role_ids or IGNORED_ROLE_IDS)

    raw_cat_schedule = pick("schedule", None)
    if raw_cat_schedule is not None:
        try:
            cat_schedule = (
                parse_durations_list(raw_cat_schedule)
                if raw_cat_schedule not in ("", [])
                else []
            )
        except Exception:
            cat_schedule = list(guild_cfg.reminder_schedule)
    else:
        cat_schedule = list(guild_cfg.reminder_schedule)

    return {
        "enabled": bool(pick("enabled", guild_cfg.reminders_enabled)),
        "staff_role_ids": staff_roles,
        "ping_role_ids": _parse_id_list(pick("ping_role_ids", guild_cfg.ping_role_ids)),
        "idle_hours": float(pick("idle_hours", guild_cfg.reminder_idle_hours)),
        "repeat_hours": float(pick("repeat_hours", guild_cfg.reminder_repeat_hours)),
        "max_per_day": int(pick("max_per_day", guild_cfg.reminder_max_per_day)),
        "max_consecutive": int(pick("max_consecutive", guild_cfg.reminder_max_consecutive)),
        "schedule": cat_schedule,
        "message_mode": str(pick("message_mode", guild_cfg.reminder_message_mode)).lower(),
        "phrases": pick("phrases", guild_cfg.reminder_phrases) or _DEFAULT_REMINDER_PHRASES,
        "quiet_hours_timezone": str(pick("quiet_hours_timezone", guild_cfg.quiet_hours_timezone)).strip(),
        "quiet_hours_start": str(pick("quiet_hours_start", guild_cfg.quiet_hours_start)).strip(),
        "quiet_hours_end": str(pick("quiet_hours_end", guild_cfg.quiet_hours_end)).strip(),
    }


# ── Mention timeout ──────────────────────────────────────────────────────────
_mention_cfg = _section("mention_timeout")
MENTION_TIMEOUT_ENABLED: bool = bool(_mention_cfg.get("enabled", True))
MENTION_PROTECTED_USER_IDS: list[int] = _parse_id_list(_mention_cfg.get("protected_user_ids"))
MENTION_PROTECTED_ROLE_IDS: list[int] = _parse_id_list(_mention_cfg.get("protected_role_ids"))

_default_durations = ["1m", "10m", "1h"]
_raw_durations = _mention_cfg.get("durations", _default_durations)
try:
    MENTION_TIMEOUT_DURATIONS: list[timedelta] = parse_durations_list(_raw_durations) or parse_durations_list(_default_durations)
except Exception:
    MENTION_TIMEOUT_DURATIONS = parse_durations_list(_default_durations)

MENTION_ESCALATION_RESET_DAYS: int = int(_mention_cfg.get("escalation_reset_days", 30))
MENTION_TIMEOUT_REASON: str = str(
    _mention_cfg.get("reason", "Запрещённый пинг участника или роли поддержки")
)


# ── Server facts ─────────────────────────────────────────────────────────────
_server_cfg = _section("server")
SERVER_MIN_VERSION: str = _server_cfg.get("min_version", "1.19.4")
SERVER_MAX_VERSION: str = _server_cfg.get("max_version", "1.21.10")
SERVER_RECOMMENDED_VERSION: str = _server_cfg.get("recommended_version", "1.21.10")
SERVER_SUPPORTED_VERSIONS: str = _server_cfg.get(
    "supported_versions", f"{SERVER_MIN_VERSION}, {SERVER_MAX_VERSION}"
)
SERVER_SITE_URL: str = _server_cfg.get("site_url", "https://sinussmp.com")
SERVER_BOOSTY_URL: str = _server_cfg.get("boosty_url", "https://boosty.to/ingrog")

# Подстановки для базы знаний и системного промпта.
TEMPLATE_VARS: dict[str, str] = {
    "SERVER_MIN_VERSION": SERVER_MIN_VERSION,
    "SERVER_MAX_VERSION": SERVER_MAX_VERSION,
    "SERVER_RECOMMENDED_VERSION": SERVER_RECOMMENDED_VERSION,
    "SERVER_SUPPORTED_VERSIONS": SERVER_SUPPORTED_VERSIONS,
    "SERVER_SITE_URL": SERVER_SITE_URL,
    "SERVER_BOOSTY_URL": SERVER_BOOSTY_URL,
}

# ── Internal Server API (read-only, off by default) ─────────────────────────
_server_api_cfg = _section("server_api")
SERVER_API_ENABLED: bool = bool(_server_api_cfg.get("enabled", False))
SERVER_API_URL: str = str(_server_api_cfg.get("url", "")).strip()
SERVER_API_KEY: str = str(_server_api_cfg.get("api_key", "")).strip()
SERVER_API_USE_PROXY: bool = bool(_server_api_cfg.get("use_proxy", False))
SERVER_API_TIMEOUT_SECONDS: float = float(_server_api_cfg.get("timeout_seconds", 15.0))

# ── Runtime state ────────────────────────────────────────────────────────────
_state_cfg = _section("state")
STATE_SNAPSHOT_FILE: str = _as_path(
    _state_cfg.get("snapshot_file"), "logs/conversation_state.json"
)
STATE_SAVE_INTERVAL_SECONDS: int = int(_state_cfg.get("save_interval_seconds", 30))
STATE_TTL_SECONDS: int = int(_state_cfg.get("ttl_seconds", 7 * 24 * 60 * 60))


# ── Горячая перезагрузка ─────────────────────────────────────────────────────
# Перечитывать можно не всё. Токен и прокси участвуют в уже установленном
# соединении, пути прочитаны при старте, а смена модели эмбеддингов или имени
# коллекции на живом боте означает несовместимые векторы и тихий мусор в
# поиске — такие правки требуют рестарта.
#
# Формат: (имя переменной, секция, ключ, преобразователь, значение по умолчанию)
_HOT_RELOADABLE: tuple[tuple, ...] = (
    ("AI_TEMPERATURE", "ai", "temperature", float, 0.3),
    ("AI_MAX_TOKENS", "ai", "max_tokens", int, 1024),
    ("AI_REQUEST_TIMEOUT_SECONDS", "ai", "request_timeout_seconds", int, 90),
    ("SEARCH_TOP_K", "ai", "search_top_k", int, 2),
    ("IMAGE_MAX_BYTES", "ai", "image_max_bytes", int, 8 * 1024 * 1024),
    ("IMAGE_MAX_PER_REQUEST", "ai", "image_max_per_request", int, 2),
    ("IMAGE_DETAIL", "ai", "image_detail", lambda v: str(v).strip().lower(), "auto"),
    ("IMAGE_DOWNLOAD_TIMEOUT_SECONDS", "ai", "image_download_timeout_seconds", int, 30),

    ("TICKET_CATEGORY_IDS", "discord", "ticket_category_ids", _parse_id_list, []),
    ("TICKET_EXCLUDED_CATEGORY_IDS", "discord", "excluded_category_ids", _parse_id_list, []),
    ("BOT_ROLE_IDS", "discord", "bot_role_ids", _parse_id_list, []),
    ("IGNORED_ROLE_IDS", "discord", "ignored_role_ids", _parse_id_list, []),
    ("ADMIN_ROLE_IDS", "admins", "role_ids", _parse_id_list, []),
    ("ADMIN_USER_IDS", "admins", "user_ids", _parse_id_list, []),
    ("BOT_REPLY_FOOTER", "discord", "reply_footer", str, BOT_REPLY_FOOTER),

    ("RATE_LIMIT_ENABLED", "rate_limit", "enabled", bool, True),
    ("RATE_LIMIT", "rate_limit", "global_limit", int, 30),
    ("RATE_WINDOW", "rate_limit", "global_window", int, 60),
    ("CHANNEL_COOLDOWN", "rate_limit", "channel_cooldown", int, 5),
    ("DUPLICATE_CHECK_TIME", "rate_limit", "duplicate_check_time", int, 5),
    ("USER_MESSAGE_LIMIT", "rate_limit", "user_message_limit", int, 3),
    ("USER_MESSAGE_WINDOW", "rate_limit", "user_message_window", int, 10),
    ("MAX_HISTORY", "rate_limit", "max_history", int, 6),
    ("MESSAGE_DEBOUNCE_SECONDS", "rate_limit", "message_debounce_seconds", float, 2.5),
    ("PING_SPAM_LIMIT", "rate_limit", "ping_spam_limit", int, 3),
    ("PING_SPAM_WINDOW", "rate_limit", "ping_spam_window", int, 300),

    ("REMINDERS_ENABLED", "reminders", "enabled", bool, True),
    ("REMINDER_STAFF_ROLE_IDS", "reminders", "staff_role_ids", _parse_id_list, []),
    ("REMINDER_PING_ROLE_IDS", "reminders", "ping_role_ids", _parse_id_list, []),
    ("REMINDER_IDLE_HOURS", "reminders", "idle_hours", float, 1.0),
    ("REMINDER_REPEAT_HOURS", "reminders", "repeat_hours", float, 6.0),
    ("REMINDER_MAX_PER_DAY", "reminders", "max_per_day", int, 3),
    ("REMINDER_MAX_CONSECUTIVE", "reminders", "max_consecutive", int, 3),
    ("REMINDER_SCHEDULE", "reminders", "schedule", parse_durations_list, parse_durations_list(_DEFAULT_REMINDER_SCHEDULE)),
    ("REMINDER_MESSAGE_MODE", "reminders", "message_mode", lambda v: str(v).lower(), "static"),
    (
        "REMINDER_PHRASES",
        "reminders",
        "phrases",
        lambda v: [str(p).strip() for p in (v if isinstance(v, list) else []) if str(p).strip()] or _DEFAULT_REMINDER_PHRASES,
        _DEFAULT_REMINDER_PHRASES,
    ),
    ("REMINDER_HISTORY_LIMIT", "reminders", "history_limit", int, 25),
    (
        "REMINDER_EXCLUDED_CATEGORY_IDS",
        "reminders",
        "excluded_category_ids",
        _parse_id_list,
        [],
    ),
    ("QUIET_HOURS_TIMEZONE", "reminders", "quiet_hours_timezone", str, "Europe/Moscow"),
    ("QUIET_HOURS_START", "reminders", "quiet_hours_start", str, "23:00"),
    ("QUIET_HOURS_END", "reminders", "quiet_hours_end", str, "09:00"),

    ("MENTION_TIMEOUT_ENABLED", "mention_timeout", "enabled", bool, True),
    ("MENTION_PROTECTED_USER_IDS", "mention_timeout", "protected_user_ids", _parse_id_list, []),
    ("MENTION_PROTECTED_ROLE_IDS", "mention_timeout", "protected_role_ids", _parse_id_list, []),
    ("MENTION_TIMEOUT_DURATIONS", "mention_timeout", "durations", parse_durations_list, parse_durations_list(_default_durations)),
    ("MENTION_ESCALATION_RESET_DAYS", "mention_timeout", "escalation_reset_days", int, 30),
    ("MENTION_TIMEOUT_REASON", "mention_timeout", "reason", str, "Запрещённый пинг участника или роли поддержки"),

    ("INCIDENTS_ENABLED", "incidents", "enabled", bool, True),

    ("CHROMA_DISTANCE_THRESHOLD", "knowledge", "distance_threshold", float, 0.25),
    ("ENABLE_HYBRID_SEARCH", "knowledge", "hybrid_search", bool, True),

    ("CIRCUIT_BREAKER_COOLDOWN_SECONDS", "ai", "circuit_breaker_cooldown_seconds", int, 600),
    ("CIRCUIT_BREAKER_THRESHOLD", "ai", "circuit_breaker_threshold", int, 3),

    ("STATE_TTL_SECONDS", "state", "ttl_seconds", int, 7 * 24 * 60 * 60),

    ("SERVER_API_ENABLED", "server_api", "enabled", bool, False),
    ("SERVER_API_USE_PROXY", "server_api", "use_proxy", bool, False),
    ("SERVER_API_TIMEOUT_SECONDS", "server_api", "timeout_seconds", float, 15.0),
)

# Требуют рестарта. Список нужен, чтобы /config reload честно сказал, что
# именно не применится, вместо тихого игнорирования правки.
RESTART_REQUIRED_KEYS: tuple[str, ...] = (
    "[discord].token",
    "[proxy].*",
    "[paths].*",
    "[ai].embedding_model",
    "[ai].embedding_model_type",
    "[ai].max_concurrent_requests",
    "[ai.openrouter].*",
    "[ai.fallback].*",
    "[knowledge].collection_name",
    "[reminders].check_interval_minutes",
    "[developer_logs].*",
    "[server_api].url",
    "[server_api].api_key",
)


def reload() -> dict[str, tuple]:
    """Перечитывает settings.toml и обновляет безопасные значения.

    Возвращает {имя: (было, стало)} только по изменившимся ключам. Ошибка
    чтения файла поднимается наружу, текущие значения при этом сохраняются:
    битый конфиг не должен обрушить работающего бота.
    """
    global _cfg

    fresh = _read_toml(SETTINGS_PATH, required=False)

    if not fresh:
        raise ValueError(
            f"{SETTINGS_PATH.name} не прочитан или пуст — прежние настройки сохранены"
        )

    override = tomllib.loads(OVERRIDE_PATH.read_text(encoding="utf-8-sig")) if OVERRIDE_PATH.exists() else {}
    merged = _deep_merge(fresh, override) if override else fresh

    module = globals()
    changes: dict[str, tuple] = {}

    def section_of(name: str) -> dict:
        value = merged.get(name)
        return value if isinstance(value, dict) else {}

    legacy_keys = {
        "TICKET_CATEGORY_IDS": "ticket_category_id",
        "TICKET_EXCLUDED_CATEGORY_IDS": "ticket_excluded_category_ids",
        "BOT_ROLE_IDS": "bot_role_id",
    }
    for variable, section_name, key, converter, default in _HOT_RELOADABLE:
        values = section_of(section_name)
        fallback = default
        if variable in legacy_keys:
            fallback = values.get(legacy_keys[variable], default)
        if variable in ("ADMIN_ROLE_IDS", "ADMIN_USER_IDS"):
            fallback = section_of("discord").get("admin_" + key, default)
        raw = values.get(key, fallback)
        try:
            value = converter(raw) if raw is not None else default
        except (TypeError, ValueError):
            # Мусор в одном ключе не должен отменять перезагрузку остальных.
            continue

        previous = module.get(variable)
        if previous != value:
            changes[variable] = (previous, value)
            module[variable] = value

    # Переопределения по категориям: структура вложенная, парсится отдельно.
    raw_overrides = section_of("reminders").get("categories")
    raw_overrides = raw_overrides if isinstance(raw_overrides, dict) else {}
    fresh_overrides: dict[int, dict] = {}
    for raw_key, override_value in raw_overrides.items():
        if not isinstance(override_value, dict):
            continue
        try:
            fresh_overrides[int(str(raw_key).strip())] = override_value
        except (TypeError, ValueError):
            continue

    if fresh_overrides != REMINDER_CATEGORY_OVERRIDES:
        changes["REMINDER_CATEGORY_OVERRIDES"] = (
            sorted(REMINDER_CATEGORY_OVERRIDES),
            sorted(fresh_overrides),
        )
        module["REMINDER_CATEGORY_OVERRIDES"] = fresh_overrides

    # Мультисерверные настройки [servers.<id>]
    fresh_servers = _parse_servers_config(merged)
    if fresh_servers != SERVERS_CONFIG:
        changes["SERVERS_CONFIG"] = (
            sorted(SERVERS_CONFIG),
            sorted(fresh_servers),
        )
        module["SERVERS_CONFIG"] = fresh_servers

    # Модель меняется через ModelRegistry: она хранит своё значение, поэтому
    # здесь только обновляем эталон из файла.
    fresh_model = section_of("ai").get("openrouter")
    fresh_model = fresh_model if isinstance(fresh_model, dict) else {}
    new_model = fresh_model.get("model", OPENROUTER_MODEL)
    if new_model and new_model != OPENROUTER_MODEL:
        changes["OPENROUTER_MODEL"] = (OPENROUTER_MODEL, new_model)
        module["OPENROUTER_MODEL"] = new_model

    new_reasoning = str(fresh_model.get("reasoning_effort", OPENROUTER_REASONING_EFFORT) or "").strip().lower()
    if new_reasoning != OPENROUTER_REASONING_EFFORT:
        changes["OPENROUTER_REASONING_EFFORT"] = (OPENROUTER_REASONING_EFFORT, new_reasoning)
        module["OPENROUTER_REASONING_EFFORT"] = new_reasoning

    _cfg = merged
    return changes
