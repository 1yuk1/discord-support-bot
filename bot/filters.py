"""Фильтры входящих сообщений: шум, дубли, системные сообщения тикет-бота.

Все пороги подобраны по реальным инцидентам, комментарии объясняют почему.
"""

import re

from bot.text_utils import strip_noise

# ── Системные сообщения тикет-бота ───────────────────────────────────────────
# Закрытие/неактивность тикета: бот не управляет закрытием и не должен обещать
# «не закроем», поэтому такие сообщения не идут в LLM вообще.
TICKET_CLOSE_MARKERS: tuple[str, ...] = (
    "будет закрыт",
    "тикет закрыт",
    "канал будет удален",
    "канал будет удалён",
    "закрыт из-за бездействия",
    "тикет скоро будет закрыт",
)

# Шапка открытия тикета. Приходит 1-2 раза подряд, отвечаем максимум один раз.
TICKET_OPENING_MARKERS: tuple[str, ...] = (
    "создал новый тикет",
    "создал(а) новый тикет",
)

# Системные приветствия/уведомления и служебные макросы тикет-бота без вопроса игрока —
# на них никогда не нужно тратить вызов AI (даже если бот перезапускался посреди тикета).
TICKET_BOT_IGNORE_MARKERS: tuple[str, ...] = (
    "welcome support will be with you shortly",
    "to close this press the close button",
    "ticket closed by",
    "transcript saved",
    "можно ли закрыть этот тикет",
    "хочет закрыть этот тикет",
    "укажите данные ниже чтобы доказать владение аккаунтом",
    "диагностика через tracert",
    "диагностика сети (wireshark + tracert)",
    "вы указали не ту категорию тикета",
)

# Автоинструкции, которые сам тикет-бот шлёт при открытии донат-тикета:
# если внутри нет заполненного поля с проблемой игрока, дублировать их не нужно.
TICKET_AUTO_INSTRUCTION_MARKERS: tuple[str, ...] = (
    "чтобы задонатить на наш сервер из другой страны используй сервис",
    "если твой платёж не проходит даже через бусти",
)

# Короткие сообщения благодарности/подтверждения (без знака вопроса), на которые
# не стоит тратить полноценный вызов AI.
CHITCHAT_THANKS_PHRASES = frozenset({
    "спасибо", "спасибо большое", "огромное спасибо", "спс", "спс большое",
    "благодарю", "спасибо за помощь", "спасибо бот", "спс бот",
    "понял", "понял спасибо", "понятно", "ясно", "пон", "ладно",
    "хорошо", "хорошо спасибо", "ок спасибо", "окей спасибо",
    "thanks", "thank you", "thx", "ty", "ok thanks", "got it",
})

# Однословные тематические запросы, для которых RAG ОБЯЗАТЕЛЬНО должен работать.
SINGLE_WORD_SEARCH_ALLOWLIST = frozenset({
    "донат", "бусти", "boosty", "приват", "приваты", "регион", "вайп",
    "клан", "кланы", "крафт", "крафты", "войс", "voice", "plasmo",
    "пинг", "ping", "лаги", "lag", "lags", "бедрок", "bedrock", "правила", "шахта", "квесты",
    "префикс", "титул", "титулы", "дуэли", "кейсы", "леденцы", "шарды",
    "тотем", "тотемы", "моды", "сайт", "айпи", "ip", "версия", "версии",
    "капча", "проверка", "телеграм", "telegram", "вк", "привязка",
    "отвязка", "пароль", "разбан", "размут", "компенсация", "заказы",
    "скупщик", "спавнеры", "данжи", "венки", "ивенты", "копилка",
    "динамиты", "границы", "гарант", "медиа", "хелпер", "модер",
    "перенос", "прайс", "цены", "кастом", "custom", "трассировка", "tracert",
})

# ── Тривиальные сообщения ────────────────────────────────────────────────────
# 1-3 «не-буквенных» символа: ??, !!!, +, -
_TRIVIAL_NONWORD_RE = re.compile(r"^[\W_]{1,3}$", re.UNICODE)
# Голые числа до 3 знаков: почти всегда пинг/уровень/таймер, на которые RAG
# цепляет случайный контекст («60 венков», «200+ видов динамита»).
_TRIVIAL_DIGITS_RE = re.compile(r"^\d{1,3}\+?$")
# Мусор любой длины из одних знаков препинания: «????», «.........»
_ONLY_PUNCTUATION_RE = re.compile(r"^[\W_]+$", re.UNICODE)

# Короткие междометия, на которые бот не должен реагировать.
INTERJECTIONS = frozenset({
    "ау", "ауу", "ауууу", "ауууууу",
    "алле", "але", "алло", "ало",
    "эй", "хм", "ну", "ок", "окей",
    "пупупу", "ааа", "ааааа", "эаа", "эаэа",
})

# Короткие ответы-уточнения без самостоятельного смысла. На них RAG почти всегда
# возвращает мусор: «60» → бот рассказал про «60 венков», «шлемофон» → выдал
# гайд по Plasmo Voice. Для таких реплик поиск отключается, отвечаем по истории.
SHORT_CLARIFICATION_WORDS = frozenset({
    "да", "нет", "не", "ага", "угу", "неа",
    "не знаю", "незнаю", "хз", "хрен знает",
    "ок", "окей", "хорошо",
    "что", "чё", "че", "почему", "зачем",
})

_IMAGE_MIME_PREFIX = "image/"
_IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp")

IMAGE_ONLY_PLACEHOLDER = "[Игрок прислал скриншот]"


def _contains_any(text: str, markers: tuple[str, ...]) -> bool:
    if not text:
        return False
    lowered = text.lower()
    return any(marker in lowered for marker in markers)


def is_ticket_close_notification(text: str) -> bool:
    return _contains_any(text, TICKET_CLOSE_MARKERS)


def is_ticket_opening_message(text: str) -> bool:
    return _contains_any(text, TICKET_OPENING_MARKERS)


def is_ticket_system_ignore(text: str) -> bool:
    """True для служебных приветствий и автоинструкций тикет-бота без вопроса игрока."""
    if not text:
        return True
    if _contains_any(text, TICKET_BOT_IGNORE_MARKERS):
        return True
    if _contains_any(text, TICKET_AUTO_INSTRUCTION_MARKERS):
        # Если в сообщении нет заполненного поля с описанием проблемы игрока —
        # это чистая автоинструкция тикет-бота (например, про Boosty), дублировать её незачем.
        lowered = text.lower()
        if (
            "что случилось?" not in lowered
            and "опишите проблему" not in lowered
            and "опишите вашу проблему" not in lowered
        ):
            return True
    return False


def is_chitchat_or_thanks(text: str) -> bool:
    """Короткая благодарность/реакция без вопроса, на которую не нужно тратить LLM."""
    if not text or "?" in text:
        return False
    cleaned = re.sub(r"[^\w\s]", " ", text.lower())
    normalized = " ".join(cleaned.split()).strip()
    if not normalized:
        return False
    if normalized in CHITCHAT_THANKS_PHRASES:
        return True
    # Например "спасибо бот михаил" / "спасибо огромное!"
    words = normalized.split()
    if len(words) <= 3 and words[0] in ("спасибо", "спс", "благодарю", "thanks", "thx"):
        return True
    return False


_TICKET_BOILERPLATE_PATTERNS = (
    re.compile(r"^,?\s*создал(?:\(а\))?\s+новый\s+тикет\b", re.IGNORECASE),
    re.compile(r"привет,?\s*ожидай\s+ответа\s+от\s+(?:администрации|модерации|хелперов)\.?", re.IGNORECASE),
    re.compile(r"не\s+нужно\s+пинговать\s+администраторов,?\s*модераторов\s+или\s+хелперов\.?", re.IGNORECASE),
    re.compile(r"прикрепите\s+чеки\s+донатов[^.\n]*\.?", re.IGNORECASE),
    re.compile(r"всё\s+это\s+сможет\s+подтвердить\s+факт\s+владения\s+аккаунтом\.?", re.IGNORECASE),
    re.compile(r"\*?приложите\s+фото[\\/]видео\s+позже\*?", re.IGNORECASE),
    re.compile(r"жалобы\s+на\s+игроков\s+и\s+обжалование\s+банов\s+пишутся\s+в\s+другую\s+категорию\.?", re.IGNORECASE),
    re.compile(r"привет,?\s*чтобы\s+задонатить\s+на\s+наш\s+сервер\s+из\s+другой\s+страны\s+используй\s+сервис\s*-\s*\S+", re.IGNORECASE),
    re.compile(r"если\s+твой\s+плат[её]ж\s+не\s+проходит\s+даже\s+через\s+бусти[^.\n]*\.?", re.IGNORECASE),
)

_BEDROCK_FIELD_RE = re.compile(
    r"bedrock\s*edition\s*\(телефонное\s+издание\)\s*\?\s*да[\\/]нет\s*([^\n]*)",
    re.IGNORECASE,
)
_MODE_FIELD_RE = re.compile(
    r"на\s+каком\s+режиме\s+играете\?\s*lite1-3\s*\|\s*prac\s*([^\n]*)",
    re.IGNORECASE,
)


def extract_ticket_problem_text(text: str) -> str:
    """Очищает шаблонную форму тикет-бота, оставляя суть вопроса игрока.

    Используется перед поиском в RAG (чтобы поля вроде 'Bedrock Edition? нет'
    и 'Прикрепите чеки донатов' не загрязняли вектор запроса и не притягивали
    нерелевантные статьи how_to_connect / bedrock_support).
    """
    if not text:
        return ""

    # Если это обычное сообщение игрока без формы тикет-бота — возвращаем как есть.
    lowered = text.lower()
    is_form = (
        "создал новый тикет" in lowered
        or "создал(а) новый тикет" in lowered
        or "что случилось?" in lowered
        or "bedrock edition(телефонное издание)" in lowered
    )
    if not is_form:
        return text.strip()

    cleaned = text
    for pat in _TICKET_BOILERPLATE_PATTERNS:
        cleaned = pat.sub(" ", cleaned)

    # Поле Bedrock: оставляем упоминание Bedrock ТОЛЬКО если игрок ответил "да".
    def _bedrock_repl(match: re.Match) -> str:
        ans = (match.group(1) or "").strip().lower()
        first_word = ans.split()[0] if ans else ""
        if first_word in ("да", "yes", "+", "ага", "угу", "телефон", "bedrock", "бедрок"):
            return "Bedrock Edition (телефон)"
        return " "

    cleaned = _BEDROCK_FIELD_RE.sub(_bedrock_repl, cleaned)
    # Убираем шаблонный вопрос про режим (если сам ответ короткий — не загрязняет поиск).
    cleaned = _MODE_FIELD_RE.sub(" ", cleaned)

    # Убираем пустые заголовки формы ("Ваш никнейм <nick>", "Что случилось?").
    cleaned = re.sub(r"ваш\s+никнейм\s+\S+", " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"что\s+случилось\?", " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"[#*]+", " ", cleaned)
    cleaned = " ".join(cleaned.split()).strip(" ,.-:")

    return cleaned or text.strip()


def is_trivial_text(text: str) -> bool:
    """True, если в тексте нет смысловой нагрузки для LLM."""
    if not text:
        return True
    if text.lower() in INTERJECTIONS:
        return True
    if _TRIVIAL_NONWORD_RE.match(text):
        return True
    if _TRIVIAL_DIGITS_RE.match(text):
        return True
    if _ONLY_PUNCTUATION_RE.match(text):
        return True
    return False


def is_short_clarification(text: str) -> bool:
    """Короткая реплика, для которой поиск в базе знаний только вредит."""
    if not text:
        return True

    stripped = text.strip()
    lowered = stripped.lower()
    if lowered in SHORT_CLARIFICATION_WORDS:
        return True
    # Команды вида /ps, /mine, /link всегда должны идти в RAG.
    if re.search(r"/[a-zA-Z0-9_]+", stripped):
        return False
    # Однословные доменные запросы («донат», «бусти», «вайп», «приват», «ip», «pinggggggg») — в RAG!
    tokens = re.findall(r"\w+", lowered)
    if len(tokens) == 1:
        collapsed = re.sub(r"([a-zа-яё])\1{2,}", r"\1", tokens[0])
        if tokens[0] in SINGLE_WORD_SEARCH_ALLOWLIST or collapsed in SINGLE_WORD_SEARCH_ALLOWLIST:
            return False
    # Голые числа и числа с «+»: ответ на ранее заданный ботом вопрос.
    if re.fullmatch(r"\d{1,4}\+?", stripped):
        return True
    if len(stripped) < 5:
        return True
    meaningful_words = [word for word in tokens if len(word) >= 3]
    return len(meaningful_words) < 2


def extract_image_urls(message) -> list[str]:
    """Ссылки на картинки из вложений сообщения."""
    urls: list[str] = []
    for attachment in getattr(message, "attachments", []) or []:
        url = getattr(attachment, "url", None)
        if not url:
            continue
        content_type = getattr(attachment, "content_type", None) or ""
        filename = (getattr(attachment, "filename", None) or "").lower()
        if content_type.startswith(_IMAGE_MIME_PREFIX) or filename.endswith(_IMAGE_EXTENSIONS):
            urls.append(url)
    return urls


def extract_message_text(message) -> str:
    """Собирает осмысленный текст из сообщения, включая embed-поля."""
    parts: list[str] = []

    content = strip_noise(getattr(message, "content", "") or "")
    if content and not is_trivial_text(content):
        parts.append(content)

    for embed in getattr(message, "embeds", []) or []:
        title = getattr(embed, "title", None)
        if title:
            parts.append(str(title).strip())
        description = getattr(embed, "description", None)
        if description:
            parts.append(str(description).strip())
        for field in getattr(embed, "fields", []) or []:
            field_text = " ".join(
                str(piece) for piece in (getattr(field, "name", None), getattr(field, "value", None)) if piece
            ).strip()
            if field_text:
                parts.append(field_text)

    return "\n".join(part for part in parts if part).strip()


def should_use_message_as_question(message) -> bool:
    """Есть ли в сообщении бота что-то, на что вообще стоит отвечать."""
    content = strip_noise(getattr(message, "content", "") or "")
    if content and not is_trivial_text(content):
        return True
    if getattr(message, "embeds", None):
        return True
    return bool(extract_image_urls(message))


# ── Роли, персонал, администраторы и категории ──────────────────────────────
def is_admin_member(member, admin_role_ids: list[int] = (), admin_user_ids: list[int] = ()) -> bool:
    """Проверяет, является ли пользователь администратором (полный байпасс всех ограничений)."""
    if member is None:
        return False

    # ID пользователя в списке админов
    member_id = getattr(member, "id", None)
    if member_id and member_id in set(admin_user_ids or []):
        return True

    # Права Administrator в Discord
    guild_permissions = getattr(member, "guild_permissions", None)
    if guild_permissions and getattr(guild_permissions, "administrator", False):
        return True

    # Роли администратора
    if admin_role_ids:
        admin_roles_set = set(admin_role_ids)
        if any(getattr(role, "id", None) in admin_roles_set for role in getattr(member, "roles", []) or []):
            return True

    return False


def is_staff_member(
    member,
    staff_role_ids: list[int] = (),
    admin_role_ids: list[int] = (),
    admin_user_ids: list[int] = (),
) -> bool:
    """Проверяет, является ли пользователь персоналом поддержки (или администратором)."""
    if member is None:
        return False
    if is_admin_member(member, admin_role_ids, admin_user_ids):
        return True
    if staff_role_ids:
        staff_roles_set = set(staff_role_ids)
        if any(getattr(role, "id", None) in staff_roles_set for role in getattr(member, "roles", []) or []):
            return True
    return False


def is_ticket_channel_allowed(
    channel,
    allowed_category_ids: list[int] = (),
    excluded_category_ids: list[int] = (),
) -> bool:
    """Проверяет, разрешена ли работа бота в канале/категории (Whitelist и Blacklist)."""
    category_id = getattr(channel, "category_id", None)

    # Blacklist ("везде кроме")
    if excluded_category_ids and category_id is not None and category_id in set(excluded_category_ids):
        return False

    # Whitelist ("нигде кроме")
    if allowed_category_ids:
        return category_id in set(allowed_category_ids)

    return True
