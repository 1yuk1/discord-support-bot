"""Разбор шапки тикет-бота Sinus Tikets и извлечение фактов из текста без вызова LLM (0 токенов).

Обрабатывает три реальных типа каналов Discord на сервере:
  - quest-XXXXX   (общие вопросы, баги, жалобы, моды, наказания)
  - donate-XXXXX  (оплата через сайт/Boosty, недошедший донат)
  - ticket-XXXXX  (восстановление аккаунта, апелляции или свободный чат)
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re

from bot.filters import (
    IMAGE_ONLY_PLACEHOLDER,
    SINGLE_WORD_SEARCH_ALLOWLIST,
    extract_ticket_problem_text,
    is_short_clarification,
)

_EMOJI_STRIP_RE = re.compile(r"^[^\wа-яА-ЯёЁ]+|[^\wа-яА-ЯёЁ]+$")

_QUEST_NICK_RE = re.compile(r"ваш\s+(?:игровой\s+)?никнейм\s+([A-Za-z0-9_]{3,20})", re.IGNORECASE)
_INLINE_NICK_RE = re.compile(
    r"(?:(?:мой\s+)?ник(?:нейм)?|на\s+нике)\s*(?:[:=-]\s*|\s+)([A-Za-z0-9_]{3,20})\b",
    re.IGNORECASE,
)
_INLINE_NICK_STOPWORDS = frozenset({
    "да", "нет", "мой", "ник", "not", "the", "and", "for", "from", "with",
    "ban", "mute", "vip", "mvp", "pro", "lite", "prac", "boosty", "site",
    "minecraft", "bedrock", "java", "easydonate", "sinussmp",
})
_QUEST_MODE_RE = re.compile(
    r"на\s+каком\s+режиме\s+играете\?\s*lite1-3\s*\|\s*prac\s*([^\n]+)",
    re.IGNORECASE,
)
_DONATE_MODE_RE = re.compile(
    r"на\s+какой\s+режим\s+делалась\s+покупка\?\s*([^\n]+)",
    re.IGNORECASE,
)
_INLINE_MODE_RE = re.compile(
    r"\b(lite\s*[123]|лайт\s*[123]?|prac(?:tice)?|практайз|прак)\b",
    re.IGNORECASE,
)
_BEDROCK_ANS_RE = re.compile(
    r"bedrock\s*edition\s*\(телефонное\s+издание\)\s*\?\s*да[\\/]нет\s*([^\n]+)",
    re.IGNORECASE,
)
_QUEST_PROBLEM_RE = re.compile(
    r"что\s+случилось\?\s*(?:\*?приложите\s+фото[\\/]видео\s+позже\*?)?\s*(.+?)(?=\n\s*bedrock\s*edition|\Z)",
    re.IGNORECASE | re.DOTALL,
)
_DONATE_PROBLEM_RE = re.compile(
    r"опишите\s+(?:вашу\s+)?проблему\s*(.+?)(?=\n\s*на\s+какой\s+режим|\Z)",
    re.IGNORECASE | re.DOTALL,
)
_RECOVERY_IP_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
_RECOVERY_PROVIDER_GEO_RE = re.compile(
    r"\b(?:ростелеком|билайн|beeline|мтс|mts|мегафон|megafon|теле2|tele2|дом\.?ру|dom\.?ru|"
    r"мгтс|йота|yota|т2|киевстар|kyivstar|vodafone|lifecell|казахтелеком|beltelecom|"
    r"область|обл\.|край|республика|москва|санкт-петербург|спб|питер|екатеринбург|новосибирск|"
    r"казань|краснодар|киев|алматы|астана|минск|россия|украина|казахстан|беларусь|германия|польша)\b",
    re.IGNORECASE,
)
_RECOVERY_FORM_PROVIDER_RE = re.compile(
    r"(?:провайдер|город|страна|область)[ \t]*[:=-][ \t]*([^\n]{3,60})",
    re.IGNORECASE,
)
_VIDEO_PROOF_RE = re.compile(
    r"(?:youtube\.com|youtu\.be|disk\.yandex|drive\.google|streamable\.com|medal\.tv|vk\.com/video|"
    r"\.(?:mp4|mov|webm|mkv)\b|\b(?:вот\s+видео|скинул\s+видео|прикрепил\s+видео|откат\s+вот|запись\s+вот)\b)",
    re.IGNORECASE,
)
_INCIDENT_TIME_RE = re.compile(
    r"(?:\b\d{1,2}[:.]\d{2}\b|\b(?:мск|вчера|сегодня|минут\w*\s+назад|час\w*\s+назад|полчаса\s+назад)\b)",
    re.IGNORECASE,
)
_RECOVERY_TWINKS_RE = re.compile(
    r"есть\s+ли\s+у\s+вас\s+твинки\?\s*напишите\s+их\s+ники\s*([^\n]+)",
    re.IGNORECASE,
)
_PLACEHOLDER_WARNING_RE = re.compile(
    r"жалобы\s+на\s+игроков\s+и\s+обжалование\s+банов\s+пишутся\s+в\s+другую\s+категорию\.?",
    re.IGNORECASE,
)
_RGB_CODE_RE = re.compile(r"(?:#[0-9a-fA-F]{6}.*|&x(?:&[0-9a-fA-F]){6}.*)")


@dataclass
class TicketIntakeResult:
    channel_prefix: str = "other"  # "quest" | "donate" | "ticket" | "other"
    is_opening_form: bool = False
    clean_question: str = ""
    facts: dict[str, str] = field(default_factory=dict)


def normalize_channel_prefix(channel_name: str) -> str:
    """Определяет префикс канала (`quest`, `donate`, `ticket`, `other`), игнорируя эмодзи-метки стаффа."""
    cleaned = _EMOJI_STRIP_RE.sub("", (channel_name or "").strip().lower())
    head = re.split(r"[-_0-9]", cleaned)[0] if cleaned else ""
    if head in ("quest", "donate", "ticket"):
        return head
    if "donate" in cleaned or "донат" in cleaned:
        return "donate"
    if "quest" in cleaned:
        return "quest"
    if "ticket" in cleaned:
        return "ticket"
    return "other"


def _normalize_mode_value(raw: str) -> str:
    val = " ".join((raw or "").split()).strip(" .,:-")
    low = val.lower()
    if not val or low in ("пока не делалась", "не делалась", "нет", "-", "хз"):
        return ""
    return val[:40]


def parse_ticket_message(
    text: str,
    channel_name: str = "",
    has_images: bool = False,
) -> TicketIntakeResult:
    """Извлекает структурированные факты и чистую суть вопроса за 0 токенов."""
    prefix = normalize_channel_prefix(channel_name)
    if not text:
        facts = {"has_screenshot": "true"} if has_images else {}
        return TicketIntakeResult(channel_prefix=prefix, facts=facts)

    lowered = text.lower()
    is_form = (
        "создал новый тикет" in lowered
        or "создал(а) новый тикет" in lowered
        or "ваш никнейм" in lowered
        or "ваш игровой никнейм" in lowered
        or "актуальный айпи и город" in lowered
    )

    facts: dict[str, str] = {}
    if has_images or text.strip() == IMAGE_ONLY_PLACEHOLDER:
        facts["has_screenshot"] = "true"
        facts["payment_proof"] = "screenshot_attached"

    # 1. Извлечение никнейма
    m_nick = _QUEST_NICK_RE.search(text) if is_form else _INLINE_NICK_RE.search(text)
    if m_nick:
        cand = m_nick.group(1).strip()
        if cand.lower() not in _INLINE_NICK_STOPWORDS:
            facts["nickname"] = cand

    # 2. Извлечение игрового режима
    for mode_re in (_QUEST_MODE_RE, _DONATE_MODE_RE):
        m_mode = mode_re.search(text)
        if m_mode:
            norm = _normalize_mode_value(m_mode.group(1))
            if norm:
                facts["mode"] = norm
                break
    if "mode" not in facts:
        m_inline_mode = _INLINE_MODE_RE.search(text)
        if m_inline_mode:
            facts["mode"] = m_inline_mode.group(1).strip()

    # 3. Издание (Bedrock / Java)
    m_bed = _BEDROCK_ANS_RE.search(text)
    if m_bed:
        ans = (m_bed.group(1) or "").strip().lower()
        first = ans.split()[0] if ans else ""
        if first in ("да", "yes", "+", "ага", "угу", "телефон", "bedrock", "бедрок"):
            facts["is_bedrock"] = "true"
        elif first in ("нет", "не", "неи", "net", "no", "-"):
            facts["is_bedrock"] = "false"

    # 4. Поля анкеты восстановления / оплаты / RGB-кодов / багов / видео / времени
    m_ip = _RECOVERY_IP_RE.search(text)
    if m_ip and m_ip.group(0) != "87.251.74.8":
        facts["ip_address"] = m_ip.group(0)

    has_provider_geo = bool(_RECOVERY_PROVIDER_GEO_RE.search(text))
    if not has_provider_geo:
        for m_pg in _RECOVERY_FORM_PROVIDER_RE.finditer(text):
            val = m_pg.group(1).strip(" .,:-").lower()
            if val and val not in ("нет", "нету", "-", "не знаю", "хз", "неизвестно") and not _RECOVERY_IP_RE.fullmatch(val):
                has_provider_geo = True
                break
    if has_provider_geo:
        facts["provider_or_geo"] = "provided"

    if facts.get("ip_address") and facts.get("provider_or_geo"):
        facts["ownership_proof"] = "ip_and_details"

    if _VIDEO_PROOF_RE.search(text):
        facts["video_proof"] = "provided"

    if _INCIDENT_TIME_RE.search(text):
        facts["incident_time"] = "provided"

    m_twinks = _RECOVERY_TWINKS_RE.search(text)
    if m_twinks and m_twinks.group(1).strip():
        facts["twinks"] = m_twinks.group(1).strip()[:80]

    # 5. Выделение чистого текста вопроса без служебной обвязки формы
    clean_question = ""
    if is_form:
        m_q = _QUEST_PROBLEM_RE.search(text) or _DONATE_PROBLEM_RE.search(text)
        if m_q:
            raw_q = _PLACEHOLDER_WARNING_RE.sub(" ", m_q.group(1))
            clean_question = " ".join(raw_q.split()).strip(" ,.-:*")

    if not clean_question:
        stripped_placeholder = _PLACEHOLDER_WARNING_RE.sub(" ", text)
        clean_question = extract_ticket_problem_text(stripped_placeholder)

    # Способ оплаты определяем ТОЛЬКО по тексту вопроса игрока, чтобы шаблонная
    # автоподсказка Sinus Tikets («используй сервис boosty.to/ingrog») не помечала
    # все донат-тикеты как Boosty и не блокировала Integration API.
    clean_lower = (clean_question or "").lower()
    if any(w in clean_lower for w in ("boosty", "бусти")):
        facts["payment_method"] = "boosty"
    elif any(
        w in clean_lower
        for w in ("easydonate", "sinussmp.com", "на сайте", "через сайт", "сбп", "по карте", "через карту")
    ):
        facts["payment_method"] = "site"

    if any(w in lowered for w in ("скрин чека", "чек прикрепил", "скинул чек", "вот чек")):
        facts["payment_proof"] = "mentioned"

    if _RGB_CODE_RE.search(text):
        facts["rgb_code"] = "provided"

    return TicketIntakeResult(
        channel_prefix=prefix,
        is_opening_form=is_form,
        clean_question=clean_question,
        facts=facts,
    )


_DANGLING_PREFIXES: tuple[str, ...] = (
    "да ",
    "нет ",
    "а на ",
    "а если ",
    "а через ",
    "это как",
    "как оформить",
    "где вводить",
    "куда вводить",
    "куда писать",
    "куда нажимать",
    "что дальше",
    "из другой",
    "из россии",
    "просто удалил",
    "на втором",
    "на первом",
    "на третьем",
)


def needs_history_context(query: str) -> bool:
    """Определяет, является ли реплика коротким зависимым уточнением к предыдущему ходу диалога."""
    if is_short_clarification(query):
        return True
    stripped = (query or "").strip().lower().replace("ё", "е")
    if re.search(r"/[a-zA-Z0-9_]+", stripped):
        return False
    tokens = re.findall(r"[a-zа-я0-9_]{3,}", stripped)
    if len(tokens) <= 4:
        if any(stripped.startswith(p) for p in _DANGLING_PREFIXES):
            return True
        if not any(tok in SINGLE_WORD_SEARCH_ALLOWLIST for tok in tokens):
            return len(tokens) <= 3
    return False
