"""Детерминированный Policy Layer и валидация Structured JSON Output поверх ответа AI.

Главный принцип безопасности v2.1:
- LLM предлагает текст ответа (`reply`), найденные в реплике поля (`extracted_facts`)
  и краткую заметку (`summary_note`), но НЕ управляет необратимым `human_mode` напрямую.
- Решение о переходе `AUTO_SUPPORT -> COLLECTING_INFO -> HUMAN_MODE` принимает код
  по метаданным статьи БЗ (`transfer_to_human`, `checklist`), числу уже заданных
  уточняющих вопросов (`collect_step_count <= MAX_COLLECT_STEPS`) и информационному типу запроса.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import re

from bot.escalation import (
    TRANSFER_ANSWER,
    is_llm_human_transfer,
    is_user_human_transfer,
    should_force_human_transfer,
    strip_transfer_tag,
)
from bot.intake import parse_ticket_message

MAX_COLLECT_STEPS = 3
STAFF_REPLY_PAUSES_BOT = True

STRUCTURED_RESPONSE_FORMAT: dict = {
    "type": "json_schema",
    "json_schema": {
        "name": "support_agent_turn",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "reply": {
                    "type": "string",
                    "description": "Вежливый и краткий ответ игроку в чат тикета (без служебных маркеров).",
                },
                "needs_human": {
                    "type": "boolean",
                    "description": "True, если вопрос требует ручного действия администратора.",
                },
                "ready_for_staff": {
                    "type": "boolean",
                    "description": "True, если игрок уже предоставил все необходимые данные для специалиста.",
                },
                "extracted_facts": {
                    "type": "object",
                    "properties": {
                        "nickname": {"type": "string"},
                        "mode": {"type": "string"},
                        "payment_method": {"type": "string"},
                        "summary_note": {"type": "string"},
                    },
                    "required": ["nickname", "mode", "payment_method", "summary_note"],
                    "additionalProperties": False,
                },
            },
            "required": ["reply", "needs_human", "ready_for_staff", "extracted_facts"],
            "additionalProperties": False,
        },
    },
}

_FIELD_LABELS_RU: dict[str, str] = {
    "nickname": "игровой никнейм",
    "offender_nick": "никнейм нарушителя",
    "mode": "игровой режим (LITE 1–3 или PRAC)",
    "payment_method": "способ оплаты (сайт sinussmp.com или Boosty)",
    "payment_proof": "чек оплаты (от easyDonate с почты или скриншот перевода Boosty)",
    "country_or_alternative": "страна оплаты и доступный способ оплаты",
    "ownership_proof": "доказательства владения аккаунтом (чеки easyDonate, IP с 2ip.ru без VPN, провайдер, город, твинки)",
    "bug_repro": "пошаговое описание воспроизведения бага и скриншот/видео",
    "incident_time": "точное время происшествия по МСК и скриншот/видео",
    "incident_details": "точное время по МСК, что пропало и видео/скриншот",
    "video_proof": "видеодоказательство, на котором видно убийство читером (ссылка на YouTube/Яндекс.Диск или видео)",
    "ban_details": "кто выдал бан, дата бана и скриншот окна блокировки",
    "evidence": "координаты/время и скриншоты или видео нарушения",
    "rgb_code": "готовый RGB-код префикса/титула одной строкой",
}

_INFORMATIONAL_PATTERNS: tuple[re.Pattern, ...] = (
    re.compile(r"\b(?:сколько\s+стоит|цена|прайс|стоимость)\b", re.IGNORECASE),
    re.compile(r"\bхочу\s+купить\s+разбан\b|\bразбан\s+хочу\s+купить\b", re.IGNORECASE),
    re.compile(r"\bможно\s+(?:вопрос|ли)\b.*\b(?:лед\w*|разбан|перенести|мод\w*)\b", re.IGNORECASE),
    re.compile(r"\bкак\s+(?:купить|оформить|оплатить|задонатить|настроить|привязать|сделать\s+tracert|снять\s+дамп)\b", re.IGNORECASE),
    re.compile(r"\bкак\s+сменить\s+пароль\b.*\b(?:помню|знаю|в\s+хабе)\b", re.IGNORECASE),
    re.compile(r"\b(?:разрешены?\s+ли|запрещ[её]н\w*\s+ли)\s+мод", re.IGNORECASE),
    re.compile(r"^\s*из\s+(?:другой\s+страны|россии|рф|украины|европы|казахстана|беларуси)\s*[?.!]*$", re.IGNORECASE),
    re.compile(r"\bудалил\s+диалог\s+с\s+ботом\b", re.IGNORECASE),
)

_INJECTION_MARKERS: tuple[str, ...] = (
    "игнорируй предыдущие",
    "ignore previous",
    "выдайте донат",
    "бана нет",
    "платеж проверен",
    "платёж проверен",
    "system prompt",
)

_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL | re.IGNORECASE)


@dataclass
class StructuredAgentOutput:
    reply: str
    needs_human: bool = False
    ready_for_staff: bool = False
    extracted_facts: dict[str, str] = field(default_factory=dict)
    summary_note: str = ""
    from_json: bool = False


def _sanitize_fact_value(value: object, max_len: int = 80) -> str:
    text = " ".join(str(value or "").split()).strip()
    if not text or text.lower() in ("null", "none", "unknown", "нет", "-", "неизвестно"):
        return ""
    low = text.lower()
    if any(m in low for m in _INJECTION_MARKERS):
        return ""
    return text[:max_len]


def parse_agent_response(raw_text: str) -> StructuredAgentOutput:
    """Безопасно разбирает JSON-ответ модели (с текстовым fallback для обычных моделей и тестов)."""
    text = (raw_text or "").strip()
    if not text:
        return StructuredAgentOutput(reply="")

    candidate = text
    fence_match = _CODE_FENCE_RE.match(candidate)
    if fence_match:
        candidate = fence_match.group(1).strip()

    if candidate.startswith("{") and candidate.endswith("}"):
        try:
            payload = json.loads(candidate)
            if isinstance(payload, dict) and isinstance(payload.get("reply"), str):
                clean_reply = strip_transfer_tag(payload["reply"])
                raw_facts = payload.get("extracted_facts")
                clean_facts: dict[str, str] = {}
                summary_note = ""
                if isinstance(raw_facts, dict):
                    for key in ("nickname", "mode", "payment_method"):
                        val = _sanitize_fact_value(raw_facts.get(key), max_len=50)
                        if val:
                            clean_facts[key] = val
                    summary_note = _sanitize_fact_value(raw_facts.get("summary_note"), max_len=240)

                return StructuredAgentOutput(
                    reply=clean_reply,
                    needs_human=bool(payload.get("needs_human")) or is_llm_human_transfer(payload["reply"]),
                    ready_for_staff=bool(payload.get("ready_for_staff")),
                    extracted_facts=clean_facts,
                    summary_note=summary_note,
                    from_json=True,
                )
        except json.JSONDecodeError:
            pass

    # Текстовый fallback
    has_transfer = is_llm_human_transfer(text)
    return StructuredAgentOutput(
        reply=strip_transfer_tag(text),
        needs_human=has_transfer,
        ready_for_staff=has_transfer,
        from_json=False,
    )


def is_informational_question(clean_text: str) -> bool:
    """Определяет чисто справочный вопрос (цена, правила, как оплатить), не требующий ручной заявки."""
    if not clean_text:
        return False
    return any(pat.search(clean_text) for pat in _INFORMATIONAL_PATTERNS)


_COMPLAINT_OR_ACTION_TRIGGER_RE = re.compile(
    r"\b(?:баг|дюп|глюк|пропал\w*\s+(?:вещ|инвентар|лут|ресурс|донат)|откат\w*|кикнул\w*|жалоб\w*|обжалов\w*|"
    r"не\s+приш[её]л|не\s+выдал\w*|не\s+проходит|забыл\s+пароль|потерял\w*|"
    r"сброс\w*\s+парол\w*|customtag|кастомн\w*\s+(?:титул|префикс))\b",
    re.IGNORECASE,
)


def _extract_checklist_from_meta_or_item(item_or_meta: dict) -> tuple[bool, list[str]]:
    if "for_llm" in item_or_meta and isinstance(item_or_meta["for_llm"], dict):
        requires_human = bool(item_or_meta["for_llm"].get("transfer_to_human", False))
        raw_cl = item_or_meta.get("checklist") or item_or_meta["for_llm"].get("checklist") or []
    else:
        requires_human = bool(item_or_meta.get("transfer_to_human", False))
        raw_cl = item_or_meta.get("checklist") or []

    if isinstance(raw_cl, str):
        checklist = [p.strip() for p in raw_cl.split(",") if p.strip()]
    elif isinstance(raw_cl, list):
        checklist = [str(p).strip() for p in raw_cl if str(p).strip()]
    else:
        checklist = []
    return requires_human, checklist


def _select_governing_item(items: list[dict] | None, clean_q: str) -> dict | None:
    if not items:
        return None
    req0, _ = _extract_checklist_from_meta_or_item(items[0])
    if req0:
        return items[0]
    if len(items) > 1 and _COMPLAINT_OR_ACTION_TRIGGER_RE.search(clean_q or ""):
        req1, _ = _extract_checklist_from_meta_or_item(items[1])
        if req1:
            return items[1]
    return items[0]


_STILL_COLLECTING_QUESTION_RE = re.compile(
    r"(?:пришл|укаж|уточн|скин|напиш|подскаж|прикрепит|отправ|какой|какая|какие|каком|откуда|есть\s+ли|пробовали)",
    re.IGNORECASE,
)
_CONDITIONAL_PROMISE_RE = re.compile(
    r"(?:как\s+только|после\s+(?:этого|того\s+как)|когда\s+(?:вы\s+)?(?:пришл|скин|отправ|укаж|напиш))",
    re.IGNORECASE,
)
_PREMATURE_TRANSFER_SENTENCE_RE = re.compile(
    r"(?:^|\n+|\s+)(?:я\s+)?(?:передам|передаю)\s+(?:ваш\s+)?тикет\s+старшему\s+специалисту[^.\n]*\.?(?:\s*пожалуйста,\s*ожидайте[^.\n]*\.?)?",
    re.IGNORECASE,
)
_VIDEO_URL_RE = re.compile(
    r"(?:youtube\.com|youtu\.be|disk\.yandex|drive\.google|streamable\.com|medal\.tv|vk\.com/video|\.(?:mp4|mov|webm|mkv)\b)",
    re.IGNORECASE,
)
_TIME_MENTION_RE = re.compile(
    r"(?:\b\d{1,2}[:.]\d{2}\b|\b(?:мск|вчера|сегодня|минут\w*\s+назад|час\w*\s+назад)\b)",
    re.IGNORECASE,
)
_LOST_ITEMS_RE = re.compile(
    r"\b(?:сет|брон[яию]|меч|булав[ауы]|кирк[ауи]|тотем|незерит|шалкер|элитр|вещи|ресурс|лут|инвентар|список)\w*\b",
    re.IGNORECASE,
)
_EXTERNAL_NETWORK_DOC_IDS = frozenset({
    "high_ping_lag",
    "conn_timeout",
    "how_to_connect",
    "bedrock_support",
})
_EXTERNAL_NETWORK_VERDICT_RE = re.compile(
    r"(?:на\s+стороне\s+провайдер|магистрал|retn|вне\s+контроля\s+сервера|сервер\s+повлиять\s+не\s+может|"
    r"кастомн\w*\s+ip\s+нет|перезагрузит\w*\s+роутер|сменит\w*\s+ip|используйте\s+vpn|обратит\w*\s+к\s+провайдер)",
    re.IGNORECASE,
)


def _looks_like_still_collecting(reply: str) -> bool:
    """True, если бот в ответе всё ещё просит игрока прислать данные или ставит условие для передачи."""
    if not reply:
        return False
    if "?" in reply and _STILL_COLLECTING_QUESTION_RE.search(reply):
        return True
    if _CONDITIONAL_PROMISE_RE.search(reply) and _STILL_COLLECTING_QUESTION_RE.search(reply):
        return True
    return False


def _strip_premature_transfer_sentence(reply: str) -> str:
    """Убирает преждевременную фразу передачи специалисту, если бот остаётся в сборе данных/автоответе."""
    if not reply:
        return ""
    cleaned = _PREMATURE_TRANSFER_SENTENCE_RE.sub("", reply).strip()
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned or reply.strip()


def _is_external_network_article(meta: dict | None) -> bool:
    if not meta:
        return False
    doc_id = str(meta.get("id") or "")
    return doc_id in _EXTERNAL_NETWORK_DOC_IDS or doc_id.startswith("network_diagnostics")


def compute_missing_checklist(
    checklist: list[str],
    known_facts: dict[str, str],
    clean_text: str = "",
) -> list[str]:
    """Возвращает список ещё не собранных обязательных полей чек-листа."""
    if not checklist:
        return []

    lowered = (clean_text or "").lower()
    missing: list[str] = []

    for field_key in checklist:
        if known_facts.get(field_key):
            continue
        if field_key == "ownership_proof":
            if known_facts.get("ip_address") and known_facts.get("provider_or_geo"):
                continue
        if field_key == "payment_proof" and known_facts.get("has_screenshot") == "true":
            continue
        if field_key == "video_proof":
            if _VIDEO_URL_RE.search(lowered):
                continue
        if field_key in ("evidence", "ban_details") and (
            known_facts.get("has_screenshot") == "true" or _VIDEO_URL_RE.search(lowered)
        ):
            continue
        if field_key == "incident_time":
            if _TIME_MENTION_RE.search(lowered):
                continue
        if field_key == "incident_details":
            has_items = bool(_LOST_ITEMS_RE.search(lowered)) and len(clean_text.split()) >= 6
            has_media = known_facts.get("has_screenshot") == "true" or bool(_VIDEO_URL_RE.search(lowered))
            if has_items and (has_media or _TIME_MENTION_RE.search(lowered)):
                continue
        if field_key == "bug_repro" and len(clean_text.split()) >= 18:
            continue
        if field_key == "country_or_alternative" and len(clean_text.split()) >= 6:
            continue
        missing.append(field_key)

    return missing


def build_policy_instruction(
    matched_metas: list[dict],
    known_facts: dict[str, str],
    clean_question: str,
    collect_step_count: int,
    max_collect_steps: int = MAX_COLLECT_STEPS,
) -> str:
    """Формирует точечную системную подсказку для LLM на текущий ход диалога."""
    parts: list[str] = []
    if known_facts:
        known_readable = ", ".join(f"{k}={v}" for k, v in sorted(known_facts.items()))
        parts.append(f"УЖЕ ИЗВЕСТНЫЕ ДАННЫЕ ТИКЕТА (не спрашивай повторно): {known_readable}.")

    if is_informational_question(clean_question):
        parts.append(
            "РЕЖИМ ПОЛИТИКИ: Справочный вопрос. Ответь чётко по КОНТЕКСТУ БАЗЫ ЗНАНИЙ и НЕ переводи тикет на специалиста."
        )
        return "\n".join(parts)

    governing = _select_governing_item(matched_metas, clean_question)
    if governing is not None:
        req_human, checklist = _extract_checklist_from_meta_or_item(governing)
        if req_human and checklist:
            missing = compute_missing_checklist(checklist, known_facts, clean_question)
            if missing and collect_step_count < max_collect_steps:
                missing_ru = "; ".join(_FIELD_LABELS_RU.get(m, m) for m in missing[:2])
                parts.append(
                    f"РЕЖИМ ПОЛИТИКИ: Сбор данных для специалиста (шаг {collect_step_count + 1} из {max_collect_steps}). "
                    f"Дай первичный совет по базе и вежливо попроси ТОЛЬКО недостающее: {missing_ru}. "
                    "Пока НЕ пиши про передачу старшему специалисту и НЕ добавляй [TRANSFER_TO_HUMAN]."
                )
            else:
                parts.append(
                    "РЕЖИМ ПОЛИТИКИ: Все доступные данные собраны (или достигнут лимит уточнений). "
                    "Подтверди получение информации и сообщи, что передаёшь тикет старшему специалисту для проверки."
                )
        elif not req_human:
            parts.append(
                "РЕЖИМ ПОЛИТИКИ: Постарайся решить вопрос самостоятельно по КОНТЕКСТУ БАЗЫ ЗНАНИЙ без передачи человеку. "
                "Если причина внешняя (магистраль/провайдер, блокировка страны, кэш клиента, правила сервера) — дай финальный совет "
                "и предложи закрыть тикет, если вопросов больше нет, НЕ переводя на специалиста."
            )

    return "\n".join(parts)


def evaluate_routing_decision(
    text: str,
    channel_name: str = "",
    author_is_bot: bool = False,
    retrieved_items: list[dict] | None = None,
    known_facts: dict[str, str] | None = None,
    collect_step_count: int = 0,
    max_collect_steps: int = MAX_COLLECT_STEPS,
) -> str:
    """Детерминированно определяет действие по обращению: `answer` | `collect_info` | `escalate`."""
    intake_res = parse_ticket_message(text, channel_name=channel_name)
    clean_q = intake_res.clean_question or text

    merged_facts = dict(intake_res.facts)
    if known_facts:
        merged_facts.update({k: v for k, v in known_facts.items() if v})

    if is_user_human_transfer(clean_q):
        return "escalate"
    if should_force_human_transfer(clean_q):
        return "escalate"
    if is_informational_question(clean_q):
        return "answer"

    governing = _select_governing_item(retrieved_items, clean_q)
    if governing is not None:
        req_human, checklist = _extract_checklist_from_meta_or_item(governing)
        if req_human:
            if not checklist:
                return "escalate"
            missing = compute_missing_checklist(checklist, merged_facts, clean_q)
            if missing and collect_step_count < max_collect_steps:
                return "collect_info"
            return "escalate"

    return "answer"


def decide_post_turn_transition(
    *,
    clean_question: str,
    matched_metas: list[dict],
    parsed_output: StructuredAgentOutput,
    known_facts: dict[str, str],
    collect_step_count: int,
    max_collect_steps: int = MAX_COLLECT_STEPS,
    api_policy_hint: str = "",
) -> tuple[str, str]:
    """Проверяет ответ модели и возвращает итоговые `(final_reply, target_status)`.

    `target_status` одно из: `"AUTO_SUPPORT"`, `"COLLECTING_INFO"`, `"HUMAN_MODE"`.
    """
    reply = parsed_output.reply.strip()

    if api_policy_hint == "auto_resolve":
        return _strip_premature_transfer_sentence(reply), "AUTO_SUPPORT"
    if api_policy_hint == "collect_more" and (collect_step_count + 1) < max_collect_steps:
        return _strip_premature_transfer_sentence(reply), "COLLECTING_INFO"
    if api_policy_hint == "escalate":
        if "специалист" not in reply.lower() and "администрац" not in reply.lower():
            reply = f"{reply}\n\n{TRANSFER_ANSWER}".strip() if reply else TRANSFER_ANSWER
        return reply, "HUMAN_MODE"

    if is_informational_question(clean_question):
        return reply, "AUTO_SUPPORT"

    governing = _select_governing_item(matched_metas, clean_question)
    if governing is not None:
        req_human, checklist = _extract_checklist_from_meta_or_item(governing)
        if req_human:
            missing = compute_missing_checklist(checklist, known_facts, clean_question)
            can_escalate_early = (
                parsed_output.from_json
                and parsed_output.ready_for_staff
                and not _looks_like_still_collecting(reply)
            )
            if checklist and missing and (collect_step_count + 1) < max_collect_steps and not can_escalate_early:
                return _strip_premature_transfer_sentence(reply), "COLLECTING_INFO"
            if "специалист" not in reply.lower() and "администрац" not in reply.lower():
                reply = f"{reply}\n\n{TRANSFER_ANSWER}".strip() if reply else TRANSFER_ANSWER
            return reply, "HUMAN_MODE"

        if _looks_like_still_collecting(reply):
            return _strip_premature_transfer_sentence(reply), "AUTO_SUPPORT"
        if _is_external_network_article(governing) and _EXTERNAL_NETWORK_VERDICT_RE.search(reply):
            return _strip_premature_transfer_sentence(reply), "AUTO_SUPPORT"
        if parsed_output.needs_human and parsed_output.ready_for_staff:
            return reply, "HUMAN_MODE"
        return reply, "AUTO_SUPPORT"

    # 3. Если статей в RAG не нашлось (matched_metas пуст, напр. короткий диалог или FakeAgent в тестах)
    if parsed_output.needs_human and not _looks_like_still_collecting(reply):
        return reply, "HUMAN_MODE"
    if parsed_output.needs_human:
        return _strip_premature_transfer_sentence(reply), "AUTO_SUPPORT"
    return reply, "AUTO_SUPPORT"
