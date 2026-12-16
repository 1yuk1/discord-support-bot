"""Определение необходимости передать тикет человеку.

В v2.1 грубый пре-фильтр FORCE_HUMAN_KEYWORDS сужен ТОЛЬКО до критических/необратимых
ситуаций (прямой взлом аккаунта, кража аккаунта, снос/сет базы).
Вопросы про разбан, жалобы, смену пароля, муты и недошедший донат теперь проходят
через RAG и детерминированный Policy Layer (bot/policy.py): информационные вопросы
получают прямой ответ, а заявки собирают чек-лист перед передачей специалисту.
"""

import re

# Игрок явно просит человека.
USER_HUMAN_TRANSFER_PHRASES: tuple[str, ...] = (
    "тех поддержка",
    "техподдержка",
    "переведи на человека",
    "позови человека",
    "живой человек",
    "оператор",
    "переведи на админа",
    "позови админа",
    "переведи к админу",
    "соедини с человеком",
    "хочу человека",
    "говорить с человеком",
    "поговорить с человеком",
    "пригласи человека",
    "старший специалист",
    "позови специалиста",
    "переведи на специалиста",
    "передать человеку",
    "передаю тикет",
    # английские фразы
    "call admin",
    "call moderator",
    "call mod",
    "real person",
    "human support",
    "talk to admin",
    "talk to moderator",
    "talk to a person",
    "talk to human",
    "speak to admin",
    "speak to human",
    "speak to a person",
    "contact admin",
    "need admin",
    "want admin",
    "want human",
    "want a real person",
)

TRANSFER_TAG = "[TRANSFER_TO_HUMAN]"

# Маркеры в ответе LLM.
LLM_TRANSFER_MARKERS: tuple[str, ...] = (
    TRANSFER_TAG.lower(),
    "я передам ваш тикет старшему специалисту",
    "передам ваш тикет старшему специалисту",
    "передаю ваш тикет старшему специалисту",
    "передаю тикет старшему специалисту",
    "передам тикет старшему специалисту",
    "i will transfer your ticket",
    "transferring your ticket",
    "transfer your ticket to a senior",
)


def strip_transfer_tag(text: str) -> str:
    """Удаляет служебный маркер [TRANSFER_TO_HUMAN] из текста ответа перед отправкой игроку."""
    if not text:
        return ""
    cleaned = re.sub(r"\[TRANSFER[A-Z_]*\]?", "", text, flags=re.IGNORECASE)
    return " ".join(cleaned.split()).strip()


# Узкий предохранитель на экстренные необратимые случаи компрометации аккаунта / базы.
FORCE_HUMAN_KEYWORDS: tuple[str, ...] = (
    "меня взломали",
    "взломали аккаунт",
    "взломал аккаунт",
    "украли аккаунт",
    "аккаунт украли",
    "сетнул",
    "сетнули",
    "hacked my account",
    "recover account",
    "account recovery",
)

TRANSFER_ANSWER = (
    "Я передам ваш тикет старшему специалисту. "
    "Пожалуйста, ожидайте, в ближайшее свободное время вам ответят."
)


def _contains_phrase(text: str, phrases: tuple[str, ...]) -> bool:
    if not text:
        return False
    text_lower = text.lower()
    return any(phrase in text_lower for phrase in phrases)


def is_user_human_transfer(text: str) -> bool:
    """Игрок явно просит перевести на человека."""
    return _contains_phrase(text, USER_HUMAN_TRANSFER_PHRASES)


_CONDITIONAL_TRANSFER_RE = re.compile(
    r"(?:как\s+только|после\s+(?:этого|того\s+как)|когда\s+(?:вы\s+)?(?:пришл|скин|отправ|укаж|напиш)|"
    r"если\s+(?:вы\s+)?(?:пришл|скин|отправ|не\s+помож))"
    r"[^.!?\n]{0,100}"
    r"(?:передам|передаю)\s+(?:ваш\s+)?тикет\s+старшему\s+специалисту",
    re.IGNORECASE,
)


def is_llm_human_transfer(text: str) -> bool:
    """Ответ LLM содержит обещание немедленно передать тикет человеку.

    Условные фразы вида «Как только пришлёте данные — я передам ваш тикет
    старшему специалисту» не должны преждевременно блокировать диалог.
    """
    if not text:
        return False
    if re.search(r"\[TRANSFER[A-Z_]*\]?", text, flags=re.IGNORECASE):
        return True
    cleaned = _CONDITIONAL_TRANSFER_RE.sub("", text)
    return _contains_phrase(cleaned, LLM_TRANSFER_MARKERS)


def should_force_human_transfer(text: str) -> bool:
    """Экстренная тема компрометации, требующая немедленного перевода на специалиста."""
    return _contains_phrase(text, FORCE_HUMAN_KEYWORDS)
