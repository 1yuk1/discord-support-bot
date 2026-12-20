"""Асинхронный read-only клиент внутреннего Integration API сервера.

Поддерживает методы спецификации Integration API для ИИ поддержки:
- GET  /whoami               — проверка ключа при старте бота
- GET  /punishments?nick=... — активные бан и мут (ANTICHEAT / MODERATOR)
- GET  /catalog              — каталог товаров (кэш 10 мин) для подбора productId
- POST /purchases/check      — проверка статуса покупки на сайте

Ключевые гарантии безопасности и надёжности:
- По умолчанию полностью выключен (`SERVER_API_ENABLED = false`).
- URL и ключ задаются ТОЛЬКО в конфигурации сервера (`settings.toml` / env) и
  никогда не хардкодятся в коде, не попадают в промпты и логи ошибок.
- Авторизация через заголовок `X-Api-Key`.
- Если известна шапка тикета (`ticket_header_nick`), запросы разрешены ТОЛЬКО для
  ника владельца тикета — пробить чужой аккаунт через чат нельзя.
- Встроенный лимитер запросов (<=50 req/min с запасом под лимит 60 req/min),
  кулдаун при 429/502/401 и ограничение размера кэша для долгого аптайма.
- Любой сбой/таймаут/5xx/429 возвращает `status="unavailable"` и запрещает модели
  утверждать «бана нет» или «покупки нет».
- Использует прямой `httpx.AsyncClient(proxy=...)` без `AsyncHTTPTransport` (SOCKS5).
"""

from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import re
import time

import httpx

from bot import proxy, settings
from bot.logging_setup import logger

_NICK_VALID_RE = re.compile(r"^[A-Za-z0-9_]{3,16}$")
_LEGACY_NICK_VALID_RE = re.compile(r"^[A-Za-z0-9_]{3,20}$")
_CACHE_TTL_SECONDS = 45.0
_CATALOG_CACHE_TTL_SECONDS = 600.0
_MAX_CACHE_ENTRIES = 256
_MAX_REQUESTS_PER_MINUTE = 50
_MSK_TZ = timezone(timedelta(hours=3))

# Интенты для автоматического вызова API без траты токенов LLM.
_PUNISHMENT_INTENT_RE = re.compile(
    r"(?:\b(?:забанил\w*|заблокирован\w*|получил\s+бан|в\s+бане|причин\w*\s+бана|"
    r"за\s+что\s+(?:бан|мут|забанил|замутил)|сколько\s+(?:до\s+разбана|осталось\s+(?:бана|мута))|"
    r"обжалов\w*|апелляц\w*|античит\w*|замутил\w*|дали\s+мут|в\s+муте|"
    r"есть\s+ли\s+(?:у\s+меня\s+)?(?:бан|мут)|(?:бан|мут)\s+на\s+(?:нике|аккаунте)|"
    r"мой\s+бан|мой\s+мут|banned|muted)\b|"
    r"\b(?:провер\w*|посмотр\w*|узна\w*|подскаж\w*|скаж\w*)[^\n.!?]{0,40}\b(?:бан|мут|наказан\w*|блокировк\w*)\b)",
    re.IGNORECASE,
)
_PRICE_ONLY_RE = re.compile(
    r"\b(?:сколько\s+стоит|цена|прайс|стоимость|как\s+купить|где\s+купить|как\s+оплатить)\b",
    re.IGNORECASE,
)
_PURCHASE_INTENT_RE = re.compile(
    r"\b(?:не\s+приш[её]л\w*|не\s+выдал\w*|не\s+зачислил\w*|оплатил\w*|купил\w*|"
    r"подар(?:ок|или)|чек\w*|заказ\w*|плат[её]ж\w*|easydonate|возврат\s+денег|деньги\s+списал\w*)\b",
    re.IGNORECASE,
)
_DONATE_CONTEXT_RE = re.compile(
    r"\b(?:донат\w*|привилеги\w*|леденц\w*|ключ\w*|разбан\w*|размут\w*|титул\w*|префикс\w*|"
    r"оплат\w*|плат[её]ж\w*|чек\w*|easydonate|сайт\w*|sinussmp\.com|деньги|списал\w*|руб\w*|₽|"
    r"vip|mvp|wizard|pro|mystic|unity|elite|custom|spawnfly)\b",
    re.IGNORECASE,
)
_INGAME_TRADE_RE = re.compile(r"(?:/order|/ah\b|\bаукцион\w*|\bскупщик\w*)", re.IGNORECASE)
_BOOSTY_ONLY_RE = re.compile(r"\b(?:boosty|бусти)\b", re.IGNORECASE)
_SITE_HINT_RE = re.compile(
    r"\b(?:сайт\w*|sinussmp\.com|easydonate|номер\s+заказа|id\s+платежа|сбп|по\s+карте|через\s+карт\w*)\b",
    re.IGNORECASE,
)

# Извлечение критериев покупки из текста игрока (и истории).
_PAYMENT_ID_LABELED_RE = re.compile(
    r"(?:id\s*платеж\w*|номер\s*(?:платеж\w*|чека|транзакц\w*)|payment\s*id|чек\s*#?)\s*[:=#№-]?\s*#?([A-Za-z0-9_-]{6,32})",
    re.IGNORECASE,
)
_ORDER_NUM_LABELED_RE = re.compile(
    r"(?:номер\s*заказ\w*|заказ\s*#?|order\s*(?:number|id)?)\s*[:=#№-]?\s*#?(\d{4,22})\b",
    re.IGNORECASE,
)
_LONG_DIGITS_RE = re.compile(r"(?<!\d)(\d{7,22})(?!\d)")
_PHONE_LIKE_RE = re.compile(r"(?<!\d)(?:\+?\s*7|8)[\s()-]*9\d{2}[\s()-]*\d{3}[\s()-]*\d{2}[\s()-]*\d{2}(?!\d)")
_AMOUNT_RE = re.compile(
    r"(?<!\d)(\d{2,6}(?:[.,]\d{1,2})?)\s*(?:₽|руб(?:\.|л[еяей])?|р\b|rub\b)",
    re.IGNORECASE,
)
_DATE_ISO_RE = re.compile(r"\b(20\d{2})-(\d{2})-(\d{2})\b")
_DATE_DMY_RE = re.compile(r"\b(\d{1,2})\.(\d{1,2})(?:\.(20\d{2}|\d{2}))?\b")


@dataclass(frozen=True)
class ApiLookupResult:
    """Совместимый результат для lookup_player_context (и существующих тестов)."""

    status: str  # "disabled" | "forbidden" | "invalid_nick" | "unavailable" | "ok"
    public_hint: str = ""
    staff_fields: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class IntegrationApiResult:
    """Результат проверки через SinusSMP Integration API."""

    kind: str  # "punishments" | "purchase" | "whoami"
    status: str  # "ok" | "not_found" | "need_criteria" | "nick_mismatch" | "payment_id_not_found" | "invalid_nick" | "forbidden" | "unavailable" | "disabled"
    prompt_context: str = ""
    recommended_policy: str = ""  # "auto_resolve" | "collect_more" | "escalate" | "unavailable" | ""
    raw_data: dict = field(default_factory=dict)


def validate_authorized_nickname(requested_nick: str, ticket_header_nick: str) -> str | None:
    """Разрешает запрос к API только для валидного ника владельца тикета из шапки анкеты."""
    header = (ticket_header_nick or "").strip()
    target = (requested_nick or header).strip()
    if not header or not target:
        return None
    if not _LEGACY_NICK_VALID_RE.fullmatch(target):
        return None
    if target.lower() != header.lower():
        logger.warning(
            "Заблокирована попытка запроса Server API для чужого ника | requested=%s | owner=%s",
            target,
            header,
        )
        return None
    return header


def _resolve_target_nick(requested_nick: str, ticket_header_nick: str) -> tuple[str | None, str]:
    """Проверяет допустимый ник (3-16 символов) с приоритетом владельца из шапки тикета."""
    header = (ticket_header_nick or "").strip()
    target = (requested_nick or header).strip()

    if header:
        if not target:
            target = header
        if target.lower() != header.lower():
            logger.warning(
                "Заблокирована попытка запроса Integration API для чужого ника | requested=%s | owner=%s",
                target,
                header,
            )
            return None, "forbidden"
        if not _NICK_VALID_RE.fullmatch(header):
            return None, "invalid_nick"
        return header, "ok"

    if not target or not _NICK_VALID_RE.fullmatch(target):
        return None, "invalid_nick"
    return target, "ok"


def _format_msk_iso(raw_iso: str | None) -> str:
    """Форматирует ISO 8601 время по Москве в человекочитаемый вид."""
    if not raw_iso:
        return ""
    text = str(raw_iso).strip()
    try:
        dt = datetime.fromisoformat(text)
        if dt.tzinfo is not None:
            dt = dt.astimezone(_MSK_TZ)
        return dt.strftime("%d.%m.%Y %H:%M по Москве")
    except ValueError:
        return text


def _days_since_iso(raw_iso: str | None) -> float | None:
    if not raw_iso:
        return None
    try:
        dt = datetime.fromisoformat(str(raw_iso).strip())
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=_MSK_TZ)
        now_msk = datetime.now(_MSK_TZ)
        return (now_msk - dt.astimezone(_MSK_TZ)).total_seconds() / 86400.0
    except ValueError:
        return None


def _extract_purchase_criteria(text: str, *, now_msk: datetime | None = None) -> dict:
    """Извлекает paymentId, orderNumber, amount и date (ГГГГ-ММ-ДД) из текста игрока."""
    src = text or ""
    low = src.lower()
    criteria: dict = {}

    m_pay = _PAYMENT_ID_LABELED_RE.search(src)
    if m_pay:
        cand = m_pay.group(1).strip("# ")
        if sum(ch.isdigit() for ch in cand) >= 4:
            criteria["paymentId"] = cand

    m_ord = _ORDER_NUM_LABELED_RE.search(src)
    if m_ord and "paymentId" not in criteria:
        # По спецификации paymentId ищет и среди ID платёжной системы, и среди номеров заказов сайта —
        # отправлять его как paymentId безопаснее, если игрок перепутал номер заказа и ID платежа.
        criteria["paymentId"] = m_ord.group(1).strip("# ")

    if "paymentId" not in criteria and "orderNumber" not in criteria:
        # Длинные числа (7-22 цифры), исключая URL, Discord-упоминания и номера телефонов
        cleaned_src = re.sub(r"https?://\S+", " ", src)
        cleaned_src = re.sub(r"<[@#&!]*\d+>", " ", cleaned_src)
        cleaned_src = _PHONE_LIKE_RE.sub(" ", cleaned_src)
        for m_num in _LONG_DIGITS_RE.finditer(cleaned_src):
            cand = m_num.group(1)
            criteria["paymentId"] = cand
            break

    m_amt = _AMOUNT_RE.search(src)
    if m_amt:
        try:
            criteria["amount"] = float(m_amt.group(1).replace(",", "."))
        except ValueError:
            pass

    now = now_msk or datetime.now(_MSK_TZ)
    m_iso = _DATE_ISO_RE.search(src)
    if m_iso:
        criteria["date"] = f"{m_iso.group(1)}-{m_iso.group(2)}-{m_iso.group(3)}"
    else:
        m_dmy = _DATE_DMY_RE.search(src)
        if m_dmy:
            day = int(m_dmy.group(1))
            month = int(m_dmy.group(2))
            year_raw = m_dmy.group(3)
            year = int(year_raw) if year_raw and len(year_raw) == 4 else (
                2000 + int(year_raw) if year_raw else now.year
            )
            if 1 <= month <= 12 and 1 <= day <= 31:
                try:
                    criteria["date"] = datetime(year, month, day).strftime("%Y-%m-%d")
                except ValueError:
                    pass
        elif re.search(r"\bсегодня\b", low):
            criteria["date"] = now.strftime("%Y-%m-%d")
        elif re.search(r"\bвчера\b", low):
            criteria["date"] = (now - timedelta(days=1)).strftime("%Y-%m-%d")
        elif re.search(r"\bпозавчера\b", low):
            criteria["date"] = (now - timedelta(days=2)).strftime("%Y-%m-%d")

    return criteria


def match_product_id(text: str, catalog: list[dict] | None) -> int | None:
    """Подбирает productId из каталога по словам игрока (только при однозначном совпадении)."""
    if not text or not catalog:
        return None
    low = text.lower().replace("ё", "е")

    # Собираем (длина_фразы, productId) по названиям вариаций и товаров — приоритет у более точного совпадения.
    candidates: list[tuple[int, int]] = []
    for item in catalog:
        if not isinstance(item, dict) or item.get("productId") is None:
            continue
        try:
            pid = int(item["productId"])
        except (TypeError, ValueError):
            continue

        names: list[str] = []
        base_name = str(item.get("name") or "").strip().lower().replace("ё", "е")
        if len(base_name) >= 3:
            names.append(base_name)
        for var in item.get("variations") or []:
            if isinstance(var, dict):
                vname = str(var.get("name") or "").strip().lower().replace("ё", "е")
                if len(vname) >= 3:
                    names.append(vname)

        best_len = 0
        for name in names:
            # Слово целиком или корень для русских окончаний (леденцы / леденцов)
            stem = name[:-1] if len(name) >= 6 and name[-1] in "ыиаяоеу" else name
            if re.search(rf"(?<![a-zа-я0-9_]){re.escape(name)}(?![a-zа-я0-9_+])", low):
                best_len = max(best_len, len(name) + 2)
            elif len(stem) >= 5 and stem in low:
                best_len = max(best_len, len(stem))
        if best_len > 0:
            candidates.append((best_len, pid))

    if not candidates:
        return None
    candidates.sort(key=lambda pair: pair[0], reverse=True)
    top_len, top_pid = candidates[0]
    # Если два разных productId набрали одинаковую максимальную длину — неоднозначно, не гадаем.
    if any(length == top_len and pid != top_pid for length, pid in candidates[1:]):
        return None
    return top_pid


class ServerApiClient:
    """Асинхронный read-only клиент внутреннего Integration API."""

    def __init__(self, retry_delay_seconds: float = 1.5, max_rpm: int = _MAX_REQUESTS_PER_MINUTE) -> None:
        self._cache: dict[tuple, tuple[float, object]] = {}
        self._catalog_cache: tuple[float, list[dict]] | None = None
        self._retry_delay_seconds = retry_delay_seconds
        self._max_rpm = max(int(max_rpm), 1)
        self._request_timestamps: deque[float] = deque()
        self._cooldown_until: float = 0.0

    @property
    def is_enabled(self) -> bool:
        return bool(
            getattr(settings, "SERVER_API_ENABLED", False)
            and getattr(settings, "SERVER_API_URL", "")
            and getattr(settings, "SERVER_API_KEY", "")
        )

    def _resolve_proxy(self) -> str | None:
        use_proxy = bool(settings.USE_PROXY and getattr(settings, "SERVER_API_USE_PROXY", False))
        if not use_proxy:
            return None
        return proxy.get_active_proxy() or proxy.build_proxy_url()

    def _base_url(self) -> str:
        return str(getattr(settings, "SERVER_API_URL", "") or "").strip().rstrip("/")

    def _prune_cache(self, now: float) -> None:
        if len(self._cache) <= _MAX_CACHE_ENTRIES:
            return
        expired = [k for k, (exp, _) in self._cache.items() if exp <= now]
        for k in expired:
            self._cache.pop(k, None)
        while len(self._cache) > _MAX_CACHE_ENTRIES:
            oldest_key = next(iter(self._cache))
            self._cache.pop(oldest_key, None)

    def _allow_request(self, now: float) -> bool:
        if now < self._cooldown_until:
            return False
        cutoff = now - 60.0
        while self._request_timestamps and self._request_timestamps[0] <= cutoff:
            self._request_timestamps.popleft()
        if len(self._request_timestamps) >= self._max_rpm:
            return False
        self._request_timestamps.append(now)
        return True

    def _build_client_kwargs(self, *, is_post: bool = False) -> dict:
        api_key = str(getattr(settings, "SERVER_API_KEY", "") or "")
        timeout_sec = float(getattr(settings, "SERVER_API_TIMEOUT_SECONDS", 15.0) or 15.0)
        resolved_proxy = self._resolve_proxy()

        headers = {
            "X-Api-Key": api_key,
            "Accept": "application/json",
        }
        if is_post:
            headers["Content-Type"] = "application/json"

        client_kwargs: dict = {"timeout": timeout_sec, "headers": headers}
        if resolved_proxy:
            client_kwargs["proxy"] = resolved_proxy
        return client_kwargs

    async def _request(
        self,
        method: str,
        endpoint_path: str,
        *,
        params: dict[str, str] | None = None,
        json_body: dict | None = None,
        retry_on_503: bool = True,
    ) -> tuple[int, object | None]:
        """Выполняет HTTP-запрос к Integration API. Возвращает `(status_code, parsed_json_or_none)`."""
        base_url = self._base_url()
        if not base_url:
            return 0, None

        now = time.time()
        if not self._allow_request(now):
            logger.warning("Integration API пропущен (лимит RPM или кулдаун) | endpoint=%s", endpoint_path)
            return 429, None

        url = f"{base_url}/{endpoint_path.lstrip('/')}"
        attempts = 2 if retry_on_503 else 1

        for attempt in range(1, attempts + 1):
            client_kwargs = self._build_client_kwargs(is_post=(method.upper() == "POST"))
            try:
                async with httpx.AsyncClient(**client_kwargs) as client:
                    if method.upper() == "POST":
                        resp = await client.post(url, json=json_body)
                    else:
                        resp = await client.get(url, params=params)
            except httpx.TimeoutException:
                # Не логируем полный URL из исключения и не повторяем 15с таймаут, чтобы не вешать тикет.
                logger.warning("Integration API таймаут (%s %s)", method, endpoint_path)
                return 0, None
            except Exception as exc:
                # Логируем только тип ошибки без текста исключения (httpx может включать полный URL).
                logger.warning(
                    "Integration API сетевой сбой (%s %s): %s",
                    method,
                    endpoint_path,
                    exc.__class__.__name__,
                )
                return 0, None

            status_code = resp.status_code
            parsed = None
            try:
                parsed = resp.json()
            except Exception:
                parsed = None

            if status_code == 503 and attempt < attempts:
                logger.warning("Integration API 503 (%s), повторная попытка...", endpoint_path)
                if self._retry_delay_seconds > 0:
                    await asyncio.sleep(self._retry_delay_seconds)
                continue

            if status_code == 401:
                self._cooldown_until = time.time() + 300.0
                logger.error("Integration API 401 unauthorized — проверьте SERVER_API_KEY (пауза 300с)")
            elif status_code == 429:
                self._cooldown_until = time.time() + 60.0
                logger.warning("Integration API 429 rate_limited (%s, пауза 60с)", endpoint_path)
            elif status_code == 502:
                self._cooldown_until = time.time() + 30.0
                logger.warning("Integration API 502 (%s, пауза 30с)", endpoint_path)
            elif status_code >= 500:
                logger.warning("Integration API HTTP %s (%s)", status_code, endpoint_path)

            return status_code, parsed

        return 0, None

    async def _get_json(self, endpoint_path: str, params: dict[str, str]) -> dict | None:
        """Совместимый внутренний хелпер для lookup_player_context."""
        code, data = await self._request("GET", endpoint_path, params=params, retry_on_503=False)
        if code == 200 and isinstance(data, dict):
            return data
        return None

    async def whoami(self) -> dict | None:
        """GET /whoami — проверка рабочего API-ключа при запуске."""
        if not self.is_enabled:
            return None
        code, data = await self._request("GET", "/whoami", retry_on_503=False)
        if code == 200 and isinstance(data, dict):
            return data
        return None

    async def get_catalog(self) -> list[dict] | None:
        """GET /catalog с кэшем на 10 минут."""
        if not self.is_enabled:
            return None
        now = time.time()
        if self._catalog_cache is not None and self._catalog_cache[0] > now:
            return self._catalog_cache[1]
        code, data = await self._request("GET", "/catalog", retry_on_503=True)
        if code == 200 and isinstance(data, list):
            self._catalog_cache = (now + _CATALOG_CACHE_TTL_SECONDS, data)
            return data
        return None

    async def check_punishments(
        self,
        nick: str,
        *,
        discord_user_id: int = 0,
        ticket_header_nick: str = "",
    ) -> IntegrationApiResult:
        """GET /punishments?nick=... — проверяет активные бан и мут игрока."""
        if not self.is_enabled:
            return IntegrationApiResult(kind="punishments", status="disabled")

        verified_nick, nick_status = _resolve_target_nick(nick, ticket_header_nick)
        if verified_nick is None:
            if nick_status == "forbidden":
                return IntegrationApiResult(
                    kind="punishments",
                    status="forbidden",
                    prompt_context=(
                        "ДАННЫЕ ИЗ API SINUSSMP: Проверка чужого ника заблокирована политикой безопасности. "
                        "Можно проверять только ник владельца этого тикета."
                    ),
                    recommended_policy="collect_more",
                )
            return IntegrationApiResult(
                kind="punishments",
                status="invalid_nick",
                prompt_context=(
                    "ДАННЫЕ ИЗ API SINUSSMP: Точный игровой ник ещё не указан или некорректен "
                    "(нужно 3–16 символов: латиница, цифры и «_»). Попросите игрока указать точный ник."
                ),
                recommended_policy="collect_more",
            )

        cache_key = ("punishments", int(discord_user_id), verified_nick.lower())
        now = time.time()
        cached = self._cache.get(cache_key)
        if cached is not None and cached[0] > now and isinstance(cached[1], IntegrationApiResult):
            return cached[1]

        code, data = await self._request("GET", "/punishments", params={"nick": verified_nick}, retry_on_503=True)
        if code == 200 and isinstance(data, dict):
            result = self._format_punishments_result(verified_nick, data)
            self._prune_cache(now)
            self._cache[cache_key] = (now + _CACHE_TTL_SECONDS, result)
            return result

        if code == 400 and isinstance(data, dict) and data.get("message"):
            return IntegrationApiResult(
                kind="punishments",
                status="invalid_nick",
                prompt_context=f"ДАННЫЕ ИЗ API SINUSSMP: {data['message']}",
                recommended_policy="collect_more",
                raw_data=data,
            )

        msg = (
            data.get("message")
            if isinstance(data, dict) and data.get("message")
            else "Сейчас не удалось проверить наказания. Не говорите игроку, что наказаний нет: повторите позже или передайте тикет администратору."
        )
        return IntegrationApiResult(
            kind="punishments",
            status="unavailable",
            prompt_context=f"ДАННЫЕ ИЗ API SINUSSMP (ОШИБКА ПРОВЕРКИ): {msg}",
            recommended_policy="unavailable",
            raw_data=data if isinstance(data, dict) else {},
        )

    @staticmethod
    def _format_punishments_result(nick: str, data: dict) -> IntegrationApiResult:
        ban = data.get("activeBan")
        mute = data.get("activeMute")
        lines = [f"ДАННЫЕ ИЗ API SINUSSMP (проверка наказаний для ника {data.get('nick') or nick}, ответ 200 OK):"]
        recommended = "collect_more"

        if isinstance(ban, dict):
            issued_by = str(ban.get("issuedBy") or "").upper()
            reason = str(ban.get("reason") or "").strip() or "не указана"
            issued_at = _format_msk_iso(ban.get("issuedAt"))
            permanent = bool(ban.get("permanent"))
            until_str = "навсегда (бессрочный)" if permanent else f"до {_format_msk_iso(ban.get('until'))}"
            who_ru = "античит / система сервера" if issued_by == "ANTICHEAT" else "модератор"
            lines.append(
                f"- Активный БАН: выдан ({who_ru}), причина: «{reason}», "
                f"выдан {issued_at}, срок: {until_str}."
            )
            if issued_by == "ANTICHEAT":
                lines.append(
                    "- ПРАВИЛО ПО БАНУ АНТИЧИТА: такие баны не снимают и проверки по ним не проводятся. "
                    "Объясни это игроку обычными словами (не называй код ANTICHEAT) и заверши тикет БЕЗ передачи специалисту."
                )
                recommended = "auto_resolve"
            else:
                age_days = _days_since_iso(ban.get("issuedAt"))
                if age_days is not None and age_days > 3.0:
                    lines.append(
                        f"- ВАЖНО: с момента выдачи бана прошло более 3 дней (~{int(age_days)} дн.). "
                        "По правилам срок обжалования — максимум 3 дня, заявки позже этого срока отклоняются автоматически. "
                        "Сообщи игроку причину, дату по Москве и это правило; НЕ передавай на специалиста."
                    )
                    recommended = "auto_resolve"
                else:
                    lines.append(
                        "- Бан выдан модератором менее 3 дней назад: назови причину, дату и срок по Москве. "
                        "Не обещай разбан. Если игрок только спрашивал причину/срок — просто ответь; если хочет обжаловать — дособери скрин/видео."
                    )
                    recommended = "collect_more"
        else:
            lines.append("- Активного бана на этом нике сейчас нет.")

        if isinstance(mute, dict):
            reason = str(mute.get("reason") or "").strip() or "не указана"
            issued_at = _format_msk_iso(mute.get("issuedAt"))
            permanent = bool(mute.get("permanent"))
            until_str = "навсегда (бессрочный)" if permanent else f"до {_format_msk_iso(mute.get('until'))}"
            lines.append(
                f"- Активный МУТ: причина: «{reason}», выдан {issued_at}, срок: {until_str}."
            )
            if not isinstance(ban, dict):
                recommended = "auto_resolve"
        else:
            lines.append("- Активного мута на этом нике сейчас нет.")

        if not isinstance(ban, dict) and not isinstance(mute, dict):
            lines.append(
                "- ПРИМЕЧАНИЕ: такой ответ приходит и если ника никогда не было на сервере, либо игрок попал на чужой забаненный IP. "
                "Если игрок уверен, что забанен — попроси перепроверить точный ник и прислать текст/скрин экрана входа."
            )
            recommended = "collect_more"

        lines.append("Не показывай игроку сырые названия полей и коды API. Время указывай «по Москве».")
        return IntegrationApiResult(
            kind="punishments",
            status="ok",
            prompt_context="\n".join(lines),
            recommended_policy=recommended,
            raw_data=data,
        )

    async def check_purchase(
        self,
        *,
        nick: str,
        payment_id: str = "",
        order_number: str = "",
        product_id: int | None = None,
        amount: float | None = None,
        date: str = "",
        discord_user_id: int = 0,
        ticket_header_nick: str = "",
    ) -> IntegrationApiResult:
        """POST /purchases/check — проверяет статус покупки игрока на сайте."""
        if not self.is_enabled:
            return IntegrationApiResult(kind="purchase", status="disabled")

        verified_nick, nick_status = _resolve_target_nick(nick, ticket_header_nick)
        if verified_nick is None:
            if nick_status == "forbidden":
                return IntegrationApiResult(
                    kind="purchase",
                    status="forbidden",
                    prompt_context=(
                        "ДАННЫЕ ИЗ API SINUSSMP: Проверка покупок для чужого ника заблокирована. "
                        "Можно проверять только ник владельца этого тикета."
                    ),
                    recommended_policy="collect_more",
                )
            return IntegrationApiResult(
                kind="purchase",
                status="invalid_nick",
                prompt_context=(
                    "ДАННЫЕ ИЗ API SINUSSMP: Нужен точный игровой ник (3–16 символов: латиница, цифры и «_»). "
                    "Уточните ник у игрока перед проверкой покупки."
                ),
                recommended_policy="collect_more",
            )

        body: dict = {"nick": verified_nick}
        clean_pid = str(payment_id or "").strip().lstrip("#")
        clean_ord = re.sub(r"\D+", "", str(order_number or "").strip())

        if clean_pid:
            body["paymentId"] = clean_pid  # Всегда строка (бывает до 19 цифр!)
        if clean_ord:
            body["orderNumber"] = clean_ord
        if product_id is not None:
            body["productId"] = int(product_id)
        if amount is not None:
            body["amount"] = float(amount)
        # По спецификации: с paymentId или orderNumber заказ ищется за всё время, date не нужна.
        if date and not clean_pid and not clean_ord:
            body["date"] = str(date).strip()

        has_criteria = any(k in body for k in ("paymentId", "orderNumber", "productId", "amount"))
        if not has_criteria:
            return IntegrationApiResult(
                kind="purchase",
                status="need_criteria",
                prompt_context=(
                    "ДАННЫЕ ИЗ API SINUSSMP: Одного ника мало для проверки покупки на сайте. "
                    "Попросите игрока прислать номер заказа / ID платежа из чека easyDonate, "
                    "либо (если чека нет) назвать товар, точную сумму в рублях и дату покупки."
                ),
                recommended_policy="collect_more",
            )

        cache_key = ("purchase", int(discord_user_id), tuple(sorted((k, str(v)) for k, v in body.items())))
        now = time.time()
        cached = self._cache.get(cache_key)
        if cached is not None and cached[0] > now and isinstance(cached[1], IntegrationApiResult):
            return cached[1]

        code, data = await self._request("POST", "/purchases/check", json_body=body, retry_on_503=True)
        if code == 200 and isinstance(data, dict):
            result = self._format_purchase_result(verified_nick, data)
            self._prune_cache(now)
            self._cache[cache_key] = (now + _CACHE_TTL_SECONDS, result)
            return result

        if code == 422 and isinstance(data, dict):
            err_code = str(data.get("error") or "")
            msg = str(data.get("message") or "")
            if err_code == "nick_mismatch":
                return IntegrationApiResult(
                    kind="purchase",
                    status="nick_mismatch",
                    prompt_context=(
                        f"ДАННЫЕ ИЗ API SINUSSMP: {msg} "
                        "Не пытайся угадывать, на какой ник оформлен заказ (ты этого не знаешь), и не обещай перевыдачу."
                    ),
                    recommended_policy="escalate",
                    raw_data=data,
                )
            if err_code == "payment_id_not_found":
                return IntegrationApiResult(
                    kind="purchase",
                    status="payment_id_not_found",
                    prompt_context=f"ДАННЫЕ ИЗ API SINUSSMP: {msg}",
                    recommended_policy="collect_more",
                    raw_data=data,
                )

        if code == 400 and isinstance(data, dict) and data.get("message"):
            return IntegrationApiResult(
                kind="purchase",
                status=str(data.get("error") or "invalid_request"),
                prompt_context=f"ДАННЫЕ ИЗ API SINUSSMP: {data['message']}",
                recommended_policy="collect_more",
                raw_data=data,
            )

        msg = (
            data.get("message")
            if isinstance(data, dict) and data.get("message")
            else "Сейчас не удалось проверить покупку. Не говорите игроку, что её нет: повторите позже или передайте тикет администратору."
        )
        return IntegrationApiResult(
            kind="purchase",
            status="unavailable",
            prompt_context=f"ДАННЫЕ ИЗ API SINUSSMP (ОШИБКА ПРОВЕРКИ): {msg}",
            recommended_policy="unavailable",
            raw_data=data if isinstance(data, dict) else {},
        )

    @staticmethod
    def _format_purchase_result(nick: str, data: dict) -> IntegrationApiResult:
        result_code = str(data.get("result") or "").upper()
        matches = data.get("matches") if isinstance(data.get("matches"), list) else []

        if result_code != "FOUND" or not matches:
            return IntegrationApiResult(
                kind="purchase",
                status="not_found",
                prompt_context=(
                    f"ДАННЫЕ ИЗ API SINUSSMP (покупка для ника {nick}): по переданным данным заказ не найден. "
                    "Не утверждай, что игрок не платил: перепроверь ник, сумму, дату (без даты поиск идёт только за 30 дней) "
                    "или попроси точный номер из чека easyDonate. Если уже уточняли — передай администратору."
                ),
                recommended_policy="collect_more",
                raw_data=data,
            )

        statuses = [str(m.get("status") or "UNKNOWN").upper() for m in matches if isinstance(m, dict)]
        top_status = statuses[0] if statuses else "UNKNOWN"
        unique_statuses = set(statuses)

        # Противоречивые статусы (не просто DELIVERED + CANCELLED брошенной попытки)
        if len(unique_statuses) > 1 and not (unique_statuses <= {"DELIVERED", "CANCELLED"}):
            return IntegrationApiResult(
                kind="purchase",
                status="ok",
                prompt_context=(
                    f"ДАННЫЕ ИЗ API SINUSSMP (покупка для ника {nick}): найдено несколько заказов с разными статусами. "
                    "Попросите игрока прислать точный номер из чека, чтобы проверить конкретный заказ. "
                    "Не показывай игроку технические коды статусов."
                ),
                recommended_policy="collect_more",
                raw_data=data,
            )

        if top_status == "WAITING_FOR_PLAYER":
            return IntegrationApiResult(
                kind="purchase",
                status="ok",
                prompt_context=(
                    f"ДАННЫЕ ИЗ API SINUSSMP (покупка для ника {nick}): заказ оплачен и ожидает входа игрока на сервер. "
                    "Попроси игрока зайти на нужный сервер/режим, для которого куплен товар (можно также проверить /cart get). "
                    "НЕ переводи тикет администратору и не показывай технические коды."
                ),
                recommended_policy="auto_resolve",
                raw_data=data,
            )
        if top_status == "IN_PROGRESS":
            return IntegrationApiResult(
                kind="purchase",
                status="ok",
                prompt_context=(
                    f"ДАННЫЕ ИЗ API SINUSSMP (покупка для ника {nick}): заказ сейчас находится в обработке. "
                    "Попроси игрока подождать около 15 минут и затем проверить снова (перезайти на режим). "
                    "НЕ переводи тикет администратору и не показывай технические коды."
                ),
                recommended_policy="auto_resolve",
                raw_data=data,
            )
        if top_status == "REFUNDED":
            return IntegrationApiResult(
                kind="purchase",
                status="ok",
                prompt_context=(
                    f"ДАННЫЕ ИЗ API SINUSSMP (покупка для ника {nick}): по заказу оформлен возврат денег. "
                    "Сообщи игроку о возврате (срок зачисления зависит от банка). Не показывай технические коды."
                ),
                recommended_policy="auto_resolve",
                raw_data=data,
            )
        if top_status == "DELIVERED":
            return IntegrationApiResult(
                kind="purchase",
                status="ok",
                prompt_context=(
                    f"ДАННЫЕ ИЗ API SINUSSMP (покупка для ника {nick}): по данным сайта товар уже выдан на сервер. "
                    "Сообщи это обычными словами; попроси проверить нужный режим/перезайти. Если игрок уверен, что товара нет — "
                    "передай тикет администратору. Не показывай технические коды."
                ),
                recommended_policy="collect_more",
                raw_data=data,
            )
        if top_status == "NOT_PAID":
            return IntegrationApiResult(
                kind="purchase",
                status="ok",
                prompt_context=(
                    f"ДАННЫЕ ИЗ API SINUSSMP (покупка для ника {nick}): счёт создан, но оплата пока не поступила. "
                    "Сообщи это игроку; если деньги реально списались с карты, попроси чек и передадим администратору. "
                    "Не показывай технические коды."
                ),
                recommended_policy="collect_more",
                raw_data=data,
            )
        if top_status == "CANCELLED":
            return IntegrationApiResult(
                kind="purchase",
                status="ok",
                prompt_context=(
                    f"ДАННЫЕ ИЗ API SINUSSMP (покупка для ника {nick}): оплата отменена или срок действия счёта истёк. "
                    "Предложи оформить заказ заново на сайте; если деньги списались — попроси чек и передадим администратору. "
                    "Не показывай технические коды."
                ),
                recommended_policy="collect_more",
                raw_data=data,
            )

        # NEEDS_ADMIN, REVOKED, UNKNOWN или любой новый неизвестный статус
        reason_map = {
            "NEEDS_ADMIN": "при выдаче произошёл сбой, который требует ручного вмешательства администратора",
            "REVOKED": "товар по этому заказу был отозван, требуется разбор администратора",
        }
        reason_ru = reason_map.get(top_status, "заказ найден, но подробных данных о выдаче нет (требуется проверка администратора)")
        return IntegrationApiResult(
            kind="purchase",
            status="ok",
            prompt_context=(
                f"ДАННЫЕ ИЗ API SINUSSMP (покупка для ника {nick}): {reason_ru}. "
                "Не обещай выдачу или возврат, не показывай технические коды — передай тикет старшему специалисту."
            ),
            recommended_policy="escalate",
            raw_data=data,
        )

    async def inspect_ticket_context(
        self,
        text: str,
        *,
        channel_name: str = "",
        known_facts: dict[str, str] | None = None,
        header_nickname: str = "",
        discord_user_id: int = 0,
        history: list[dict] | None = None,
    ) -> IntegrationApiResult | None:
        """Автоматически определяет, нужно ли сходить в Integration API по текущему сообщению тикета."""
        if not self.is_enabled:
            return None

        facts = known_facts or {}
        combined_text = text or ""
        if history:
            recent_user_msgs = [
                str(entry.get("content") or "")
                for entry in history[-4:]
                if isinstance(entry, dict) and entry.get("role") == "user"
            ]
            combined_text = "\n".join(recent_user_msgs + [combined_text]).strip()

        if _PRICE_ONLY_RE.search(text or "") and not _PURCHASE_INTENT_RE.search(text or ""):
            return None

        nick = str(header_nickname or facts.get("nickname") or "").strip()
        ch_low = (channel_name or "").lower()

        # 1. Проверка активных банов/мутов
        if _PUNISHMENT_INTENT_RE.search(text or ""):
            return await self.check_punishments(
                nick,
                discord_user_id=discord_user_id,
                ticket_header_nick=header_nickname,
            )

        # 2. Проверка покупок на сайте (исключаем ручной Boosty и внутриигровые /ah, /order)
        is_donate_channel = "donate" in ch_low or "донат" in ch_low
        has_donate_context = is_donate_channel or bool(_DONATE_CONTEXT_RE.search(combined_text))
        is_ingame_trade = (
            not is_donate_channel
            and bool(_INGAME_TRADE_RE.search(text or ""))
            and not _SITE_HINT_RE.search(text or "")
        )
        if (
            not is_ingame_trade
            and has_donate_context
            and (_PURCHASE_INTENT_RE.search(text or "") or (is_donate_channel and _PURCHASE_INTENT_RE.search(combined_text)))
        ):
            is_boosty = (
                facts.get("payment_method") == "boosty"
                or (_BOOSTY_ONLY_RE.search(combined_text) and not _SITE_HINT_RE.search(combined_text))
            )
            if is_boosty:
                return None

            criteria = _extract_purchase_criteria(combined_text)
            payment_id = criteria.get("paymentId", "")
            order_number = criteria.get("orderNumber", "")
            amount = criteria.get("amount")
            date = criteria.get("date", "")

            primary_result: IntegrationApiResult | None = None
            if payment_id or order_number:
                # Шаг 1: ищем строго по номеру из чека (без лишних фильтров).
                primary_result = await self.check_purchase(
                    nick=nick,
                    payment_id=payment_id,
                    order_number=order_number,
                    discord_user_id=discord_user_id,
                    ticket_header_nick=header_nickname,
                )
                # Если заказ найден, nick_mismatch, запрещён, невалидный ник или API недоступен — сразу возвращаем.
                if primary_result.status not in ("not_found", "payment_id_not_found"):
                    return primary_result

            # Шаг 2 (fallback при неверном/банковском/старом ID или когда ID вообще не указан):
            # пробуем найти покупку по товару из каталога, сумме и дате.
            catalog = await self.get_catalog()
            prod_id = match_product_id(combined_text, catalog)
            if prod_id is not None or amount is not None:
                fallback_res = await self.check_purchase(
                    nick=nick,
                    product_id=prod_id,
                    amount=amount,
                    date=date,
                    discord_user_id=discord_user_id,
                    ticket_header_nick=header_nickname,
                )
                # Если передали и товар, и сумму (например, игрок назвал цену без учёта промокода) и не нашли —
                # пробуем поиск только по товару (+ дате).
                if fallback_res.status == "not_found" and prod_id is not None and amount is not None:
                    relaxed_res = await self.check_purchase(
                        nick=nick,
                        product_id=prod_id,
                        date=date,
                        discord_user_id=discord_user_id,
                        ticket_header_nick=header_nickname,
                    )
                    if relaxed_res.status == "ok":
                        return relaxed_res
                if fallback_res.status == "ok" or primary_result is None:
                    return fallback_res

            # Если ID не подошёл и альтернативных критериев ещё нет — подсказываем модели,
            # что номер мог быть от банка/СБП или с опечаткой, и просим товар, сумму и дату.
            if primary_result is not None:
                return IntegrationApiResult(
                    kind="purchase",
                    status=primary_result.status,
                    prompt_context=(
                        f"ДАННЫЕ ИЗ API SINUSSMP (покупка для ника {nick}): по указанному номеру из сообщения заказ не найден "
                        "(часто игроки присылают номер банковской операции/СБП, ошибаются в цифре или это старая покупка). "
                        "НЕ утверждай, что игрок не платил: попроси проверить номер заказа именно в письме easyDonate "
                        "ИЛИ назвать товар, точную сумму в рублях и дату покупки, чтобы проверить по ним."
                    ),
                    recommended_policy="collect_more",
                    raw_data=primary_result.raw_data,
                )

            return await self.check_purchase(
                nick=nick,
                discord_user_id=discord_user_id,
                ticket_header_nick=header_nickname,
            )

        return None

    async def lookup_player_context(
        self,
        *,
        endpoint: str,
        discord_user_id: int,
        ticket_header_nick: str,
        requested_nick: str = "",
    ) -> ApiLookupResult:
        """Совместимый read-only вызов эндпоинта с проверкой владельца тикета и коротким кэшем."""
        if not self.is_enabled:
            return ApiLookupResult(status="disabled")

        verified_nick = validate_authorized_nickname(requested_nick, ticket_header_nick)
        if verified_nick is None:
            status = "forbidden" if (requested_nick and ticket_header_nick) else "invalid_nick"
            return ApiLookupResult(status=status)

        cache_key = ("legacy", endpoint, int(discord_user_id), verified_nick.lower())
        now = time.time()
        cached = self._cache.get(cache_key)
        if cached is not None and cached[0] > now and isinstance(cached[1], ApiLookupResult):
            return cached[1]

        payload = await self._get_json(endpoint, {"nick": verified_nick})
        if payload is None:
            return ApiLookupResult(status="unavailable")

        public_hint = str(payload.get("public_status") or "")[:160]
        staff_fields = {
            str(k): str(v)[:120]
            for k, v in payload.items()
            if k in ("account_edition", "telegram_linked", "active_ban", "last_order_status", "activeBan", "activeMute")
            and v is not None
        }
        result = ApiLookupResult(status="ok", public_hint=public_hint, staff_fields=staff_fields)
        self._cache[cache_key] = (now + _CACHE_TTL_SECONDS, result)
        return result


server_api = ServerApiClient()
