"""Безопасный read-only задел под внутренний HTTP API сервера SinusSMP.

Ключевые гарантии безопасности:
- По умолчанию полностью выключен (`SERVER_API_ENABLED = false`).
- Запросы выполняются ТОЛЬКО для ника владельца тикета из проверенной шапки анкеты
  (`header_nickname`), блокируя попытки пробить чужой аккаунт через чат.
- Сбой/таймаут API всегда возвращает `status="unavailable"` (никогда не трактуется как «банов нет»).
- Кэшируются только успешные ответы на короткий TTL, с привязкой к контексту пользователя.
- Использует прямой `httpx.AsyncClient(proxy=...)` без `HTTPTransport` (совместимо с SOCKS5).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
import time

import httpx

from bot import proxy, settings
from bot.logging_setup import logger

_NICK_VALID_RE = re.compile(r"^[A-Za-z0-9_]{3,20}$")
_CACHE_TTL_SECONDS = 45.0


@dataclass(frozen=True)
class ApiLookupResult:
    status: str  # "disabled" | "forbidden" | "invalid_nick" | "unavailable" | "ok"
    public_hint: str = ""
    staff_fields: dict[str, str] = field(default_factory=dict)


def validate_authorized_nickname(requested_nick: str, ticket_header_nick: str) -> str | None:
    """Разрешает запрос к API только для валидного ника владельца тикета из шапки анкеты."""
    header = (ticket_header_nick or "").strip()
    target = (requested_nick or header).strip()
    if not header or not target:
        return None
    if not _NICK_VALID_RE.fullmatch(target):
        return None
    if target.lower() != header.lower():
        logger.warning(
            "Заблокирована попытка запроса Server API для чужого ника | requested=%s | owner=%s",
            target,
            header,
        )
        return None
    return header


class ServerApiClient:
    """Асинхронный read-only клиент внутреннего API проекта (включается после выдачи документации/ключа)."""

    def __init__(self) -> None:
        self._cache: dict[tuple[str, int, str], tuple[float, ApiLookupResult]] = {}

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

    async def _get_json(self, endpoint_path: str, params: dict[str, str]) -> dict | None:
        base_url = str(getattr(settings, "SERVER_API_URL", "") or "").rstrip("/")
        api_key = str(getattr(settings, "SERVER_API_KEY", "") or "")
        timeout_sec = float(getattr(settings, "SERVER_API_TIMEOUT_SECONDS", 5.0) or 5.0)
        resolved_proxy = self._resolve_proxy()

        headers = {"Authorization": f"Bearer {api_key}", "Accept": "application/json"}
        client_kwargs: dict = {"timeout": timeout_sec, "headers": headers}
        if resolved_proxy:
            client_kwargs["proxy"] = resolved_proxy

        try:
            async with httpx.AsyncClient(**client_kwargs) as client:
                resp = await client.get(f"{base_url}/{endpoint_path.lstrip('/')}", params=params)
                resp.raise_for_status()
                data = resp.json()
                return data if isinstance(data, dict) else None
        except Exception as exc:
            logger.warning("Server API недоступен (%s): %s", endpoint_path, exc)
            return None

    async def lookup_player_context(
        self,
        *,
        endpoint: str,
        discord_user_id: int,
        ticket_header_nick: str,
        requested_nick: str = "",
    ) -> ApiLookupResult:
        """Безопасный вызов read-only эндпоинта с проверкой владельца тикета и коротким кэшем."""
        if not self.is_enabled:
            return ApiLookupResult(status="disabled")

        verified_nick = validate_authorized_nickname(requested_nick, ticket_header_nick)
        if verified_nick is None:
            status = "forbidden" if (requested_nick and ticket_header_nick) else "invalid_nick"
            return ApiLookupResult(status=status)

        cache_key = (endpoint, int(discord_user_id), verified_nick.lower())
        now = time.time()
        cached = self._cache.get(cache_key)
        if cached is not None and cached[0] > now:
            return cached[1]

        payload = await self._get_json(endpoint, {"nickname": verified_nick})
        if payload is None:
            return ApiLookupResult(status="unavailable")

        # В ответ игроку никогда не прокидываются сырые IP, реквизиты или внутренние причины АЧ
        public_hint = str(payload.get("public_status") or "")[:160]
        staff_fields = {
            str(k): str(v)[:120]
            for k, v in payload.items()
            if k in ("account_edition", "telegram_linked", "active_ban", "last_order_status")
            and v is not None
        }
        result = ApiLookupResult(status="ok", public_hint=public_hint, staff_fields=staff_fields)
        self._cache[cache_key] = (now + _CACHE_TTL_SECONDS, result)
        return result


server_api = ServerApiClient()
