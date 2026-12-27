"""Работа с LLM через OpenRouter и резервный OpenAI-совместимый провайдер.

Поддерживает:
- нативный асинхронный стек (`AsyncOpenAI` + `httpx.AsyncClient(proxy=resolved_proxy)` напрямую
  без `HTTPTransport`, сохраняя полную совместимость с SOCKS5/SOCKS5H/HTTP прокси);
- неблокирующее скачивание и умное сжатие скриншотов через `bot.images`;
- синхронный фасад (`generate_answer`, `compose_reminder`, `summarize_ticket`) для обратной
  совместимости с существующими тестами и CLI-вызовами.
"""

from __future__ import annotations

import asyncio
import base64
from dataclasses import dataclass, field
import inspect
import random
import re
import threading
import time

import httpx

from bot import incidents, proxy, settings
from bot.escalation import TRANSFER_ANSWER
from bot.filters import (
    IMAGE_ONLY_PLACEHOLDER,
    extract_ticket_problem_text,
    is_short_clarification,
)
from bot.images import optimize_image_bytes
from bot.intake import needs_history_context, parse_ticket_message
from bot.logging_setup import log_exception, logger
from bot.metrics import metrics
from bot.prompt import prompts
from bot.proxy import build_proxy_url, get_active_proxy, normalize_proxy_url
from bot.rag import KnowledgeIndex

# Тексты ошибок для игрока. Маркер ⚠️ используется вызывающим кодом, чтобы
# отличать сбой от нормального ответа и не засчитывать его как успешный.
ERROR_PREFIX = "⚠️"
ERROR_GENERIC = f"{ERROR_PREFIX} Произошла ошибка. Попробуйте ещё раз."
ERROR_RATE_LIMIT = f"{ERROR_PREFIX} Временная перегрузка сервиса. Попробуйте через минуту."
ERROR_CONNECTION = f"{ERROR_PREFIX} Нет подключения к сервису. Попробуйте позже."
ERROR_TIMEOUT = f"{ERROR_PREFIX} AI слишком долго отвечает. Попробуйте ещё раз чуть позже."
IMAGE_LOAD_FAILED = (
    "Не удалось загрузить скриншот. Пожалуйста, отправьте его ещё раз "
    "или опишите проблему текстом."
)

# Допускаем скачивание исходных мобильных фото до 20 МБ, чтобы Pillow ужимал их до <500 КБ.
_MAX_RAW_DOWNLOAD_BYTES = 20 * 1024 * 1024


class ModelRegistry:
    """Текущая модель. Меняется командой !model / /model без рестарта."""

    def __init__(self, model: str) -> None:
        self._model = model

    def get(self) -> str:
        return self._model

    def set(self, model: str) -> str:
        previous = self._model
        self._model = model
        return previous


models = ModelRegistry(settings.OPENROUTER_MODEL)
fallback_models = ModelRegistry(settings.FALLBACK_AI_MODEL)


def _build_httpx_timeout(timeout_seconds: float) -> httpx.Timeout:
    connect_timeout = min(10.0, max(2.0, timeout_seconds * 0.2))
    pool_timeout = min(5.0, max(2.0, timeout_seconds * 0.1))
    read_timeout = max(timeout_seconds, 5.0)
    write_timeout = min(15.0, max(5.0, timeout_seconds * 0.3))
    return httpx.Timeout(
        timeout=timeout_seconds,
        connect=connect_timeout,
        read=read_timeout,
        write=write_timeout,
        pool=pool_timeout,
    )


def _proxy_options(url: str | None, *, asynchronous: bool) -> dict:
    if url and url.lower().startswith("socks4://"):
        from httpx_socks import AsyncProxyTransport, SyncProxyTransport
        transport = AsyncProxyTransport if asynchronous else SyncProxyTransport
        return {"transport": transport.from_url(url)}
    if url and url.lower().startswith("socks5h://"):
        url = "socks5://" + url.split("://", 1)[1]
    return {"proxy": url}


def _create_openai_client(
    api_key: str,
    api_url: str,
    headers: dict[str, str],
    use_proxy: bool,
    timeout_seconds: float,
    proxy_url: str | None = None,
):
    """Создаёт синхронный OpenAI-клиент с прямым httpx.Client(proxy=...) без HTTPTransport."""
    from openai import OpenAI

    httpx_timeout = _build_httpx_timeout(timeout_seconds)
    resolved_proxy = proxy_url if proxy_url is not None else (build_proxy_url() if use_proxy else None)
    if use_proxy and resolved_proxy:
        http_client = httpx.Client(timeout=httpx_timeout, **_proxy_options(resolved_proxy, asynchronous=False))
    else:
        http_client = httpx.Client(timeout=httpx_timeout)

    return OpenAI(
        api_key=api_key,
        base_url=api_url,
        default_headers=headers,
        http_client=http_client,
        max_retries=0,
    )


def _create_async_openai_client(
    api_key: str,
    api_url: str,
    headers: dict[str, str],
    use_proxy: bool,
    timeout_seconds: float,
    proxy_url: str | None = None,
):
    """Создаёт нативный AsyncOpenAI-клиент с прямым httpx.AsyncClient(proxy=...) без HTTPTransport."""
    from openai import AsyncOpenAI

    httpx_timeout = _build_httpx_timeout(timeout_seconds)
    resolved_proxy = proxy_url if proxy_url is not None else (build_proxy_url() if use_proxy else None)
    if use_proxy and resolved_proxy:
        http_client = httpx.AsyncClient(timeout=httpx_timeout, **_proxy_options(resolved_proxy, asynchronous=True))
    else:
        http_client = httpx.AsyncClient(timeout=httpx_timeout)

    return AsyncOpenAI(
        api_key=api_key,
        base_url=api_url,
        default_headers=headers,
        http_client=http_client,
        max_retries=0,
    )


@dataclass
class LlmProvider:
    """OpenAI-совместимый провайдер и его пулы синхронных/асинхронных клиентов."""

    name: str
    client: object
    model_registry: ModelRegistry
    circuit_open_until: float = 0.0
    failure_count: int = 0
    api_key: str = ""
    api_url: str = ""
    headers: dict[str, str] = field(default_factory=dict)
    use_proxy: bool = False
    timeout_seconds: float = 90.0
    current_proxy: str | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)
    _clients_by_proxy: dict[str | None, object] = field(default_factory=dict, repr=False, compare=False)
    _async_clients_by_proxy: dict[str | None, object] = field(default_factory=dict, repr=False, compare=False)

    def get_client(self, force_refresh_proxy: bool = False):
        """Потокобезопасно возвращает синхронный клиент, кэшируя его по адресу прокси."""
        if not self.use_proxy or not self.api_key:
            return self.client

        with self._lock:
            active_proxy = proxy.proxy_pool.get_next_proxy()
            if (
                self.current_proxy is not None
                and self.current_proxy not in self._clients_by_proxy
                and self.client is not None
            ):
                self._clients_by_proxy[self.current_proxy] = self.client

            if not force_refresh_proxy and active_proxy in self._clients_by_proxy:
                self.current_proxy = active_proxy
                self.client = self._clients_by_proxy[active_proxy]
                return self.client

            new_client = _create_openai_client(
                self.api_key,
                self.api_url,
                self.headers,
                use_proxy=bool(active_proxy),
                timeout_seconds=self.timeout_seconds,
                proxy_url=active_proxy,
            )
            self._clients_by_proxy[active_proxy] = new_client
            self.current_proxy = active_proxy
            self.client = new_client
            return self.client

    def get_async_client(self, force_refresh_proxy: bool = False):
        """Возвращает нативный AsyncOpenAI клиент (или тестовую заглушку, если api_key пуст)."""
        if not self.api_key:
            return self.client

        with self._lock:
            active_proxy = proxy.proxy_pool.get_next_proxy() if self.use_proxy else None
            if not force_refresh_proxy and active_proxy in self._async_clients_by_proxy:
                self.current_proxy = active_proxy
                return self._async_clients_by_proxy[active_proxy]

            new_client = _create_async_openai_client(
                self.api_key,
                self.api_url,
                self.headers,
                use_proxy=bool(self.use_proxy and active_proxy),
                timeout_seconds=self.timeout_seconds,
                proxy_url=active_proxy,
            )
            self._async_clients_by_proxy[active_proxy] = new_client
            self.current_proxy = active_proxy
            return new_client

    async def aclose(self) -> None:
        """Корректно закрывает все HTTP-клиенты провайдера при остановке бота."""
        with self._lock:
            async_clients = list(self._async_clients_by_proxy.values())
            sync_clients = list(self._clients_by_proxy.values())
            if self.client is not None and self.client not in sync_clients:
                sync_clients.append(self.client)
            self._async_clients_by_proxy.clear()
            self._clients_by_proxy.clear()

        for aclient in async_clients:
            close_fn = getattr(aclient, "close", None)
            if callable(close_fn):
                try:
                    res = close_fn()
                    if inspect.isawaitable(res):
                        await res
                except Exception:
                    pass

        for sclient in sync_clients:
            close_fn = getattr(sclient, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass


def _is_retryable_error(exc: Exception) -> bool:
    """Определяет, является ли ошибка временной (timeout, 429, 5xx, network)."""
    status_code = getattr(exc, "status_code", None)
    if status_code is not None:
        if status_code in (400, 401, 402, 403, 404):
            return False
        if status_code == 429 or status_code >= 500:
            return True

    text = str(exc).lower()
    for fatal in (
        "400", "401", "402", "403", "404",
        "unauthorized", "invalid_api_key", "invalid api key", "authentication",
        "insufficient", "payment required", "unknown model", "invalid_request_error",
    ):
        if fatal in text:
            return False

    retryable_patterns = (
        "timeout", "timed out", "429", "rate limit", "rate_limit",
        "500", "502", "503", "504", "server error", "internal error",
        "connection", "network", "pool", "econnreset", "socket", "closed", "proxy",
        "пустой ответ", "empty response",
    )
    return any(p in text for p in retryable_patterns) or isinstance(
        exc, (httpx.TimeoutException, httpx.NetworkError, httpx.HTTPStatusError)
    )


def _is_schema_unsupported_error(exc: Exception) -> bool:
    text = str(exc).lower()
    return any(
        marker in text
        for marker in ("response_format", "json_schema", "structured", "require_parameters")
    )


def _is_proxy_or_network_error(exc: Exception) -> bool:
    """Определяет, связан ли сбой с сетевым транспортом или прокси."""
    if isinstance(exc, (httpx.ProxyError, httpx.ConnectError, httpx.ConnectTimeout, httpx.NetworkError)):
        return True
    text = str(exc).lower()
    patterns = ("proxy", "connect", "connection", "socket", "econnreset", "timed out", "timeout", "refused")
    return any(p in text for p in patterns)


def create_providers() -> list[LlmProvider]:
    """Создаёт основной OpenRouter и необязательный резервный провайдер."""
    if not settings.OPENROUTER_API_KEY:
        raise SystemExit("settings.toml: [ai.openrouter].api_key не указан")
    if not settings.OPENROUTER_MODEL:
        raise SystemExit("settings.toml: [ai.openrouter].model не указана")
    if settings.FALLBACK_AI_ENABLED and not settings.FALLBACK_AI_API_KEY:
        raise SystemExit("settings.toml: [ai.fallback].api_key не указан")
    if settings.FALLBACK_AI_ENABLED and not settings.FALLBACK_AI_MODEL:
        raise SystemExit("settings.toml: [ai.fallback].model не указана")
    if settings.FALLBACK_AI_ENABLED and not settings.FALLBACK_AI_API_URL:
        raise SystemExit("settings.toml: [ai.fallback].api_url не указан")

    provider_count = 2 if settings.FALLBACK_AI_ENABLED else 1
    timeout_seconds = settings.AI_REQUEST_TIMEOUT_SECONDS / provider_count

    headers = {}
    if settings.OPENROUTER_SITE_URL:
        headers["HTTP-Referer"] = settings.OPENROUTER_SITE_URL
    if settings.OPENROUTER_APP_NAME:
        headers["X-Title"] = settings.OPENROUTER_APP_NAME

    openrouter_use_proxy = bool(settings.USE_PROXY and getattr(settings, "OPENROUTER_USE_PROXY", True))
    openrouter_proxy = proxy.proxy_pool.get_next_proxy() if openrouter_use_proxy else None
    providers = [
        LlmProvider(
            name="openrouter",
            client=_create_openai_client(
                settings.OPENROUTER_API_KEY,
                settings.OPENROUTER_API_URL,
                headers,
                openrouter_use_proxy,
                timeout_seconds,
                proxy_url=openrouter_proxy,
            ),
            model_registry=models,
            api_key=settings.OPENROUTER_API_KEY,
            api_url=settings.OPENROUTER_API_URL,
            headers=headers,
            use_proxy=openrouter_use_proxy,
            timeout_seconds=timeout_seconds,
            current_proxy=openrouter_proxy,
        )
    ]
    logger.info(
        "AI провайдер: OpenRouter | модель=%s | прокси=%s",
        settings.OPENROUTER_MODEL,
        "включён" if openrouter_use_proxy else "выключен",
    )
    if openrouter_use_proxy:
        logger.info("OpenRouter прокси пул: %s", proxy.proxy_pool.get_status())

    if settings.FALLBACK_AI_ENABLED:
        fallback_use_proxy = bool(settings.USE_PROXY and getattr(settings, "FALLBACK_AI_USE_PROXY", False))
        fallback_proxy = proxy.proxy_pool.get_next_proxy() if fallback_use_proxy else None
        providers.append(
            LlmProvider(
                name="fallback",
                client=_create_openai_client(
                    settings.FALLBACK_AI_API_KEY,
                    settings.FALLBACK_AI_API_URL,
                    {},
                    fallback_use_proxy,
                    timeout_seconds,
                    proxy_url=fallback_proxy,
                ),
                model_registry=fallback_models,
                api_key=settings.FALLBACK_AI_API_KEY,
                api_url=settings.FALLBACK_AI_API_URL,
                headers={},
                use_proxy=fallback_use_proxy,
                timeout_seconds=timeout_seconds,
                current_proxy=fallback_proxy,
            )
        )
        logger.info(
            "AI резервный провайдер | модель=%s | прокси=%s",
            settings.FALLBACK_AI_MODEL,
            "включён" if fallback_use_proxy else "выключен",
        )
        if fallback_use_proxy:
            logger.info("Резервный AI-провайдер прокси пул: %s", proxy.proxy_pool.get_status())

    return providers


def create_client():
    """Совместимость для внешнего кода, которому нужен только основной клиент."""
    return create_providers()[0].client


def _encode_image_part(raw_bytes: bytes, content_type: str, detail: str, url_label: str) -> dict | None:
    raw_cap = max(settings.IMAGE_MAX_BYTES, _MAX_RAW_DOWNLOAD_BYTES)
    if len(raw_bytes) > raw_cap:
        logger.warning(
            "Скриншот пропущен: исходный размер %s байт больше верхнего порога %s | url=%s",
            len(raw_bytes),
            raw_cap,
            url_label[:120],
        )
        return None

    optimized = optimize_image_bytes(
        raw_bytes,
        content_type=content_type,
        max_bytes_limit=settings.IMAGE_MAX_BYTES,
    )
    if optimized is None:
        logger.warning("Скриншот пропущен после проверки/сжатия | url=%s", url_label[:120])
        return None

    final_bytes, final_mime = optimized
    encoded = base64.b64encode(final_bytes).decode()
    return {
        "type": "image_url",
        "image_url": {
            "url": f"data:{final_mime};base64,{encoded}",
            "detail": detail,
        },
    }


def fetch_images_as_base64(image_urls: list[str]) -> list[dict]:
    """Синхронно скачивает и сжимает картинки (для совместимости с sync-вызовами)."""
    content_parts: list[dict] = []
    max_images = max(int(getattr(settings, "IMAGE_MAX_PER_REQUEST", 2) or 2), 1)
    detail = str(getattr(settings, "IMAGE_DETAIL", "auto") or "auto").strip().lower()
    if detail not in ("low", "auto", "high"):
        detail = "auto"

    for url in image_urls[:max_images]:
        use_proxy = bool(settings.USE_PROXY and getattr(settings, "DISCORD_USE_PROXY", False))
        max_attempts = 2 if use_proxy and not proxy.proxy_pool.is_empty else 1

        for attempt in range(max_attempts):
            proxy_url = proxy.proxy_pool.get_next_proxy() if use_proxy else None
            try:
                with httpx.Client(
                    timeout=settings.IMAGE_DOWNLOAD_TIMEOUT_SECONDS,
                    follow_redirects=True,
                    **_proxy_options(proxy_url, asynchronous=False),
                ) as client:
                    with client.stream("GET", url) as response:
                        response.raise_for_status()
                        data = bytearray()
                        limit = max(settings.IMAGE_MAX_BYTES, _MAX_RAW_DOWNLOAD_BYTES)
                        for chunk in response.iter_bytes(65536):
                            if len(data) + len(chunk) > limit:
                                break
                            data.extend(chunk)
                        else:
                            mime = response.headers.get("content-type", "image/png")
                            part = _encode_image_part(bytes(data), mime, detail, url)
                            if part is not None:
                                content_parts.append(part)

                if proxy_url:
                    proxy.proxy_pool.report_success(proxy_url)

                break
            except Exception as exc:
                if proxy_url:
                    proxy.proxy_pool.report_failure(proxy_url, exc)
                if attempt == max_attempts - 1:
                    log_exception("Не удалось скачать изображение", exc, url=url[:200])

    return content_parts


async def fetch_images_as_base64_async(image_urls: list[str]) -> list[dict]:
    """Асинхронно скачивает картинки через httpx.AsyncClient(proxy=...) и сжимает их в to_thread."""
    content_parts: list[dict] = []
    max_images = max(int(getattr(settings, "IMAGE_MAX_PER_REQUEST", 2) or 2), 1)
    detail = str(getattr(settings, "IMAGE_DETAIL", "auto") or "auto").strip().lower()
    if detail not in ("low", "auto", "high"):
        detail = "auto"

    for url in image_urls[:max_images]:
        use_proxy = bool(settings.USE_PROXY and getattr(settings, "DISCORD_USE_PROXY", False))
        max_attempts = 2 if use_proxy and not proxy.proxy_pool.is_empty else 1

        for attempt in range(max_attempts):
            proxy_url = proxy.proxy_pool.get_next_proxy() if use_proxy else None
            try:
                async with httpx.AsyncClient(
                    timeout=settings.IMAGE_DOWNLOAD_TIMEOUT_SECONDS,
                    follow_redirects=True,
                    **_proxy_options(proxy_url, asynchronous=True),
                ) as client:
                    async with client.stream("GET", url) as response:
                        response.raise_for_status()
                        data = bytearray()
                        limit = max(settings.IMAGE_MAX_BYTES, _MAX_RAW_DOWNLOAD_BYTES)
                        async for chunk in response.aiter_bytes(65536):
                            if len(data) + len(chunk) > limit:
                                break
                            data.extend(chunk)
                        else:
                            mime = response.headers.get("content-type", "image/png")
                            part = await asyncio.to_thread(_encode_image_part, bytes(data), mime, detail, url)
                            if part is not None:
                                content_parts.append(part)

                if proxy_url:
                    proxy.proxy_pool.report_success(proxy_url)

                break
            except Exception as exc:
                if proxy_url:
                    proxy.proxy_pool.report_failure(proxy_url, exc)
                if attempt == max_attempts - 1:
                    log_exception("Не удалось скачать изображение", exc, url=url[:200])

    return content_parts


def _classify_error(exc: Exception) -> str:
    text = str(exc).lower()
    if "429" in text or "rate_limit" in text or "rate limit" in text or "circuit breaker" in text:
        return ERROR_RATE_LIMIT
    if "timeout" in text:
        return ERROR_TIMEOUT
    if "connect" in text or "network" in text:
        return ERROR_CONNECTION
    return ERROR_GENERIC


class SupportAgent:
    """Генерация ответов игроку и сводок для администраторов (async + sync фасад)."""

    def __init__(self, client_or_providers, index: KnowledgeIndex) -> None:
        if isinstance(client_or_providers, (list, tuple)):
            self._providers = list(client_or_providers)
        elif isinstance(client_or_providers, LlmProvider):
            self._providers = [client_or_providers]
        else:
            self._providers = [LlmProvider("openrouter", client_or_providers, models)]
        if not self._providers:
            raise ValueError("Не настроен ни один AI-провайдер")
        self._client = self._providers[0].client
        self._index = index

    async def aclose(self) -> None:
        for provider in self._providers:
            await provider.aclose()

    def _build_create_kwargs(
        self,
        provider: LlmProvider,
        model: str,
        messages: list[dict],
        temperature: float,
        max_tokens: int,
        response_format: dict | None = None,
    ) -> dict:
        create_kwargs: dict = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        extra_body: dict = {}
        reasoning_effort = str(
            getattr(settings, "OPENROUTER_REASONING_EFFORT", "") or ""
        ).strip().lower()
        if provider.name == "openrouter" and reasoning_effort in (
            "none", "minimal", "low", "medium", "high"
        ):
            extra_body["reasoning"] = {"effort": reasoning_effort}

        if response_format is not None:
            create_kwargs["response_format"] = response_format
            if provider.name == "openrouter":
                extra_body["provider"] = {"require_parameters": True}

        if extra_body:
            create_kwargs["extra_body"] = extra_body
        return create_kwargs

    @staticmethod
    def _record_provider_success(provider: LlmProvider, model: str, task: str, response) -> None:
        if getattr(provider, "current_proxy", None):
            proxy.proxy_pool.report_success(provider.current_proxy)

        usage = getattr(response, "usage", None)
        p_tok = getattr(usage, "prompt_tokens", 0) if usage else 0
        c_tok = getattr(usage, "completion_tokens", 0) if usage else 0
        t_tok = getattr(usage, "total_tokens", 0) if usage else 0
        if p_tok or c_tok or t_tok:
            metrics.record_usage(provider.name, model, task, p_tok, c_tok, t_tok)

        provider.failure_count = 0
        provider.circuit_open_until = 0.0

    def _complete(
        self,
        messages: list[dict],
        temperature: float,
        max_tokens: int,
        task: str = "general",
        response_format: dict | None = None,
    ):
        """Синхронный запрос провайдеров (OpenRouter -> Fallback) с retry, backoff и Circuit Breaker."""
        last_error: Exception | None = None
        now = time.time()

        for position, provider in enumerate(self._providers):
            if provider.circuit_open_until > now:
                logger.warning(
                    "Провайдер %s временно отключен Circuit Breaker до %s, пропуск",
                    provider.name,
                    provider.circuit_open_until,
                )
                continue

            model = provider.model_registry.get()
            max_attempts = 2
            base_backoff = 0.5
            client = provider.get_client() if hasattr(provider, "get_client") else provider.client
            is_retryable = False

            for attempt in range(1, max_attempts + 1):
                try:
                    create_kwargs = self._build_create_kwargs(
                        provider, model, messages, temperature, max_tokens, response_format
                    )
                    response = client.chat.completions.create(**create_kwargs)
                    answer = response.choices[0].message.content or ""
                    if not answer.strip():
                        raise ValueError("Провайдер вернул пустой ответ")

                    self._record_provider_success(provider, model, task, response)
                    return response, provider
                except Exception as exc:
                    last_error = exc
                    if _is_proxy_or_network_error(exc) and getattr(provider, "current_proxy", None):
                        proxy.proxy_pool.report_failure(provider.current_proxy, exc)
                        if hasattr(provider, "get_client"):
                            client = provider.get_client(force_refresh_proxy=True)

                    if response_format is not None and _is_schema_unsupported_error(exc):
                        # Отказ провайдера по параметру json_schema — не авария ключа/баланса,
                        # не отключаем провайдер через Circuit Breaker, чтобы повторить без схемы.
                        raise exc

                    is_retryable = _is_retryable_error(exc)
                    if not is_retryable:
                        logger.warning(
                            "Неповторяемая ошибка AI-провайдера | provider=%s | model=%s | error=%s",
                            provider.name,
                            model,
                            exc,
                        )
                        cooldown = getattr(settings, "CIRCUIT_BREAKER_COOLDOWN_SECONDS", 600)
                        provider.circuit_open_until = time.time() + cooldown
                        provider.failure_count = getattr(settings, "CIRCUIT_BREAKER_THRESHOLD", 3)
                        logger.error(
                            "Circuit Breaker мгновенно отключил %s на %sс из-за фатальной ошибки",
                            provider.name,
                            cooldown,
                        )
                        break

                    if attempt < max_attempts:
                        delay = (base_backoff * (2 ** (attempt - 1))) + random.uniform(0.1, 0.4)
                        logger.warning(
                            "Временный сбой AI (%s), повтор через %.2fс | provider=%s | model=%s | error=%s",
                            attempt,
                            delay,
                            provider.name,
                            model,
                            exc.__class__.__name__,
                        )
                        time.sleep(delay)

            if is_retryable:
                provider.failure_count += 1
                threshold = getattr(settings, "CIRCUIT_BREAKER_THRESHOLD", 3)
                cooldown = getattr(settings, "CIRCUIT_BREAKER_COOLDOWN_SECONDS", 600)
                if provider.failure_count >= threshold:
                    provider.circuit_open_until = time.time() + cooldown
                    logger.error(
                        "Circuit Breaker сработал для %s (%s сбоев подряд), отключен на %sс",
                        provider.name,
                        provider.failure_count,
                        cooldown,
                    )

            if position + 1 < len(self._providers):
                logger.warning(
                    "Сбой AI-провайдера, включён резерв | provider=%s | model=%s | error=%s",
                    provider.name,
                    model,
                    last_error.__class__.__name__ if last_error else "unknown",
                )

        if last_error is None:
            raise RuntimeError("Все AI-провайдеры временно недоступны (Circuit Breaker)")
        raise last_error

    async def _acomplete(
        self,
        messages: list[dict],
        temperature: float,
        max_tokens: int,
        task: str = "general",
        response_format: dict | None = None,
    ):
        """Нативный асинхронный запрос провайдеров (AsyncOpenAI + asyncio.sleep + Circuit Breaker)."""
        last_error: Exception | None = None
        now = time.time()

        for position, provider in enumerate(self._providers):
            if provider.circuit_open_until > now:
                logger.warning(
                    "Провайдер %s временно отключен Circuit Breaker до %s, пропуск",
                    provider.name,
                    provider.circuit_open_until,
                )
                continue

            model = provider.model_registry.get()
            max_attempts = 2
            base_backoff = 0.5
            client = provider.get_async_client() if hasattr(provider, "get_async_client") else provider.client
            is_retryable = False

            for attempt in range(1, max_attempts + 1):
                try:
                    create_kwargs = self._build_create_kwargs(
                        provider, model, messages, temperature, max_tokens, response_format
                    )
                    maybe_coro = client.chat.completions.create(**create_kwargs)
                    response = await maybe_coro if inspect.isawaitable(maybe_coro) else maybe_coro
                    answer = response.choices[0].message.content or ""
                    if not answer.strip():
                        raise ValueError("Провайдер вернул пустой ответ")

                    self._record_provider_success(provider, model, task, response)
                    return response, provider
                except Exception as exc:
                    last_error = exc
                    if _is_proxy_or_network_error(exc) and getattr(provider, "current_proxy", None):
                        proxy.proxy_pool.report_failure(provider.current_proxy, exc)
                        if hasattr(provider, "get_async_client"):
                            client = provider.get_async_client(force_refresh_proxy=True)

                    if response_format is not None and _is_schema_unsupported_error(exc):
                        # Отказ провайдера по параметру json_schema — не авария ключа/баланса,
                        # не отключаем провайдер через Circuit Breaker, чтобы повторить без схемы.
                        raise exc

                    is_retryable = _is_retryable_error(exc)
                    if not is_retryable:
                        logger.warning(
                            "Неповторяемая ошибка AI-провайдера | provider=%s | model=%s | error=%s",
                            provider.name,
                            model,
                            exc,
                        )
                        cooldown = getattr(settings, "CIRCUIT_BREAKER_COOLDOWN_SECONDS", 600)
                        provider.circuit_open_until = time.time() + cooldown
                        provider.failure_count = getattr(settings, "CIRCUIT_BREAKER_THRESHOLD", 3)
                        logger.error(
                            "Circuit Breaker мгновенно отключил %s на %sс из-за фатальной ошибки",
                            provider.name,
                            cooldown,
                        )
                        break

                    if attempt < max_attempts:
                        delay = (base_backoff * (2 ** (attempt - 1))) + random.uniform(0.1, 0.4)
                        logger.warning(
                            "Временный сбой AI (%s), повтор через %.2fс | provider=%s | model=%s | error=%s",
                            attempt,
                            delay,
                            provider.name,
                            model,
                            exc.__class__.__name__,
                        )
                        await asyncio.sleep(delay)

            if is_retryable:
                provider.failure_count += 1
                threshold = getattr(settings, "CIRCUIT_BREAKER_THRESHOLD", 3)
                cooldown = getattr(settings, "CIRCUIT_BREAKER_COOLDOWN_SECONDS", 600)
                if provider.failure_count >= threshold:
                    provider.circuit_open_until = time.time() + cooldown
                    logger.error(
                        "Circuit Breaker сработал для %s (%s сбоев подряд), отключен на %sс",
                        provider.name,
                        provider.failure_count,
                        cooldown,
                    )

            if position + 1 < len(self._providers):
                logger.warning(
                    "Сбой AI-провайдера, включён резерв | provider=%s | model=%s | error=%s",
                    provider.name,
                    model,
                    last_error.__class__.__name__ if last_error else "unknown",
                )

        if last_error is None:
            raise RuntimeError("Все AI-провайдеры временно недоступны (Circuit Breaker)")
        raise last_error

    def _build_context(
        self,
        user_input: str,
        conversation_history: list[dict] | None = None,
        channel_name: str = "",
    ) -> tuple[str, list[dict]]:
        """Возвращает `(context_text, matched_metadata_list)` по текущему вопросу и контексту тикета."""
        parsed = parse_ticket_message(user_input, channel_name=channel_name)
        query = parsed.clean_question or extract_ticket_problem_text(user_input)
        query = re.sub(r"([a-zA-Zа-яА-ЯёЁ])\1{2,}", r"\1", query)
        if needs_history_context(query):
            prev_user = ""
            prev_assistant = ""
            for entry in reversed(conversation_history or []):
                if not isinstance(entry, dict):
                    continue
                role = entry.get("role")
                raw_content = str(entry.get("content") or "").strip()
                if not raw_content:
                    continue
                if role == "assistant" and not prev_assistant:
                    prev_assistant = " ".join(raw_content.split())[:160]
                elif role == "user" and not prev_user:
                    raw_prev = raw_content.replace("[Пользователь]", "").replace("[Система]", "").strip()
                    cleaned_prev = parse_ticket_message(raw_prev, channel_name=channel_name).clean_question
                    if cleaned_prev and not is_short_clarification(cleaned_prev):
                        prev_user = cleaned_prev
                if prev_user and prev_assistant:
                    break
            if not prev_user and not prev_assistant and is_short_clarification(query):
                return "", []
            context_parts = [part for part in (prev_user, prev_assistant, query) if part]
            if context_parts:
                query = " ".join(context_parts).strip()

        try:
            search_with_meta = getattr(self._index, "search_with_metadata", None)
            if callable(search_with_meta):
                return search_with_meta(query, channel_name=channel_name)
            return self._index.search(query), []
        except Exception as exc:
            log_exception("Поиск в базе знаний не выполнен", exc, query_preview=query[:200])
            return "", []

    @staticmethod
    def _assemble_messages(
        user_input: str,
        context: str,
        conversation_history: list[dict] | None,
        image_blocks: list[dict],
        extra_system_instruction: str = "",
    ) -> list[dict]:
        if context:
            context_block = f"КОНТЕКСТ ИЗ БАЗЫ ЗНАНИЙ:\n{context}"
        else:
            context_block = (
                "КОНТЕКСТ ИЗ БАЗЫ ЗНАНИЙ:\n"
                "(Информация не найдена — задай один самый важный уточняющий вопрос)"
            )

        messages: list[dict] = [{"role": "system", "content": prompts.system}]

        incidents_block = incidents.prompt_block()
        if incidents_block:
            messages.append({"role": "system", "content": incidents_block})

        if extra_system_instruction:
            messages.append({"role": "system", "content": extra_system_instruction})

        for entry in conversation_history or []:
            if not isinstance(entry, dict):
                continue
            role = entry.get("role")
            content = entry.get("content")
            if role in ("user", "assistant") and content:
                messages.append({"role": role, "content": content})

        text_content = f"{context_block}\n\nТЕКУЩИЙ ВОПРОС ИГРОКА:\n{user_input}"
        if image_blocks:
            messages.append({
                "role": "user",
                "content": [{"type": "text", "text": text_content}] + image_blocks,
            })
        else:
            messages.append({"role": "user", "content": text_content})
        return messages

    def generate_answer(
        self,
        user_input: str,
        conversation_history: list[dict] | None = None,
        image_urls: list[str] | None = None,
    ) -> str:
        """Синхронный ответ игроку (обратная совместимость)."""
        context, _ = self._build_context(user_input, conversation_history)
        image_blocks = fetch_images_as_base64(image_urls) if image_urls else []
        only_image = user_input == IMAGE_ONLY_PLACEHOLDER
        if image_urls and not image_blocks and only_image:
            return IMAGE_LOAD_FAILED

        messages = self._assemble_messages(user_input, context, conversation_history, image_blocks)
        logger.info(
            "Запрос к AI | primary_model=%s | messages=%s | has_context=%s | инцидентов=%s | images=%s | preview=%s",
            self._providers[0].model_registry.get(),
            len(messages),
            bool(context),
            len(incidents.active()),
            len(image_blocks),
            user_input[:200].replace("\n", " "),
        )

        try:
            response, provider = self._complete(
                messages, settings.AI_TEMPERATURE, settings.AI_MAX_TOKENS, task="reply"
            )
            answer = response.choices[0].message.content or ""
            finish_reason = response.choices[0].finish_reason
            if finish_reason == "length":
                logger.warning(
                    "Ответ AI обрезан (finish_reason=length) | model=%s | max_tokens=%s | preview=%s",
                    provider.model_registry.get(),
                    settings.AI_MAX_TOKENS,
                    answer[:200].replace("\n", " "),
                )
            return answer or ERROR_GENERIC
        except Exception as exc:
            log_exception(
                "Ошибка генерации ответа AI",
                exc,
                model=self._providers[0].model_registry.get(),
                user_input_preview=user_input[:200],
            )
            return _classify_error(exc)

    async def agenerate_answer(
        self,
        user_input: str,
        conversation_history: list[dict] | None = None,
        image_urls: list[str] | None = None,
        channel_name: str = "",
        extra_system_instruction: str = "",
        response_format: dict | None = None,
        known_facts: dict[str, str] | None = None,
        collect_step_count: int = 0,
    ) -> tuple[str, list[dict]]:
        """Нативный асинхронный ответ игроку. Возвращает `(raw_answer, matched_metadatas)`."""
        from bot import policy

        context, matched_metas = await asyncio.to_thread(
            self._build_context, user_input, conversation_history, channel_name
        )
        image_blocks = await fetch_images_as_base64_async(image_urls) if image_urls else []
        only_image = user_input == IMAGE_ONLY_PLACEHOLDER
        if image_urls and not image_blocks and only_image:
            return IMAGE_LOAD_FAILED, matched_metas

        clean_q = parse_ticket_message(
            user_input, channel_name=channel_name, has_images=bool(image_blocks)
        ).clean_question or user_input
        policy_hint = policy.build_policy_instruction(
            matched_metas=matched_metas,
            known_facts=known_facts or {},
            clean_question=clean_q,
            collect_step_count=collect_step_count,
        )
        combined_extra = "\n\n".join(p for p in (policy_hint, extra_system_instruction) if p)

        messages = self._assemble_messages(
            user_input,
            context,
            conversation_history,
            image_blocks,
            extra_system_instruction=combined_extra,
        )
        logger.info(
            "Async запрос к AI | primary_model=%s | messages=%s | has_context=%s | инцидентов=%s | images=%s | preview=%s",
            self._providers[0].model_registry.get(),
            len(messages),
            bool(context),
            len(incidents.active()),
            len(image_blocks),
            user_input[:200].replace("\n", " "),
        )

        try:
            if response_format is not None:
                try:
                    response, provider = await self._acomplete(
                        messages,
                        settings.AI_TEMPERATURE,
                        settings.AI_MAX_TOKENS,
                        task="reply",
                        response_format=response_format,
                    )
                except Exception as schema_exc:
                    # Fallback на текстовый ответ, если конкретная модель не поддерживает json_schema
                    logger.warning(
                        "Structured JSON не поддержан провайдером (%s), повтор в обычном режиме",
                        schema_exc,
                    )
                    response, provider = await self._acomplete(
                        messages,
                        settings.AI_TEMPERATURE,
                        settings.AI_MAX_TOKENS,
                        task="reply",
                        response_format=None,
                    )
            else:
                response, provider = await self._acomplete(
                    messages, settings.AI_TEMPERATURE, settings.AI_MAX_TOKENS, task="reply"
                )

            answer = response.choices[0].message.content or ""
            finish_reason = response.choices[0].finish_reason
            if finish_reason == "length":
                logger.warning(
                    "Ответ AI обрезан (finish_reason=length) | model=%s | max_tokens=%s | preview=%s",
                    provider.model_registry.get(),
                    settings.AI_MAX_TOKENS,
                    answer[:200].replace("\n", " "),
                )
            return (answer or ERROR_GENERIC), matched_metas
        except Exception as exc:
            log_exception(
                "Ошибка async-генерации ответа AI",
                exc,
                model=self._providers[0].model_registry.get(),
                user_input_preview=user_input[:200],
            )
            return _classify_error(exc), matched_metas

    def compose_reminder(self, transcript: str) -> str:
        """Текст напоминания игроку (sync)."""
        prompt = prompts.reminder.replace("{TRANSCRIPT}", transcript)
        response, provider = self._complete(
            [
                {
                    "role": "system",
                    "content": (
                        "Ты пишешь короткие вежливые напоминания игрокам поддержки. "
                        "Никогда не называешь сроки и не выдумываешь факты."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            0.5,
            512,
            task="reminder",
        )
        answer = response.choices[0].message.content or ""
        if response.choices[0].finish_reason == "length":
            logger.warning(
                "Ответ напоминания обрезан (finish_reason=length), используем статичную фразу | model=%s",
                provider.model_registry.get(),
            )
            return ""
        return answer

    async def acompose_reminder(self, transcript: str) -> str:
        """Текст напоминания игроку (native async)."""
        prompt = prompts.reminder.replace("{TRANSCRIPT}", transcript)
        response, provider = await self._acomplete(
            [
                {
                    "role": "system",
                    "content": (
                        "Ты пишешь короткие вежливые напоминания игрокам поддержки. "
                        "Никогда не называешь сроки и не выдумываешь факты."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            0.5,
            512,
            task="reminder",
        )
        answer = response.choices[0].message.content or ""
        if response.choices[0].finish_reason == "length":
            logger.warning(
                "Ответ напоминания обрезан (finish_reason=length), используем статичную фразу | model=%s",
                provider.model_registry.get(),
            )
            return ""
        return answer

    def summarize_ticket(self, transcript: str) -> str:
        """Сводка тикета для администратора (sync)."""
        prompt = prompts.summary.replace("{TRANSCRIPT}", transcript)
        response, provider = self._complete(
            [
                {
                    "role": "system",
                    "content": (
                        "Ты помогаешь администраторам быстро понять суть тикета. "
                        "Не выдумывай факты."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            0.1,
            1024,
            task="summary",
        )
        answer = response.choices[0].message.content or ""
        if response.choices[0].finish_reason == "length":
            logger.warning(
                "Сводка тикета обрезана (finish_reason=length) | model=%s",
                provider.model_registry.get(),
            )
        return answer or "Не удалось получить сводку."

    async def asummarize_ticket(self, transcript: str) -> str:
        """Сводка тикета для администратора (native async)."""
        prompt = prompts.summary.replace("{TRANSCRIPT}", transcript)
        response, provider = await self._acomplete(
            [
                {
                    "role": "system",
                    "content": (
                        "Ты помогаешь администраторам быстро понять суть тикета. "
                        "Не выдумывай факты."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            0.1,
            1024,
            task="summary",
        )
        answer = response.choices[0].message.content or ""
        if response.choices[0].finish_reason == "length":
            logger.warning(
                "Сводка тикета обрезана (finish_reason=length) | model=%s",
                provider.model_registry.get(),
            )
        return answer or "Не удалось получить сводку."


__all__ = [
    "ERROR_PREFIX",
    "ERROR_TIMEOUT",
    "LlmProvider",
    "ModelRegistry",
    "SupportAgent",
    "TRANSFER_ANSWER",
    "build_proxy_url",
    "create_client",
    "create_providers",
    "fallback_models",
    "fetch_images_as_base64",
    "fetch_images_as_base64_async",
    "models",
]
