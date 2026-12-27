"""Сборка и запуск бота: клиент Discord, события, фоновые задачи."""

import asyncio
import signal
from pathlib import Path

import discord
from discord.ext import commands, tasks

from bot import incidents, settings, ticket_logs
from bot.commands import register_commands
from bot.handlers import MessageRouter
from bot.llm import SupportAgent, create_providers
from bot.logging_setup import log_exception, logger
from bot.prompt import prompts
from bot.proxy import build_proxy_url, get_active_proxy
from bot.rag import KnowledgeIndexError, open_knowledge_index
from bot.state import store


def _create_bot() -> commands.Bot:
    intents = discord.Intents.default()
    intents.message_content = True
    intents.messages = True

    kwargs = {
        "command_prefix": settings.COMMAND_PREFIX,
        "intents": intents,
        "help_command": None,
    }

    if not getattr(settings, "USE_PROXY", False) or not getattr(settings, "DISCORD_USE_PROXY", False):
        logger.info("Discord подключение напрямую (без прокси)")
        return commands.Bot(**kwargs)

    active_proxy = get_active_proxy() or build_proxy_url()
    if not active_proxy:
        logger.warning("Проксирование Discord включено, но прокси не настроен. Подключение напрямую.")
        return commands.Bot(**kwargs)

    safe_proxy = active_proxy.split("@")[-1] if "@" in active_proxy else active_proxy
    if active_proxy.lower().startswith(("http://", "https://")):
        # discord.py forwards this to aiohttp for both REST and WebSocket requests.
        kwargs["proxy"] = active_proxy
        logger.info("Discord подключение через HTTP-прокси: %s", safe_proxy)
        return commands.Bot(**kwargs)

    connector_url = active_proxy
    if active_proxy.lower().startswith("socks5h://"):
        connector_url = "socks5://" + active_proxy.split("://", 1)[1]
    from aiohttp_socks import ProxyConnector

    try:
        kwargs["connector"] = ProxyConnector.from_url(connector_url, rdns=True)
    except RuntimeError:
        try:
            loop = asyncio.get_event_loop()
        except RuntimeError:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
        kwargs["connector"] = ProxyConnector.from_url(connector_url, rdns=True)

    logger.info("Discord подключение через SOCKS-прокси: %s", safe_proxy)
    return commands.Bot(**kwargs)


def build_application() -> commands.Bot:
    """Инициализирует всё, что нужно боту, и регистрирует обработчики."""
    settings.validate_runtime_settings()
    ticket_logs.ensure_directories()

    # Каталог для инцидентов: команда /incident add не должна падать из-за
    # отсутствия data/ при локальном запуске без start.sh.
    try:
        Path(settings.DATA_DIR).mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        log_exception("Не удалось создать каталог данных", exc, path=settings.DATA_DIR)

    active_incidents = incidents.active()
    if active_incidents:
        logger.info(
            "Активные инциденты: %s",
            ", ".join(item.id for item in active_incidents),
        )

    # Промпты читаем сразу: ошибка в файле должна остановить запуск, а не
    # всплыть на первом же вопросе игрока.
    prompts.system
    prompts.summary
    logger.info("Промпты загружены из %s", settings.PROMPTS_DIR)

    try:
        index = open_knowledge_index()
    except KnowledgeIndexError as exc:
        raise SystemExit(f"База знаний недоступна: {exc}") from exc

    agent = SupportAgent(create_providers(), index)
    bot = _create_bot()
    bot._support_agent = agent
    router = MessageRouter(bot, agent)

    _register_events(bot, router)
    register_commands(bot, agent, router)
    return bot


async def _sync_command_tree(bot: commands.Bot) -> None:
    """Публикует slash-команды на всех серверах бота.

    Синхронизируем per-guild, а не глобально: глобальные команды Discord
    раскатывает до часа, гильдейные появляются сразу. Ошибка синхронизации
    не должна валить бота — префиксные команды остаются рабочими.
    """
    total = 0
    for guild in bot.guilds:
        try:
            bot.tree.copy_global_to(guild=guild)
            synced = await bot.tree.sync(guild=guild)
            total += len(synced)
            logger.info(
                "Slash-команды синхронизированы | guild=%s | команд=%s",
                guild.id,
                len(synced),
            )
        except discord.Forbidden as exc:
            logger.warning(
                "Нет прав на регистрацию slash-команд | guild=%s | error=%s\n"
                "   Боту не выдан scope applications.commands — переприглашите его "
                "по ссылке с этим scope. Префиксные команды продолжают работать.",
                guild.id,
                exc,
            )
        except Exception as exc:
            log_exception("Не удалось синхронизировать slash-команды", exc, guild_id=guild.id)

    if not bot.guilds:
        logger.warning("Бот не состоит ни в одной гильдии, slash-команды не зарегистрированы")
    else:
        logger.info("Всего slash-команд зарегистрировано: %s", total)


def _collect_live_channel_ids(bot: commands.Bot) -> set[int] | None:
    """Возвращает множество всех открытых каналов на серверах бота.

    Пока канал физически существует в Discord, его состояние и human_mode
    не должны удаляться по 7-дневному STATE_TTL_SECONDS.
    """
    guilds = getattr(bot, "guilds", None) or []
    if not guilds:
        return None
    ids: set[int] = set()
    for guild in guilds:
        for ch in getattr(guild, "channels", None) or []:
            cid = getattr(ch, "id", None)
            if isinstance(cid, int):
                ids.add(cid)
    return ids or None


def _register_events(bot: commands.Bot, router: MessageRouter) -> None:
    initialized = False

    @tasks.loop(seconds=max(settings.STATE_SAVE_INTERVAL_SECONDS, 5))
    async def persist_state_loop():
        await asyncio.to_thread(store.save)

    @tasks.loop(hours=1)
    async def cleanup_state_loop():
        store.cleanup_expired(active_channel_ids=_collect_live_channel_ids(bot))
        await asyncio.to_thread(store.save)

    @tasks.loop(hours=max(settings.LOG_ARCHIVE_INTERVAL_HOURS, 1))
    async def archive_logs_loop():
        archive = ticket_logs.archive_orphaned_logs
        await asyncio.to_thread(archive)

    @tasks.loop(minutes=max(settings.REMINDER_CHECK_INTERVAL_MINUTES, 1))
    async def reminders_loop():
        try:
            await router.reminder_service.run_once()
        except Exception as exc:
            # Падение цикла tasks.loop останавливает его навсегда.
            log_exception("Ошибка прохода напоминаний", exc)

    @bot.event
    async def on_ready():
        nonlocal initialized
        if initialized:
            logger.info("Переподключение к Discord выполнено: %s (состояние сохранено в памяти)", bot.user)
            return
        initialized = True

        logger.info("Бот запущен: %s", bot.user)
        await asyncio.to_thread(store.load, _collect_live_channel_ids(bot))

        from bot.commands import set_translator
        await set_translator(bot)
        await _sync_command_tree(bot)

        for loop in (persist_state_loop, cleanup_state_loop):
            if not loop.is_running():
                loop.start()
        if settings.LOG_ARCHIVE_ENABLED and not archive_logs_loop.is_running():
            archive_logs_loop.start()

        if settings.REMINDERS_ENABLED and not reminders_loop.is_running():
            if settings.REMINDER_PING_ROLE_IDS or settings.REMINDER_CATEGORY_OVERRIDES:
                from bot.reminders import format_schedule

                reminders_loop.start()
                logger.info(
                    "Напоминания включены | проверка каждые %sмин | расписание %s | "
                    "подряд до AFK=%s | режим=%s | роли для пинга=%s",
                    settings.REMINDER_CHECK_INTERVAL_MINUTES,
                    format_schedule(settings.REMINDER_SCHEDULE),
                    settings.REMINDER_MAX_CONSECUTIVE,
                    settings.REMINDER_MESSAGE_MODE,
                    settings.REMINDER_PING_ROLE_IDS or "заданы по категориям",
                )
            else:
                logger.warning(
                    "Напоминания включены, но [reminders].ping_role_ids пуст — "
                    "пинговать некого, цикл не запущен"
                )

        if settings.TICKET_CATEGORY_IDS:
            logger.info("Категории тикетов: %s", sorted(settings.TICKET_CATEGORY_IDS))
        else:
            logger.info("Категории тикетов: все каналы")
        if settings.BOT_ROLE_IDS:
            logger.info("Требуемые роли бота: %s", sorted(settings.BOT_ROLE_IDS))
        if settings.IGNORED_ROLE_IDS:
            logger.info("Игнорируемые роли: %s", sorted(settings.IGNORED_ROLE_IDS))

        from bot.server_api import server_api

        if server_api.is_enabled:
            who = await server_api.whoami()
            if who and who.get("name"):
                logger.info("SinusSMP Integration API подключён | ключ=%s", who["name"])
            else:
                logger.warning(
                    "SinusSMP Integration API включён, но /whoami не ответил 200 — "
                    "проверьте SERVER_API_URL и SERVER_API_KEY"
                )
        logger.info("─────────────────────────")

    @bot.event
    async def on_message(message):
        await router.handle_message(message)

    @bot.event
    async def on_error(event_method, *args, **kwargs):
        logger.exception("Необработанная ошибка в событии Discord: %s", event_method)

    @bot.event
    async def on_command_error(ctx, error):
        if isinstance(error, commands.MissingPermissions):
            return
        # Обычный текст, начинающийся с префикса, не должен спамить в логи.
        if isinstance(error, commands.CommandNotFound):
            return
        if isinstance(error, commands.MissingRequiredArgument):
            from bot.discord_client import safe_send

            await safe_send(ctx.channel, f"Не хватает аргумента: {error.param.name}")
            return
        log_exception(
            "Ошибка выполнения команды",
            error,
            command=getattr(ctx.command, "qualified_name", "unknown"),
            channel_id=getattr(ctx.channel, "id", "unknown"),
            author=str(getattr(ctx, "author", "unknown")),
        )

    @bot.tree.error
    async def on_app_command_error(interaction: discord.Interaction, error):
        """Ошибки slash-команд.

        Отвечаем эфемерно: сообщение об ошибке — тоже служебное, игрокам
        в канале его видеть не нужно.
        """
        from bot.discord_client import reply_private

        if isinstance(error, discord.app_commands.MissingPermissions):
            await reply_private(interaction, "Команда доступна только администраторам.")
            return
        if isinstance(error, discord.app_commands.CommandOnCooldown):
            await reply_private(
                interaction, f"Команда на кулдауне, повторите через {error.retry_after:.0f}с."
            )
            return

        log_exception(
            "Ошибка выполнения slash-команды",
            error,
            command=getattr(getattr(interaction, "command", None), "qualified_name", "unknown"),
            channel_id=getattr(getattr(interaction, "channel", None), "id", "unknown"),
            author=str(getattr(interaction, "user", "unknown")),
        )
        await reply_private(interaction, "⚠️ Команда завершилась ошибкой. Подробности в логах.")

    @bot.event
    async def on_guild_channel_delete(channel):
        cid = getattr(channel, "id", None)
        router.drop_channel_lock(cid)
        await asyncio.to_thread(ticket_logs.archive_closed_ticket, channel)
        if store.remove(cid):
            await asyncio.to_thread(store.save, True)
            logger.info(
                "Состояние удалённого канала очищено | channel_id=%s",
                getattr(channel, "id", "unknown"),
            )


def _install_shutdown_handlers(bot: commands.Bot) -> None:
    """Сохраняет состояние при SIGTERM.

    Pterodactyl останавливает контейнер сигналом, и без этого обработчика
    терялись изменения, сделанные после последнего периодического сохранения:
    ручные !stop и свежие эскалации.
    """
    loop = asyncio.get_running_loop()

    async def shutdown(sig_name: str) -> None:
        logger.info("Получен сигнал %s, сохраняю состояние и останавливаюсь", sig_name)
        store.save(force=True)
        support_agent = getattr(bot, "_support_agent", None)
        if support_agent is not None and hasattr(support_agent, "aclose"):
            await support_agent.aclose()
        await bot.close()

    for sig_name in ("SIGTERM", "SIGINT"):
        sig = getattr(signal, sig_name, None)
        if sig is None:
            continue
        try:
            loop.add_signal_handler(sig, lambda s=sig_name: asyncio.create_task(shutdown(s)))
        except (NotImplementedError, RuntimeError):
            # Windows не поддерживает add_signal_handler для этих сигналов.
            pass


def run() -> None:
    if settings.USE_PROXY:
        if settings.PROXY_URLS:
            logger.info(
                "Прокси включён (пул из %s адресов, стратегия: %s)",
                len(settings.PROXY_URLS),
                settings.PROXY_STRATEGY,
            )
        else:
            logger.info("Прокси включён: %s:%s", settings.PROXY_HOST, settings.PROXY_PORT)
    else:
        logger.info("Прокси выключен")

    async def main() -> None:
        bot = build_application()
        _install_shutdown_handlers(bot)
        try:
            async with bot:
                await bot.start(settings.DISCORD_TOKEN)
        except Exception as exc:
            if getattr(settings, "USE_PROXY", False) and getattr(settings, "DISCORD_USE_PROXY", False):
                err_text = str(exc).lower()
                if any(k in err_text for k in ("connection reset", "errno 104", "proxy", "cannot connect", "oserror", "clientoserror")):
                    logger.error(
                        "Не удалось подключиться к Discord через прокси! "
                        "Возможные причины: 1) неверный протокол (HTTP вместо SOCKS5 или наоборот); "
                        "2) прокси-сервер недоступен или сбросил соединение; "
                        "3) если бот запущен на зарубежном хостинге, отключите прокси для Discord "
                        "(задайте DISCORD_USE_PROXY=false в панели Pterodactyl или settings.toml)."
                    )
            raise

    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        logger.info("Остановка по Ctrl+C")
    except Exception as exc:
        log_exception("Критическая ошибка работы бота", exc)
        raise
    finally:
        store.save(force=True)
        logger.info("Состояние сохранено, бот остановлен")
