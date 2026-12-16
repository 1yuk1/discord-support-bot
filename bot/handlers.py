"""Обработка входящих сообщений: фильтры, склейка, очередь канала, вызов AI."""

import asyncio
import time

from bot import intake, mention_moderation, policy, reminders, settings, ticket_logs
from bot.discord_client import moderate_ping_spam, safe_send
from bot.escalation import (
    TRANSFER_ANSWER,
    is_user_human_transfer,
    should_force_human_transfer,
)
from bot.filters import (
    IMAGE_ONLY_PLACEHOLDER,
    extract_image_urls,
    extract_message_text,
    is_chitchat_or_thanks,
    is_ticket_channel_allowed,
    is_ticket_close_notification,
    is_ticket_opening_message,
    is_ticket_system_ignore,
    should_use_message_as_question,
)
from bot.limits import (
    channel_cooldown_remaining,
    global_rate_limiter,
    is_duplicate_message,
    user_flood_detected,
)
from bot.llm import ERROR_PREFIX, ERROR_TIMEOUT
from bot.logging_setup import channel_label, log_exception, logger
from bot.server_api import server_api
from bot.state import store
from bot.text_utils import normalize_for_dedup

COOLDOWN_NOTICE = "⏳ Подождите {seconds} секунд перед следующим вопросом."
GLOBAL_LIMIT_NOTICE = "⏳ Слишком много сообщений. Подождите минуту."
FLOOD_NOTICE = "⏳ Не флудите! Подождите перед следующим вопросом."

# Флаг активной политики: вступление живого стаффа в канал ставит бота на тихую паузу.
STAFF_REPLY_PAUSES_BOT = True


class MessageRouter:
    """Решает, отвечать ли на сообщение, и как именно."""

    def __init__(self, bot, agent) -> None:
        self._bot = bot
        self._agent = agent
        self._semaphore = asyncio.Semaphore(max(settings.AI_MAX_CONCURRENT_REQUESTS, 1))
        self._channel_locks: dict[object, asyncio.Lock] = {}
        self._ticket_categories = set(settings.TICKET_CATEGORY_IDS)
        self._bot_role_ids = set(settings.BOT_ROLE_IDS)
        self._ignored_role_ids = set(settings.IGNORED_ROLE_IDS)
        self.reminder_service = reminders.ReminderService(bot, agent)

    def _get_channel_lock(self, channel_id) -> asyncio.Lock:
        lock = self._channel_locks.get(channel_id)
        if lock is None:
            lock = asyncio.Lock()
            self._channel_locks[channel_id] = lock
        return lock

    def drop_channel_lock(self, channel_id) -> None:
        self._channel_locks.pop(channel_id, None)

    def refresh_settings(self) -> None:
        """Перечитывает id категорий и ролей после /config reload."""
        self._ticket_categories = set(settings.TICKET_CATEGORY_IDS)
        self._bot_role_ids = set(settings.BOT_ROLE_IDS)
        self._ignored_role_ids = set(settings.IGNORED_ROLE_IDS)
        if hasattr(self, "reminder_service") and hasattr(self.reminder_service, "_warned_missing_roles"):
            self.reminder_service._warned_missing_roles.clear()

    # ── Проверки доступа ─────────────────────────────────────────────────────
    def is_ticket_channel(self, channel) -> bool:
        guild = getattr(channel, "guild", None)
        guild_id = getattr(guild, "id", None)
        guild_cfg = settings.get_guild_config(guild_id)
        allowed_cats = guild_cfg.ticket_category_ids or list(self._ticket_categories)
        return is_ticket_channel_allowed(
            channel,
            allowed_category_ids=allowed_cats,
            excluded_category_ids=guild_cfg.excluded_category_ids,
        )

    def has_ignored_role(self, member) -> bool:
        if member is None:
            return False
        guild = getattr(member, "guild", None)
        guild_id = getattr(guild, "id", None)
        guild_cfg = settings.get_guild_config(guild_id)
        staff_roles = set(guild_cfg.staff_role_ids or self._ignored_role_ids)
        if staff_roles and any(
            getattr(role, "id", None) in staff_roles for role in getattr(member, "roles", []) or []
        ):
            return True
        return False

    def bot_has_required_role(self, guild) -> bool:
        guild_id = getattr(guild, "id", None)
        guild_cfg = settings.get_guild_config(guild_id)
        required_roles = guild_cfg.bot_role_ids or list(self._bot_role_ids)
        if not required_roles:
            return True
        if guild is None or self._bot.user is None:
            return False
        member = guild.get_member(self._bot.user.id)
        if member is None:
            return False
        return any(role.id in required_roles for role in getattr(member, "roles", []) or [])

    # ── Debounce и очередь досылов ───────────────────────────────────────────
    @staticmethod
    def cancel_debounce(state: dict) -> None:
        task = state.get("debounce_task")
        if task is not None and not task.done():
            task.cancel()
        state["debounce_task"] = None
        state["pending_parts"] = []

    @staticmethod
    def _merge_parts(parts: list[dict]) -> tuple[str, list[str], bool]:
        """Склеивает буфер в один текст, отбрасывая подряд идущие повторы."""
        texts: list[str] = []
        images: list[str] = []
        author_is_bot = False

        for part in parts:
            text = (part.get("text") or "").strip()
            if text and text != IMAGE_ONLY_PLACEHOLDER and (
                not texts or normalize_for_dedup(texts[-1]) != normalize_for_dedup(text)
            ):
                texts.append(text)
            for url in part.get("image_urls") or []:
                if url not in images:
                    images.append(url)
            author_is_bot = author_is_bot or bool(part.get("author_is_bot"))

        merged_text = "\n".join(texts).strip()
        if not merged_text and images:
            merged_text = IMAGE_ONLY_PLACEHOLDER
        return merged_text, images, author_is_bot

    def queue_message(self, channel, state: dict, text: str, image_urls, author_is_bot) -> bool:
        """Кладёт сообщение в буфер склейки. False — склейка отключена."""
        if settings.MESSAGE_DEBOUNCE_SECONDS <= 0:
            return False

        state.setdefault("pending_parts", []).append({
            "text": text,
            "image_urls": list(image_urls or []),
            "author_is_bot": bool(author_is_bot),
        })

        task = state.get("debounce_task")
        if task is not None and not task.done():
            task.cancel()
        state["debounce_task"] = asyncio.create_task(self._debounce_flush(channel, state))

        logger.info(
            "Сообщение в буфере склейки | channel_id=%s | частей=%s | пауза=%.1fс",
            getattr(channel, "id", "unknown"),
            len(state["pending_parts"]),
            settings.MESSAGE_DEBOUNCE_SECONDS,
        )
        return True

    async def _debounce_flush(self, channel, state: dict) -> None:
        try:
            await asyncio.sleep(max(settings.MESSAGE_DEBOUNCE_SECONDS, 0.1))
        except asyncio.CancelledError:
            return

        parts = state.get("pending_parts") or []
        state["pending_parts"] = []
        state["debounce_task"] = None

        if not parts or state.get("human_mode") or state.get("bot_disabled"):
            return

        text, image_urls, author_is_bot = self._merge_parts(parts)
        if not text and not image_urls:
            return
        if not text:
            text = IMAGE_ONLY_PLACEHOLDER

        logger.info(
            "Склейка завершена | channel_id=%s | частей=%s | preview=%s",
            getattr(channel, "id", "unknown"),
            len(parts),
            text[:200].replace("\n", " "),
        )
        try:
            await self.run_ai_reply(channel, state, text, image_urls, author_is_bot)
        except Exception as exc:
            log_exception(
                "Необработанная ошибка при обработке склейки",
                exc,
                channel_id=getattr(channel, "id", "unknown"),
            )

    # ── Ответ AI с per-channel сериализацией, Policy Layer и очередью досылов ─
    async def _invoke_agent_answer(
        self,
        channel_id,
        state: dict,
        text: str,
        history_snapshot: list[dict],
        image_urls,
        extra_system_instruction: str = "",
    ) -> tuple[str, list[dict]]:
        async with self._semaphore:
            try:
                agen_fn = getattr(self._agent, "agenerate_answer", None)
                if callable(agen_fn):
                    coro = agen_fn(
                        text,
                        history_snapshot,
                        image_urls,
                        channel_name=state.get("channel_name", ""),
                        extra_system_instruction=extra_system_instruction,
                        response_format=policy.STRUCTURED_RESPONSE_FORMAT,
                        known_facts=store.flat_facts(state),
                        collect_step_count=int(state.get("collect_step_count", 0) or 0),
                    )
                    return await asyncio.wait_for(
                        coro,
                        timeout=settings.AI_REQUEST_TIMEOUT_SECONDS + 10,
                    )

                gen_fn = self._agent.generate_answer
                if asyncio.iscoroutinefunction(gen_fn):
                    raw = await asyncio.wait_for(
                        gen_fn(text, history_snapshot, image_urls),
                        timeout=settings.AI_REQUEST_TIMEOUT_SECONDS + 10,
                    )
                else:
                    raw = await asyncio.wait_for(
                        asyncio.to_thread(gen_fn, text, history_snapshot, image_urls),
                        timeout=settings.AI_REQUEST_TIMEOUT_SECONDS + 10,
                    )
                return raw, []
            except asyncio.TimeoutError:
                logger.error(
                    "AI превысил таймаут | channel_id=%s | timeout=%sс",
                    channel_id,
                    settings.AI_REQUEST_TIMEOUT_SECONDS,
                )
                return ERROR_TIMEOUT, []

    async def run_ai_reply(self, channel, state: dict, text: str, image_urls, author_is_bot) -> None:
        channel_id = getattr(channel, "id", "unknown")

        if state.get("human_mode") or state.get("bot_disabled"):
            return

        lock = self._get_channel_lock(channel_id)
        if state.get("ai_busy") or lock.locked():
            state.setdefault("queued_followups", []).append({
                "text": text,
                "image_urls": list(image_urls or []),
                "author_is_bot": bool(author_is_bot),
            })
            logger.info(
                "AI занят в канале — досыл поставлен в очередь (%s шт.) | channel_id=%s",
                len(state["queued_followups"]),
                channel_id,
            )
            return

        async with lock:
            cur_text = text
            cur_images = list(image_urls or [])
            cur_is_bot = bool(author_is_bot)
            is_followup_turn = False

            while True:
                if state.get("human_mode") or state.get("bot_disabled"):
                    state["queued_followups"] = []
                    return

                if not is_followup_turn:
                    if is_duplicate_message(state, cur_text) and not cur_images:
                        logger.info(
                            "Пропуск дубликата | channel_id=%s | preview=%s",
                            channel_id,
                            cur_text[:200].replace("\n", " "),
                        )
                        return

                    cooldown = channel_cooldown_remaining(state)
                    if cooldown > 0:
                        await safe_send(channel, COOLDOWN_NOTICE.format(seconds=cooldown))
                        return

                if not global_rate_limiter.allow():
                    await safe_send(channel, GLOBAL_LIMIT_NOTICE)
                    return

                logger.info(
                    "Генерация ответа | channel_id=%s | followup=%s | preview=%s",
                    channel_id,
                    is_followup_turn,
                    cur_text[:200].replace("\n", " "),
                )

                intake_res = intake.parse_ticket_message(
                    cur_text,
                    channel_name=state.get("channel_name", ""),
                    has_images=bool(cur_images),
                )
                if intake_res.facts:
                    store.update_facts(
                        state,
                        intake_res.facts,
                        source="ticket_header" if intake_res.is_opening_form else "user_message",
                    )
                clean_q = intake_res.clean_question or cur_text

                state["ai_busy"] = True
                raw_answer = None
                matched_metas: list[dict] = []
                history_snapshot = list(state["history"])
                api_result = None
                if server_api.is_enabled:
                    try:
                        nick_entry = (state.get("facts") or {}).get("nickname")
                        header_nick = (
                            str(nick_entry.get("value") or "").strip()
                            if isinstance(nick_entry, dict) and nick_entry.get("source") == "ticket_header"
                            else ""
                        )
                        api_result = await server_api.inspect_ticket_context(
                            cur_text,
                            channel_name=state.get("channel_name", ""),
                            known_facts=store.flat_facts(state),
                            header_nickname=header_nick,
                            discord_user_id=int(state.get("last_user_id", 0) or 0),
                            history=history_snapshot,
                        )
                        if api_result is not None:
                            logger.info(
                                "Integration API lookup | channel_id=%s | kind=%s | status=%s | policy=%s",
                                channel_id,
                                api_result.kind,
                                api_result.status,
                                api_result.recommended_policy,
                            )
                    except Exception as api_exc:
                        log_exception("Ошибка вызова SinusSMP Integration API", api_exc, channel_id=channel_id)
                api_extra = api_result.prompt_context if api_result is not None else ""
                try:
                    try:
                        async with channel.typing():
                            raw_answer, matched_metas = await self._invoke_agent_answer(
                                channel_id,
                                state,
                                cur_text,
                                history_snapshot,
                                cur_images,
                                extra_system_instruction=api_extra,
                            )
                    except Exception as typing_exc:
                        if raw_answer is None:
                            logger.debug(
                                "Сбой отправки статуса 'typing' в Discord (игнорируется): %s",
                                typing_exc,
                            )
                            raw_answer, matched_metas = await self._invoke_agent_answer(
                                channel_id,
                                state,
                                cur_text,
                                history_snapshot,
                                cur_images,
                                extra_system_instruction=api_extra,
                            )
                except Exception as exc:
                    log_exception("Сбой в run_ai_reply", exc, channel_id=channel_id)
                    raw_answer = ERROR_TIMEOUT
                finally:
                    state["ai_busy"] = False

                if state.get("human_mode") or state.get("bot_disabled"):
                    state["queued_followups"] = []
                    logger.info(
                        "Ответ отменён: канал перешёл в human_mode/bot_disabled во время генерации | channel_id=%s",
                        channel_id,
                    )
                    return

                is_error = bool(raw_answer) and raw_answer.startswith(ERROR_PREFIX)
                if is_error:
                    clean_answer = raw_answer
                    target_status = state.get("ticket_status", "AUTO_SUPPORT")
                    logger.warning(
                        "Игроку отправлен текст ошибки | channel_id=%s | answer=%s",
                        channel_id,
                        raw_answer,
                    )
                else:
                    parsed_out = policy.parse_agent_response(raw_answer or "")
                    if parsed_out.extracted_facts:
                        store.update_facts(state, parsed_out.extracted_facts, source="llm_extracted")
                    if parsed_out.summary_note:
                        state["summary_draft"] = f"[Со слов игрока] {parsed_out.summary_note}"

                    clean_answer, target_status = policy.decide_post_turn_transition(
                        clean_question=clean_q,
                        matched_metas=matched_metas,
                        parsed_output=parsed_out,
                        known_facts=store.flat_facts(state),
                        collect_step_count=int(state.get("collect_step_count", 0) or 0),
                        api_policy_hint=api_result.recommended_policy if api_result is not None else "",
                    )

                await safe_send(channel, clean_answer)

                state["last_message"] = cur_text
                state["last_message_time"] = time.time()
                if not is_error:
                    state["last_answer_time"] = time.time()

                ticket_logs.append_entry(channel, 0, "user", cur_text, bot_response=clean_answer)
                store.append_turn(state, cur_text, clean_answer, cur_is_bot)
                store.touch(state)
                store.mark_dirty()

                if target_status == "HUMAN_MODE":
                    state["queued_followups"] = []
                    self._activate_human_mode(channel, state, "llm_in_answer")
                    return
                elif target_status == "COLLECTING_INFO" and not is_error:
                    state["ticket_status"] = "COLLECTING_INFO"
                    state["collect_step_count"] = int(state.get("collect_step_count", 0) or 0) + 1
                    store.mark_dirty()
                elif not is_error:
                    state["ticket_status"] = "AUTO_SUPPORT"

                queued = state.get("queued_followups") or []
                if not queued:
                    break

                state["queued_followups"] = []
                cur_text, cur_images, cur_is_bot = self._merge_parts(queued)
                if not cur_text and not cur_images:
                    break
                if not cur_is_bot and not cur_images and is_chitchat_or_thanks(cur_text):
                    break
                is_followup_turn = True

    def _activate_human_mode(self, channel, state: dict, reason: str, silent_log: bool = False) -> None:
        state["human_mode"] = True
        state["ticket_status"] = "HUMAN_MODE"
        state["transfer_reason"] = reason
        self.cancel_debounce(state)
        state["queued_followups"] = []
        store.mark_dirty()
        store.save(force=True)

        if not silent_log:
            bot_user = self._bot.user
            ticket_logs.append_entry(
                channel,
                bot_user.id if bot_user is not None else 0,
                str(bot_user) if bot_user is not None else "bot",
                "Режим передачи человеку активирован",
                is_human_transfer=True,
                transfer_reason=reason,
            )
        logger.info(
            "Тикет передан человеку | channel_id=%s | reason=%s",
            getattr(channel, "id", "unknown"),
            reason,
        )

    async def _handle_transfer_request(self, message, state: dict, text: str, reason: str) -> None:
        """Просьба о человеке идёт в обход рейтлимитов."""
        self.cancel_debounce(state)
        state["queued_followups"] = []
        await safe_send(message.channel, TRANSFER_ANSWER)

        now = time.time()
        state["last_message"] = text
        state["last_message_time"] = now
        state["last_answer_time"] = now
        state["human_mode"] = True
        state["ticket_status"] = "HUMAN_MODE"
        state["transfer_reason"] = reason
        store.mark_dirty()
        store.save(force=True)

        ticket_logs.append_entry(
            message.channel,
            message.author.id,
            str(message.author),
            text,
            bot_response=TRANSFER_ANSWER,
            is_human_transfer=True,
            transfer_reason=reason,
        )
        store.append_turn(state, text, TRANSFER_ANSWER, message.author.bot)
        logger.info(
            "Тикет передан человеку | channel=%s | reason=%s",
            channel_label(message.channel),
            reason,
        )

    # ── Напоминания ──────────────────────────────────────────────────────────
    def _record_reminder_activity(self, message, channel_id) -> None:
        """Отмечает в состоянии, кто писал последним: персонал или игрок."""
        if not settings.REMINDERS_ENABLED:
            return

        guild = getattr(message, "guild", None)
        category_id = getattr(message.channel, "category_id", None)
        config = settings.reminder_config_for(category_id, getattr(guild, "id", None) if guild else None)
        if not config.get("enabled"):
            return

        state = store.get_or_create(channel_id)
        is_staff_author = self.has_ignored_role(message.author) or reminders.is_staff(
            message.author, config.get("staff_role_ids")
        )
        reminders.record_activity(
            state,
            is_staff_author=is_staff_author,
            is_bot_author=bool(message.author.bot),
        )
        store.mark_dirty()

    # ── Точка входа ──────────────────────────────────────────────────────────
    async def handle_message(self, message) -> None:
        channel = message.channel
        channel_id = getattr(channel, "id", "unknown")
        ch_label = channel_label(channel)
        bot_user = self._bot.user

        # Свои же сообщения игнорируем всегда и до любых проверок.
        if bot_user is not None and message.author.id == bot_user.id:
            return

        # Проверка запрещённых упоминаний выполняется рано:
        # после собственного бота, но до AI, debounce и передачи оператору.
        if not message.author.bot and not getattr(message.author, "system", False):
            await mention_moderation.handle_mention_moderation(message)

        if not self.is_ticket_channel(channel):
            await self._bot.process_commands(message)
            return

        # Команды обрабатываем до всех фильтров, иначе !start не сработает
        # в канале, где бот выключен.
        if not message.author.bot and (message.content or "").lstrip().startswith(
            settings.COMMAND_PREFIX
        ):
            await self._bot.process_commands(message)
            return

        if message.author.bot and not should_use_message_as_question(message):
            return

        # Активность отмечаем ДО обработки стаффа: ответ хелпера обязан сбросить
        # отсчёт напоминаний.
        self._record_reminder_activity(message, channel_id)

        state = store.get_or_create(channel_id)
        ch_name = getattr(channel, "name", "") or ""
        if ch_name:
            state["channel_name"] = ch_name
        if not message.author.bot:
            state["last_user_id"] = int(getattr(message.author, "id", 0) or 0)

        # Вступление живого сотрудника стаффа в тикет: бот молча уступает диалог человеку,
        # не отправляя никаких лишних сообщений в канал.
        if not message.author.bot and self.has_ignored_role(message.author):
            if STAFF_REPLY_PAUSES_BOT and not state.get("bot_disabled") and not state.get("human_mode"):
                store.touch(state)
                self._activate_human_mode(channel, state, "staff_replied", silent_log=True)
                logger.info(
                    "Сотрудник ответил в тикете — бот переведён на тихую паузу | channel=%s | author=%s",
                    ch_label,
                    message.author,
                )
            else:
                logger.info(
                    "Игнор по роли | channel=%s | author=%s", ch_label, message.author
                )
            return

        store.touch(state)

        if message.id in state["processed_message_ids"]:
            return

        text = extract_message_text(message)
        image_urls = extract_image_urls(message)
        if not text and not image_urls:
            return
        if not text:
            text = IMAGE_ONLY_PLACEHOLDER

        # Системные сообщения и макросы тикет-бота (Sinus Tikets и др.).
        if message.author.bot:
            if is_ticket_close_notification(text):
                store.remember_processed(state, message.id)
                store.mark_dirty()
                logger.info("Уведомление о закрытии тикета пропущено | channel=%s", ch_label)
                return
            if is_ticket_system_ignore(text):
                store.remember_processed(state, message.id)
                if is_ticket_opening_message(text):
                    state["ticket_opening_handled"] = True
                store.mark_dirty()
                logger.info("Служебное приветствие/макрос тикет-бота пропущено | channel=%s", ch_label)
                return
            if is_ticket_opening_message(text):
                if state["ticket_opening_handled"]:
                    store.remember_processed(state, message.id)
                    store.mark_dirty()
                    return
                state["ticket_opening_handled"] = True
                store.mark_dirty()
            else:
                # Любое сообщение стороннего бота без маркера открытия тикета —
                # это служебная панель или макрос модератора, отвечать на него нельзя даже после рестарта.
                store.remember_processed(state, message.id)
                store.mark_dirty()
                logger.info("Служебное сообщение стороннего бота/макрос пропущено | channel=%s", ch_label)
                return

        logger.info(
            "Сообщение принято | channel=%s | author=%s | preview=%s",
            ch_label,
            message.author,
            text[:300].replace("\n", " "),
        )
        store.remember_processed(state, message.id)

        # Бот выключен админом: ведём лог, но не отвечаем и не зовём человека.
        if state.get("bot_disabled"):
            ticket_logs.append_entry(
                message.channel,
                message.author.id,
                str(message.author),
                text,
                image_urls=image_urls or None,
            )
            logger.info("Бот выключен в канале, ответ не отправлен | channel=%s", ch_label)
            return

        pre_intake = intake.parse_ticket_message(
            text, channel_name=ch_name, has_images=bool(image_urls)
        )
        if pre_intake.facts:
            store.update_facts(
                state,
                pre_intake.facts,
                source="ticket_header" if pre_intake.is_opening_form else "user_message",
            )
        clean_pre_text = pre_intake.clean_question or text

        transfer_reason = None
        if is_user_human_transfer(clean_pre_text):
            transfer_reason = "phrase"
        elif should_force_human_transfer(clean_pre_text):
            transfer_reason = "forced_keyword"

        if transfer_reason is None and not message.author.bot and user_flood_detected(state):
            await safe_send(message.channel, FLOOD_NOTICE)
            return

        ticket_logs.append_entry(
            message.channel,
            message.author.id,
            str(message.author),
            text,
            image_urls=image_urls or None,
        )

        if state["human_mode"]:
            logger.info("Канал в режиме передачи человеку | channel=%s", ch_label)
            self.cancel_debounce(state)
            state["queued_followups"] = []
            await moderate_ping_spam(message, state)
            store.mark_dirty()
            return

        if not self.bot_has_required_role(message.guild):
            guild_cfg = settings.get_guild_config(
                getattr(message.guild, "id", None) if message.guild else None
            )
            logger.info(
                "У бота нет требуемой роли | channel=%s | required=%s",
                ch_label,
                sorted(guild_cfg.bot_role_ids or self._bot_role_ids),
            )
            return

        if transfer_reason is not None:
            await self._handle_transfer_request(message, state, text, transfer_reason)
            return

        if not message.author.bot and not image_urls and is_chitchat_or_thanks(text):
            self.cancel_debounce(state)
            state["queued_followups"] = []
            logger.info("Пропуск короткой благодарности/реакции (отмена буфера) | channel=%s", ch_label)
            return

        if self.queue_message(message.channel, state, text, image_urls, message.author.bot):
            return

        await self.run_ai_reply(
            message.channel, state, text, image_urls, message.author.bot
        )
