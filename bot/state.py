"""Состояние диалогов по каналам и его сохранение в SQLite между рестартами.

Два независимых флага «бот молчит»:

  human_mode   — эскалация или вступление сотрудника поддержки в канал.
                 Дополнительно включает модерацию спама пингами.
  bot_disabled — админ вручную выключил бота в канале командой !stop / /stop.
                 Никакой побочной логики не тянет, снимается только !start / /start.

Разделение нужно, чтобы /start не сбрасывал эскалацию, а /resume_bot не снимал
ручную блокировку.
"""

from collections import deque
from pathlib import Path
import threading
import time

from bot import settings
from bot.logging_setup import log_exception, logger
from bot.storage import BotStorage, get_storage

# Сколько id обработанных сообщений держим на канал.
_PROCESSED_IDS_LIMIT = 200
_PROCESSED_IDS_KEEP = 100
_RECENT_NORMALIZED_MAXLEN = 10


def create_channel_state() -> dict:
    return {
        "channel_name": "",
        "ticket_status": "AUTO_SUPPORT",
        "history": [],
        "facts": {},
        "summary_draft": "",
        "collect_step_count": 0,
        "human_mode": False,
        "transfer_reason": "",
        # Ручное отключение бота в канале (!stop / !start).
        "bot_disabled": False,
        "disabled_by": None,
        "disabled_at": None,
        "last_activity": time.time(),
        "last_message": "",
        "last_message_time": 0.0,
        "last_answer_time": 0.0,
        # Кто писал последним — основа для напоминаний персоналу.
        "last_staff_message_time": 0.0,
        "last_player_message_time": 0.0,
        # Напоминания: ручное отключение в канале, метка, суточный счётчик и подряд без ответа персонала.
        "reminders_disabled": False,
        "last_reminder_time": 0.0,
        "reminder_count_today": 0,
        "reminder_day": "",
        "reminder_consecutive_count": 0,
        "user_messages": deque(),
        "processed_message_ids": set(),
        "last_processed_message_id": None,
        "human_mode_ping_times": deque(),
        # Шапка открытия тикета приходит 1-2 раза подряд — отвечаем один раз.
        "ticket_opening_handled": False,
        # Окно последних нормализованных сообщений для усиленного дедупа.
        "recent_normalized": deque(maxlen=_RECENT_NORMALIZED_MAXLEN),
        # Склейка спама и очередь досылов во время генерации ответа.
        "pending_parts": [],
        "queued_followups": [],
        "debounce_task": None,
        "ai_busy": False,
    }


def _has_persistent_state(data: dict) -> bool:
    """Определяет, нужно ли сохранять канал на диск (отсекает пустые касания без сообщений/флагов)."""
    return bool(
        data.get("human_mode")
        or data.get("bot_disabled")
        or data.get("ticket_opening_handled")
        or data.get("reminders_disabled")
        or data.get("last_player_message_time")
        or data.get("last_staff_message_time")
        or data.get("history")
        or data.get("facts")
        or data.get("processed_message_ids")
        or data.get("collect_step_count")
        or data.get("summary_draft")
    )


class ConversationStore:
    """Состояния каналов и модерации с сохранением в SQLite (WAL) и авто-миграцией со старых JSON."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        self._explicit_db_path = Path(db_path) if db_path is not None else None
        self._channels: dict[int, dict] = {}
        # Хранилище нарушений упоминаний: {(guild_id, user_id): {"violations": int, "last_violation_time": float}}
        self._mention_escalations: dict[tuple[int, int], dict] = {}
        self._dirty = False
        self._lock = threading.RLock()

    def _storage(self) -> BotStorage:
        if self._explicit_db_path is not None:
            return get_storage(self._explicit_db_path)

        default_snapshot = (Path(settings.LOGS_PATH) / "conversation_state.json").resolve()
        current_snapshot = Path(settings.STATE_SNAPSHOT_FILE).resolve()
        # Если в тестах или конфиге переопределён STATE_SNAPSHOT_FILE, держим БД рядом для изоляции.
        if current_snapshot != default_snapshot:
            return get_storage(current_snapshot.with_suffix(".sqlite3"))

        sqlite_path = getattr(settings, "SQLITE_DB_PATH", None) or (Path(settings.DATA_DIR) / "bot.db")
        return get_storage(sqlite_path)

    @property
    def storage(self) -> BotStorage:
        return self._storage()

    def __contains__(self, channel_id: int) -> bool:
        return channel_id in self._channels

    def __len__(self) -> int:
        return len(self._channels)

    def items(self):
        return self._channels.items()

    def get(self, channel_id: int) -> dict | None:
        return self._channels.get(channel_id)

    def get_or_create(self, channel_id: int) -> dict:
        state = self._channels.get(channel_id)
        if state is None:
            state = create_channel_state()
            self._channels[channel_id] = state
        return state

    def reset(self, channel_id: int) -> dict:
        """Сбрасывает историю и собранные факты, сохраняя ручное отключение и счётчики напоминаний."""
        previous = self._channels.get(channel_id) or {}
        previous["superseded"] = True
        self.storage.finish_questions(channel_id)
        state = create_channel_state()
        state["channel_name"] = previous.get("channel_name", "")
        state["bot_disabled"] = bool(previous.get("bot_disabled"))
        state["disabled_by"] = previous.get("disabled_by")
        state["disabled_at"] = previous.get("disabled_at")
        state["reminders_disabled"] = bool(previous.get("reminders_disabled"))
        state["last_reminder_time"] = previous.get("last_reminder_time", 0.0)
        state["reminder_count_today"] = previous.get("reminder_count_today", 0)
        state["reminder_day"] = previous.get("reminder_day", "")
        state["reminder_consecutive_count"] = int(previous.get("reminder_consecutive_count", 0) or 0)
        self._channels[channel_id] = state
        self.mark_dirty()
        return state

    def remove(self, channel_id) -> bool:
        if channel_id is None:
            return False
        previous = self._channels.pop(channel_id, None)
        if previous is not None:
            previous["superseded"] = True
        self.storage.finish_questions(channel_id)
        removed = previous is not None
        if removed:
            self.mark_dirty()
        return removed

    def mark_dirty(self) -> None:
        self._dirty = True

    def touch(self, state: dict) -> None:
        state["last_activity"] = time.time()

    # ── История диалога и факты тикета ───────────────────────────────────────
    def append_turn(self, state: dict, user_text: str, answer: str, author_is_bot: bool) -> None:
        """Добавляет пару реплик и обрезает историю до max_history."""
        author_label = "Система" if author_is_bot else "Пользователь"
        state["history"].append({"role": "user", "content": f"[{author_label}] {user_text}"})
        state["history"].append({"role": "assistant", "content": answer or ""})

        limit = max(settings.MAX_HISTORY, 1) * 2
        if len(state["history"]) > limit:
            state["history"] = state["history"][-limit:]

    def update_facts(
        self,
        state: dict,
        updates: dict[str, str],
        source: str = "user_message",
    ) -> None:
        """Безопасно обновляет факты о тикете с учётом приоритета источника.

        Факты из шапки анкеты тикет-бота (ticket_header) или внутреннего API (api_verified)
        не перезаписываются предположениями модели из обычных сообщений, если значение уже заполнено.
        """
        if not updates:
            return
        priority = {"user_message": 1, "llm_extracted": 1, "ticket_header": 2, "api_verified": 3}
        new_prio = priority.get(source, 1)
        facts = state.setdefault("facts", {})

        for key, raw_val in updates.items():
            val = str(raw_val or "").strip()
            if not val:
                continue
            existing = facts.get(key)
            if isinstance(existing, dict):
                old_prio = priority.get(str(existing.get("source", "user_message")), 1)
                if old_prio > new_prio and existing.get("value"):
                    continue
            facts[key] = {
                "value": val[:200],
                "source": source,
                "updated_at": time.time(),
            }
        self.mark_dirty()

    @staticmethod
    def flat_facts(state: dict) -> dict[str, str]:
        """Возвращает плоский словарь {ключ: значение} для удобного чтения."""
        result: dict[str, str] = {}
        for k, v in (state.get("facts") or {}).items():
            if isinstance(v, dict):
                val = str(v.get("value") or "").strip()
            else:
                val = str(v or "").strip()
            if val:
                result[k] = val
        return result

    def remember_processed(self, state: dict, message_id: int) -> None:
        processed = state["processed_message_ids"]
        processed.add(int(message_id))
        state["last_processed_message_id"] = int(message_id)
        if len(processed) > _PROCESSED_IDS_LIMIT:
            kept = sorted(processed)[-_PROCESSED_IDS_KEEP:]
            state["processed_message_ids"] = set(kept)

    # ── Эскалация нарушений упоминаний ───────────────────────────────────────
    def get_mention_escalation(self, guild_id: int, user_id: int) -> dict:
        """Возвращает данные о нарушениях пользователя на сервере с учётом периода сброса."""
        key = (int(guild_id), int(user_id))
        record = self._mention_escalations.get(key)
        if not record:
            return {"violations": 0, "last_violation_time": 0.0}

        now = time.time()
        reset_days = settings.MENTION_ESCALATION_RESET_DAYS
        if reset_days > 0 and record.get("last_violation_time", 0.0):
            if now - record["last_violation_time"] > reset_days * 86400:
                record = {"violations": 0, "last_violation_time": 0.0}
                self._mention_escalations[key] = record
                self.mark_dirty()
        return record

    def record_mention_violation(self, guild_id: int, user_id: int, now: float | None = None) -> int:
        """Регистрирует нарушение и возвращает новое количество нарушений."""
        current = self.get_mention_escalation(guild_id, user_id)
        violations = int(current.get("violations", 0)) + 1
        record = {
            "violations": violations,
            "last_violation_time": time.time() if now is None else float(now),
        }
        self._mention_escalations[(int(guild_id), int(user_id))] = record
        self.mark_dirty()
        return violations

    # ── Сохранение и восстановление через SQLite ─────────────────────────────
    def save(self, force: bool = False) -> None:
        with self._lock:
            if not force and not self._dirty:
                return

            persistable_channels = {
                int(cid): data
                for cid, data in list(self._channels.items())
                if _has_persistent_state(data)
            }

            now = time.time()
            reset_seconds = (
                settings.MENTION_ESCALATION_RESET_DAYS * 86400
                if settings.MENTION_ESCALATION_RESET_DAYS > 0
                else 0
            )
            valid_escalations: dict[tuple[int, int], dict] = {}
            for key, esc in list(self._mention_escalations.items()):
                last_v = float(esc.get("last_violation_time", 0.0) or 0.0)
                if reset_seconds > 0 and last_v and (now - last_v > reset_seconds):
                    continue
                if int(esc.get("violations", 0) or 0) > 0:
                    valid_escalations[key] = esc

            try:
                self._storage().save_snapshot(
                    persistable_channels,
                    valid_escalations,
                    processed_keep_limit=_PROCESSED_IDS_LIMIT,
                )
                self._dirty = False
            except Exception as exc:
                log_exception("Не удалось сохранить состояние тикетов в SQLite", exc)

    def load(self, active_channel_ids: set[int] | None = None) -> None:
        """Загружает состояние из SQLite (при первом запуске мигрируя старые JSON-файлы)."""
        storage = self._storage()
        default_snapshot = (Path(settings.LOGS_PATH) / "conversation_state.json").resolve()
        current_snapshot = Path(settings.STATE_SNAPSHOT_FILE).resolve()
        active_logs_dir = settings.LOG_ACTIVE_DIR if current_snapshot == default_snapshot else None

        try:
            storage.migrate_legacy_state_and_logs(
                state_json_path=settings.STATE_SNAPSHOT_FILE,
                active_logs_dir=active_logs_dir,
                max_history_turns=settings.MAX_HISTORY,
            )
            channels_data, escalations_data = storage.load_snapshot()
        except Exception as exc:
            log_exception("Не удалось загрузить состояние тикетов из SQLite", exc)
            return

        now = time.time()
        restored = human_mode_cnt = disabled_cnt = 0

        for channel_id, data in channels_data.items():
            last_activity = float(data.get("last_activity", now) or now)
            is_live_channel = active_channel_ids is not None and channel_id in active_channel_ids
            # Живой открытый канал в Discord никогда не теряет состояние по TTL!
            if (
                not is_live_channel
                and settings.STATE_TTL_SECONDS > 0
                and now - last_activity > settings.STATE_TTL_SECONDS
            ):
                continue

            state = create_channel_state()
            state["channel_name"] = data.get("channel_name", "")
            state["ticket_status"] = data.get("ticket_status", "AUTO_SUPPORT")
            state["human_mode"] = bool(data.get("human_mode"))
            state["transfer_reason"] = data.get("transfer_reason", "")
            state["bot_disabled"] = bool(data.get("bot_disabled"))
            state["disabled_by"] = data.get("disabled_by")
            state["disabled_at"] = data.get("disabled_at")
            state["ticket_opening_handled"] = bool(data.get("ticket_opening_handled"))
            state["last_activity"] = last_activity
            state["last_message"] = data.get("last_message", "")
            state["last_message_time"] = float(data.get("last_message_time", 0.0) or 0.0)
            state["last_answer_time"] = float(data.get("last_answer_time", 0.0) or 0.0)
            state["reminders_disabled"] = bool(data.get("reminders_disabled"))
            state["reminder_day"] = str(data.get("reminder_day", "") or "")
            state["last_staff_message_time"] = float(data.get("last_staff_message_time", 0.0) or 0.0)
            state["last_player_message_time"] = float(data.get("last_player_message_time", 0.0) or 0.0)
            state["last_reminder_time"] = float(data.get("last_reminder_time", 0.0) or 0.0)
            state["reminder_count_today"] = int(data.get("reminder_count_today", 0) or 0)
            state["reminder_consecutive_count"] = int(data.get("reminder_consecutive_count", 0) or 0)
            state["collect_step_count"] = int(data.get("collect_step_count", 0) or 0)
            state["facts"] = dict(data.get("facts") or {})
            state["summary_draft"] = str(data.get("summary_draft", "") or "")

            limit = max(settings.MAX_HISTORY, 1) * 2
            loaded_history = list(data.get("history") or [])
            state["history"] = loaded_history[-limit:]

            proc_ids = set(data.get("processed_message_ids") or set())
            state["processed_message_ids"] = proc_ids
            state["last_processed_message_id"] = data.get("last_processed_message_id")

            self._channels[channel_id] = state
            restored += 1
            human_mode_cnt += bool(state["human_mode"])
            disabled_cnt += bool(state["bot_disabled"])

        self._mention_escalations = {}
        reset_seconds = (
            settings.MENTION_ESCALATION_RESET_DAYS * 86400
            if settings.MENTION_ESCALATION_RESET_DAYS > 0
            else 0
        )
        for (guild_id, user_id), esc in escalations_data.items():
            last_v = float(esc.get("last_violation_time", 0.0) or 0.0)
            if reset_seconds > 0 and last_v and (now - last_v > reset_seconds):
                continue
            self._mention_escalations[(guild_id, user_id)] = {
                "violations": int(esc.get("violations", 0) or 0),
                "last_violation_time": last_v,
            }

        logger.info(
            "Восстановлено состояний тикетов (SQLite): %s | human_mode=%s | выключен вручную=%s | нарушителей упоминаний=%s",
            restored,
            human_mode_cnt,
            disabled_cnt,
            len(self._mention_escalations),
        )

    def cleanup_expired(self, active_channel_ids: set[int] | None = None) -> int:
        if settings.STATE_TTL_SECONDS <= 0:
            return 0

        now = time.time()
        expired = [
            channel_id
            for channel_id, data in self._channels.items()
            if (active_channel_ids is None or channel_id not in active_channel_ids)
            and now - data.get("last_activity", now) > settings.STATE_TTL_SECONDS
        ]
        for channel_id in expired:
            self._channels.pop(channel_id, None)

        if expired:
            self.mark_dirty()
            logger.info("Очищены устаревшие состояния закрытых тикетов: %s", len(expired))
        return len(expired)


store = ConversationStore()
