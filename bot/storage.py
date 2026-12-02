"""Единое SQLite-хранилище состояния тикетов, истории диалогов, фактов и метрик (WAL).

Работает поверх стандартного sqlite3 без внешних зависимостей:
- режим journal_mode=WAL + synchronous=NORMAL + busy_timeout=5000мс;
- потокобезопасная сериализация записи через RLock и выделенный single-worker
  ThreadPoolExecutor для неблокирующего вызова из asyncio event loop Discord;
- идемпотентный авто-мигратор старых JSON-файлов (conversation_state.json,
  data/metrics.json и активных переписок logs/active/ticket-*.json) с созданием .bak копий.
"""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import sqlite3
import threading
import time

from bot.logging_setup import log_exception, logger

SCHEMA_VERSION = 1

_DDL = """
CREATE TABLE IF NOT EXISTS tickets (
    channel_id INTEGER PRIMARY KEY,
    channel_name TEXT NOT NULL DEFAULT '',
    ticket_status TEXT NOT NULL DEFAULT 'AUTO_SUPPORT',
    human_mode INTEGER NOT NULL DEFAULT 0,
    transfer_reason TEXT NOT NULL DEFAULT '',
    bot_disabled INTEGER NOT NULL DEFAULT 0,
    disabled_by TEXT,
    disabled_at REAL,
    ticket_opening_handled INTEGER NOT NULL DEFAULT 0,
    reminders_disabled INTEGER NOT NULL DEFAULT 0,
    last_activity REAL NOT NULL DEFAULT 0.0,
    last_message TEXT NOT NULL DEFAULT '',
    last_message_time REAL NOT NULL DEFAULT 0.0,
    last_answer_time REAL NOT NULL DEFAULT 0.0,
    last_staff_message_time REAL NOT NULL DEFAULT 0.0,
    last_player_message_time REAL NOT NULL DEFAULT 0.0,
    last_reminder_time REAL NOT NULL DEFAULT 0.0,
    reminder_count_today INTEGER NOT NULL DEFAULT 0,
    reminder_day TEXT NOT NULL DEFAULT '',
    reminder_consecutive_count INTEGER NOT NULL DEFAULT 0,
    collect_step_count INTEGER NOT NULL DEFAULT 0,
    facts_json TEXT NOT NULL DEFAULT '{}',
    summary_draft TEXT NOT NULL DEFAULT '',
    history_json TEXT NOT NULL DEFAULT '[]'
);

CREATE TABLE IF NOT EXISTS pending_questions (
    message_id INTEGER PRIMARY KEY,
    channel_id INTEGER NOT NULL,
    part_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS processed_messages (
    channel_id INTEGER NOT NULL,
    message_id INTEGER NOT NULL,
    created_at REAL NOT NULL,
    PRIMARY KEY (channel_id, message_id)
);

CREATE INDEX IF NOT EXISTS idx_processed_channel
    ON processed_messages(channel_id, created_at);

CREATE TABLE IF NOT EXISTS ticket_entries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    channel_id INTEGER NOT NULL,
    channel_name TEXT NOT NULL DEFAULT '',
    timestamp TEXT NOT NULL,
    user_id TEXT NOT NULL DEFAULT '0',
    username TEXT NOT NULL DEFAULT '',
    message TEXT NOT NULL DEFAULT '',
    bot_response TEXT,
    is_human_transfer INTEGER NOT NULL DEFAULT 0,
    transfer_reason TEXT,
    image_urls_json TEXT
);

CREATE INDEX IF NOT EXISTS idx_ticket_entries_channel
    ON ticket_entries(channel_id, id);

CREATE TABLE IF NOT EXISTS mention_violations (
    guild_id INTEGER NOT NULL,
    user_id INTEGER NOT NULL,
    violations INTEGER NOT NULL DEFAULT 0,
    last_violation_time REAL NOT NULL DEFAULT 0.0,
    PRIMARY KEY (guild_id, user_id)
);

CREATE TABLE IF NOT EXISTS kv_store (
    key TEXT PRIMARY KEY,
    value_json TEXT NOT NULL,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS migrations_applied (
    migration_key TEXT PRIMARY KEY,
    applied_at REAL NOT NULL
);
"""


class BotStorage:
    """Надёжное локальное SQLite-хранилище бота с single-writer экзекутором."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self._lock = threading.RLock()
        self._conn: sqlite3.Connection | None = None
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="bot-sqlite")

    def _connect(self) -> sqlite3.Connection:
        if self._conn is not None:
            return self._conn
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(
            str(self.db_path),
            timeout=5.0,
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("PRAGMA busy_timeout=5000")
        conn.executescript(_DDL)
        current_ver = conn.execute("PRAGMA user_version").fetchone()[0]
        if current_ver < SCHEMA_VERSION:
            conn.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
        conn.commit()
        self._conn = conn
        return conn

    async def run_async(self, fn, *args, **kwargs):
        """Выполняет синхронную операцию БД в выделенном single-writer потоке."""
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._executor, lambda: fn(*args, **kwargs))

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                try:
                    self._conn.close()
                except Exception:
                    pass
                self._conn = None
        self._executor.shutdown(wait=False)

    # ── Резервное копирование ────────────────────────────────────────────────
    def create_backup(self, backup_path: str | Path | None = None) -> Path | None:
        """Безопасный онлайн-бэкап через SQLite Backup API (корректно при активном WAL)."""
        with self._lock:
            if not self.db_path.exists():
                return None
            target = Path(backup_path) if backup_path else self.db_path.with_suffix(".db.bak")
            try:
                src = self._connect()
                target.parent.mkdir(parents=True, exist_ok=True)
                with sqlite3.connect(str(target)) as dst:
                    src.backup(dst)
                return target
            except sqlite3.Error as exc:
                log_exception("Ошибка создания резервной копии SQLite", exc, path=str(target))
                return None

    # ── Состояние каналов и история ──────────────────────────────────────────
    def save_snapshot(
        self,
        channels: dict[int, dict],
        mention_escalations: dict[tuple[int, int], dict],
        processed_keep_limit: int = 200,
    ) -> None:
        """Атомарно сохраняет актуальные состояния каналов, обработанные ID и нарушения упоминаний."""
        now = time.time()
        with self._lock:
            conn = self._connect()
            with conn:
                existing_rows = conn.execute("SELECT channel_id FROM tickets").fetchall()
                existing_ids = {int(r["channel_id"]) for r in existing_rows}
                kept_ids: set[int] = set()

                for channel_id, data in channels.items():
                    kept_ids.add(int(channel_id))
                    facts = data.get("facts") if isinstance(data.get("facts"), dict) else {}
                    history = data.get("history") if isinstance(data.get("history"), list) else []
                    conn.execute(
                        """
                        INSERT INTO tickets (
                            channel_id, channel_name, ticket_status, human_mode, transfer_reason,
                            bot_disabled, disabled_by, disabled_at, ticket_opening_handled,
                            reminders_disabled, last_activity, last_message, last_message_time,
                            last_answer_time, last_staff_message_time, last_player_message_time,
                            last_reminder_time, reminder_count_today, reminder_day,
                            reminder_consecutive_count, collect_step_count, facts_json,
                            summary_draft, history_json
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(channel_id) DO UPDATE SET
                            channel_name=excluded.channel_name,
                            ticket_status=excluded.ticket_status,
                            human_mode=excluded.human_mode,
                            transfer_reason=excluded.transfer_reason,
                            bot_disabled=excluded.bot_disabled,
                            disabled_by=excluded.disabled_by,
                            disabled_at=excluded.disabled_at,
                            ticket_opening_handled=excluded.ticket_opening_handled,
                            reminders_disabled=excluded.reminders_disabled,
                            last_activity=excluded.last_activity,
                            last_message=excluded.last_message,
                            last_message_time=excluded.last_message_time,
                            last_answer_time=excluded.last_answer_time,
                            last_staff_message_time=excluded.last_staff_message_time,
                            last_player_message_time=excluded.last_player_message_time,
                            last_reminder_time=excluded.last_reminder_time,
                            reminder_count_today=excluded.reminder_count_today,
                            reminder_day=excluded.reminder_day,
                            reminder_consecutive_count=excluded.reminder_consecutive_count,
                            collect_step_count=excluded.collect_step_count,
                            facts_json=excluded.facts_json,
                            summary_draft=excluded.summary_draft,
                            history_json=excluded.history_json
                        """,
                        (
                            int(channel_id),
                            str(data.get("channel_name", "") or ""),
                            str(data.get("ticket_status", "AUTO_SUPPORT") or "AUTO_SUPPORT"),
                            int(bool(data.get("human_mode"))),
                            str(data.get("transfer_reason", "") or ""),
                            int(bool(data.get("bot_disabled"))),
                            data.get("disabled_by"),
                            data.get("disabled_at"),
                            int(bool(data.get("ticket_opening_handled"))),
                            int(bool(data.get("reminders_disabled"))),
                            float(data.get("last_activity", now) or now),
                            str(data.get("last_message", "") or ""),
                            float(data.get("last_message_time", 0.0) or 0.0),
                            float(data.get("last_answer_time", 0.0) or 0.0),
                            float(data.get("last_staff_message_time", 0.0) or 0.0),
                            float(data.get("last_player_message_time", 0.0) or 0.0),
                            float(data.get("last_reminder_time", 0.0) or 0.0),
                            int(data.get("reminder_count_today", 0) or 0),
                            str(data.get("reminder_day", "") or ""),
                            int(data.get("reminder_consecutive_count", 0) or 0),
                            int(data.get("collect_step_count", 0) or 0),
                            json.dumps(facts, ensure_ascii=False),
                            str(data.get("summary_draft", "") or ""),
                            json.dumps(history, ensure_ascii=False),
                        ),
                    )

                    proc_ids = sorted(
                        int(mid) for mid in (data.get("processed_message_ids") or ()) if isinstance(mid, int) or str(mid).isdigit()
                    )[-processed_keep_limit:]
                    if proc_ids:
                        conn.executemany(
                            "INSERT OR IGNORE INTO processed_messages(channel_id, message_id, created_at) VALUES (?, ?, ?)",
                            [(int(channel_id), mid, now) for mid in proc_ids],
                        )
                        if len(proc_ids) >= processed_keep_limit:
                            min_keep = proc_ids[0]
                            conn.execute(
                                "DELETE FROM processed_messages WHERE channel_id = ? AND message_id < ?",
                                (int(channel_id), min_keep),
                            )

                removed_ids = existing_ids - kept_ids
                for cid in removed_ids:
                    conn.execute("DELETE FROM tickets WHERE channel_id = ?", (cid,))
                    conn.execute("DELETE FROM processed_messages WHERE channel_id = ?", (cid,))

                conn.execute("DELETE FROM mention_violations")
                for (guild_id, user_id), esc in mention_escalations.items():
                    violations = int(esc.get("violations", 0) or 0)
                    if violations > 0:
                        conn.execute(
                            "INSERT INTO mention_violations(guild_id, user_id, violations, last_violation_time) VALUES (?, ?, ?, ?)",
                            (
                                int(guild_id),
                                int(user_id),
                                violations,
                                float(esc.get("last_violation_time", 0.0) or 0.0),
                            ),
                        )

    def load_snapshot(self) -> tuple[dict[int, dict], dict[tuple[int, int], dict]]:
        """Загружает все каналы, обработанные ID и нарушения упоминаний из SQLite."""
        with self._lock:
            conn = self._connect()
            channels: dict[int, dict] = {}
            rows = conn.execute("SELECT * FROM tickets").fetchall()
            proc_rows = conn.execute(
                "SELECT channel_id, message_id FROM processed_messages ORDER BY message_id ASC"
            ).fetchall()

            proc_by_channel: dict[int, list[int]] = {}
            for prow in proc_rows:
                proc_by_channel.setdefault(int(prow["channel_id"]), []).append(int(prow["message_id"]))

            for row in rows:
                cid = int(row["channel_id"])
                try:
                    facts = json.loads(row["facts_json"] or "{}")
                    if not isinstance(facts, dict):
                        facts = {}
                except json.JSONDecodeError:
                    facts = {}
                try:
                    history = json.loads(row["history_json"] or "[]")
                    if not isinstance(history, list):
                        history = []
                except json.JSONDecodeError:
                    history = []

                proc_list = proc_by_channel.get(cid, [])
                channels[cid] = {
                    "channel_name": row["channel_name"] or "",
                    "ticket_status": row["ticket_status"] or "AUTO_SUPPORT",
                    "human_mode": bool(row["human_mode"]),
                    "transfer_reason": row["transfer_reason"] or "",
                    "bot_disabled": bool(row["bot_disabled"]),
                    "disabled_by": row["disabled_by"],
                    "disabled_at": row["disabled_at"],
                    "ticket_opening_handled": bool(row["ticket_opening_handled"]),
                    "reminders_disabled": bool(row["reminders_disabled"]),
                    "last_activity": float(row["last_activity"] or 0.0),
                    "last_message": row["last_message"] or "",
                    "last_message_time": float(row["last_message_time"] or 0.0),
                    "last_answer_time": float(row["last_answer_time"] or 0.0),
                    "last_staff_message_time": float(row["last_staff_message_time"] or 0.0),
                    "last_player_message_time": float(row["last_player_message_time"] or 0.0),
                    "last_reminder_time": float(row["last_reminder_time"] or 0.0),
                    "reminder_count_today": int(row["reminder_count_today"] or 0),
                    "reminder_day": row["reminder_day"] or "",
                    "reminder_consecutive_count": int(row["reminder_consecutive_count"] or 0),
                    "collect_step_count": int(row["collect_step_count"] or 0),
                    "facts": facts,
                    "summary_draft": row["summary_draft"] or "",
                    "history": history,
                    "processed_message_ids": set(proc_list),
                    "last_processed_message_id": proc_list[-1] if proc_list else None,
                }

            escalations: dict[tuple[int, int], dict] = {}
            for erow in conn.execute("SELECT * FROM mention_violations").fetchall():
                escalations[(int(erow["guild_id"]), int(erow["user_id"]))] = {
                    "violations": int(erow["violations"] or 0),
                    "last_violation_time": float(erow["last_violation_time"] or 0.0),
                }

            return channels, escalations

    # ── Записи журнала тикетов ───────────────────────────────────────────────
    def enqueue_question(self, channel_id: int, message_id: int, part: dict) -> bool:
        with self._lock, self._connect() as conn:
            result = conn.execute(
                "INSERT OR IGNORE INTO pending_questions VALUES (?, ?, ?)",
                (message_id, channel_id, json.dumps(part, ensure_ascii=False)),
            )
            return result.rowcount == 1

    def pending_questions(self):
        with self._lock:
            rows = self._connect().execute(
                "SELECT channel_id, message_id, part_json FROM pending_questions ORDER BY message_id"
            ).fetchall()
        return [(row[0], row[1], json.loads(row[2])) for row in rows]

    def finish_questions(self, channel_id: int, message_ids=None) -> None:
        if message_ids is not None and not message_ids:
            return
        with self._lock, self._connect() as conn:
            if message_ids is None:
                conn.execute("DELETE FROM pending_questions WHERE channel_id = ?", (channel_id,))
            else:
                conn.executemany("DELETE FROM pending_questions WHERE channel_id = ? AND message_id = ?",
                                 [(channel_id, mid) for mid in message_ids])

    def append_ticket_entry(self, entry: dict) -> None:
        with self._lock:
            conn = self._connect()
            try:
                cid = int(entry.get("channel_id") or 0)
            except (TypeError, ValueError):
                cid = 0
            image_urls = entry.get("image_urls")
            with conn:
                conn.execute(
                    """
                    INSERT INTO ticket_entries (
                        channel_id, channel_name, timestamp, user_id, username,
                        message, bot_response, is_human_transfer, transfer_reason, image_urls_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        cid,
                        str(entry.get("channel_name") or ""),
                        str(entry.get("timestamp") or ""),
                        str(entry.get("user_id") or "0"),
                        str(entry.get("username") or ""),
                        str(entry.get("message") or ""),
                        entry.get("bot_response"),
                        int(bool(entry.get("is_human_transfer"))),
                        entry.get("transfer_reason"),
                        json.dumps(image_urls, ensure_ascii=False) if image_urls else None,
                    ),
                )

    def load_ticket_entries(self, channel_id: int) -> list[dict]:
        with self._lock:
            conn = self._connect()
            rows = conn.execute(
                "SELECT * FROM ticket_entries WHERE channel_id = ? ORDER BY id ASC",
                (int(channel_id),),
            ).fetchall()
            entries: list[dict] = []
            for row in rows:
                item: dict = {
                    "timestamp": row["timestamp"],
                    "channel_id": str(row["channel_id"]),
                    "channel_name": row["channel_name"],
                    "user_id": row["user_id"],
                    "username": row["username"],
                    "message": row["message"],
                    "bot_response": row["bot_response"],
                    "is_human_transfer": bool(row["is_human_transfer"]),
                }
                if row["transfer_reason"]:
                    item["transfer_reason"] = row["transfer_reason"]
                if row["image_urls_json"]:
                    try:
                        item["image_urls"] = json.loads(row["image_urls_json"])
                    except json.JSONDecodeError:
                        pass
                entries.append(item)
            return entries

    def delete_ticket_entries(self, channel_id: int) -> None:
        with self._lock:
            conn = self._connect()
            with conn:
                conn.execute("DELETE FROM ticket_entries WHERE channel_id = ?", (int(channel_id),))

    # ── KV-хранилище (метрики токенов и служебные данные) ────────────────────
    def get_kv(self, key: str) -> dict | None:
        with self._lock:
            conn = self._connect()
            row = conn.execute("SELECT value_json FROM kv_store WHERE key = ?", (key,)).fetchone()
            if row is None:
                return None
            try:
                val = json.loads(row["value_json"])
                return val if isinstance(val, dict) else None
            except json.JSONDecodeError:
                return None

    def set_kv(self, key: str, value: dict) -> None:
        with self._lock:
            conn = self._connect()
            with conn:
                conn.execute(
                    """
                    INSERT INTO kv_store(key, value_json, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(key) DO UPDATE SET
                        value_json=excluded.value_json,
                        updated_at=excluded.updated_at
                    """,
                    (key, json.dumps(value, ensure_ascii=False), time.time()),
                )

    # ── Идемпотентная миграция со старых JSON-файлов ─────────────────────────
    def _is_migrated(self, conn: sqlite3.Connection, key: str) -> bool:
        return conn.execute(
            "SELECT 1 FROM migrations_applied WHERE migration_key = ?", (key,)
        ).fetchone() is not None

    def _mark_migrated(self, conn: sqlite3.Connection, key: str) -> None:
        conn.execute(
            "INSERT OR IGNORE INTO migrations_applied(migration_key, applied_at) VALUES (?, ?)",
            (key, time.time()),
        )

    @staticmethod
    def _safe_backup_json(path: Path) -> None:
        bak = path.with_suffix(path.suffix + ".bak")
        if not bak.exists():
            try:
                shutil.copy2(path, bak)
            except OSError:
                pass

    def migrate_legacy_state_and_logs(
        self,
        state_json_path: str | Path | None = None,
        active_logs_dir: str | Path | None = None,
        max_history_turns: int = 6,
    ) -> int:
        """Однократно и идемпотентно переносит conversation_state.json и logs/active/ticket-*.json."""
        migrated_channels = 0
        with self._lock:
            conn = self._connect()

            # 1. Миграция conversation_state.json
            if state_json_path:
                spath = Path(state_json_path)
                mkey = f"state_json:{spath.resolve()}"
                if spath.exists() and not self._is_migrated(conn, mkey):
                    try:
                        raw = json.loads(spath.read_text(encoding="utf-8"))
                    except (OSError, json.JSONDecodeError) as exc:
                        log_exception("Не удалось прочитать состояние тикетов", exc, file=str(spath))
                        raw = None

                    if isinstance(raw, dict):
                        self._safe_backup_json(spath)
                        channels_data = raw.get("channels", raw) if isinstance(raw.get("channels", raw), dict) else {}
                        escalations_data = raw.get("mention_escalations", {}) if isinstance(raw.get("mention_escalations"), dict) else {}
                        now = time.time()
                        with conn:
                            for raw_cid, cdata in channels_data.items():
                                if not isinstance(cdata, dict):
                                    continue
                                try:
                                    cid = int(raw_cid)
                                except (TypeError, ValueError):
                                    continue
                                last_act = float(cdata.get("last_activity", now) or now)
                                last_rem = float(cdata.get("last_reminder_time", 0.0) or 0.0)
                                rem_today = int(cdata.get("reminder_count_today", 0) or 0)
                                if "reminder_consecutive_count" in cdata:
                                    rem_consec = int(cdata.get("reminder_consecutive_count", 0) or 0)
                                elif last_rem > 0:
                                    rem_consec = max(rem_today, 1)
                                else:
                                    rem_consec = 0

                                conn.execute(
                                    """
                                    INSERT OR IGNORE INTO tickets (
                                        channel_id, ticket_status, human_mode, bot_disabled,
                                        disabled_by, disabled_at, ticket_opening_handled,
                                        reminders_disabled, last_activity, last_staff_message_time,
                                        last_player_message_time, last_reminder_time,
                                        reminder_count_today, reminder_day, reminder_consecutive_count
                                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                                    """,
                                    (
                                        cid,
                                        "HUMAN_MODE" if cdata.get("human_mode") else "AUTO_SUPPORT",
                                        int(bool(cdata.get("human_mode"))),
                                        int(bool(cdata.get("bot_disabled"))),
                                        cdata.get("disabled_by"),
                                        cdata.get("disabled_at"),
                                        int(bool(cdata.get("ticket_opening_handled"))),
                                        int(bool(cdata.get("reminders_disabled"))),
                                        last_act,
                                        float(cdata.get("last_staff_message_time", 0.0) or 0.0),
                                        float(cdata.get("last_player_message_time", 0.0) or 0.0),
                                        last_rem,
                                        rem_today,
                                        str(cdata.get("reminder_day", "") or ""),
                                        rem_consec,
                                    ),
                                )
                                last_mid = cdata.get("last_processed_message_id")
                                if last_mid is not None:
                                    try:
                                        conn.execute(
                                            "INSERT OR IGNORE INTO processed_messages(channel_id, message_id, created_at) VALUES (?, ?, ?)",
                                            (cid, int(last_mid), now),
                                        )
                                    except (TypeError, ValueError):
                                        pass
                                migrated_channels += 1

                            for raw_key, edata in escalations_data.items():
                                if not isinstance(edata, dict):
                                    continue
                                try:
                                    g_str, u_str = str(raw_key).split(":")
                                    conn.execute(
                                        "INSERT OR IGNORE INTO mention_violations(guild_id, user_id, violations, last_violation_time) VALUES (?, ?, ?, ?)",
                                        (
                                            int(g_str),
                                            int(u_str),
                                            int(edata.get("violations", 0) or 0),
                                            float(edata.get("last_violation_time", 0.0) or 0.0),
                                        ),
                                    )
                                except (TypeError, ValueError):
                                    continue

                            self._mark_migrated(conn, mkey)
                        logger.info("SQLite миграция: перенесено %s состояний из %s", migrated_channels, spath.name)

            # 2. Миграция активных журналов переписки logs/active/ticket-*.json
            if active_logs_dir:
                adir = Path(active_logs_dir)
                if adir.is_dir():
                    for log_file in sorted(adir.glob("ticket-*.json")):
                        lkey = f"ticket_log:{log_file.resolve()}"
                        if self._is_migrated(conn, lkey):
                            continue
                        try:
                            entries = json.loads(log_file.read_text(encoding="utf-8"))
                        except (OSError, json.JSONDecodeError):
                            continue
                        if not isinstance(entries, list) or not entries:
                            continue

                        stem_id = log_file.stem.replace("ticket-", "")
                        try:
                            cid = int(stem_id)
                        except ValueError:
                            continue

                        reconstructed_history: list[dict] = []
                        channel_name = ""
                        saw_transfer = False
                        transfer_reason = ""
                        for entry in entries:
                            if not isinstance(entry, dict):
                                continue
                            if entry.get("channel_name") and entry.get("channel_name") != "unknown":
                                channel_name = str(entry["channel_name"])
                            if entry.get("is_human_transfer"):
                                saw_transfer = True
                                transfer_reason = str(entry.get("transfer_reason") or transfer_reason)
                            if entry.get("bot_response"):
                                msg_text = str(entry.get("message") or "")
                                is_sys = "создал новый тикет" in msg_text.lower()
                                label = "Система" if is_sys else "Пользователь"
                                reconstructed_history.append({"role": "user", "content": f"[{label}] {msg_text}"})
                                reconstructed_history.append({"role": "assistant", "content": str(entry["bot_response"])})

                        limit = max(max_history_turns, 1) * 2
                        reconstructed_history = reconstructed_history[-limit:]

                        with conn:
                            existing_count = conn.execute(
                                "SELECT COUNT(*) FROM ticket_entries WHERE channel_id = ?", (cid,)
                            ).fetchone()[0]
                            if existing_count == 0:
                                for entry in entries:
                                    if not isinstance(entry, dict):
                                        continue
                                    imgs = entry.get("image_urls")
                                    conn.execute(
                                        """
                                        INSERT INTO ticket_entries (
                                            channel_id, channel_name, timestamp, user_id, username,
                                            message, bot_response, is_human_transfer, transfer_reason, image_urls_json
                                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                                        """,
                                        (
                                            cid,
                                            str(entry.get("channel_name") or channel_name),
                                            str(entry.get("timestamp") or ""),
                                            str(entry.get("user_id") or "0"),
                                            str(entry.get("username") or ""),
                                            str(entry.get("message") or ""),
                                            entry.get("bot_response"),
                                            int(bool(entry.get("is_human_transfer"))),
                                            entry.get("transfer_reason"),
                                            json.dumps(imgs, ensure_ascii=False) if imgs else None,
                                        ),
                                    )

                            t_row = conn.execute(
                                "SELECT history_json, channel_name, human_mode FROM tickets WHERE channel_id = ?",
                                (cid,),
                            ).fetchone()
                            if t_row is None:
                                conn.execute(
                                    """
                                    INSERT INTO tickets (
                                        channel_id, channel_name, ticket_status, human_mode,
                                        transfer_reason, ticket_opening_handled, last_activity, history_json
                                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                                    """,
                                    (
                                        cid,
                                        channel_name,
                                        "HUMAN_MODE" if saw_transfer else "AUTO_SUPPORT",
                                        int(saw_transfer),
                                        transfer_reason,
                                        1,
                                        time.time(),
                                        json.dumps(reconstructed_history, ensure_ascii=False),
                                    ),
                                )
                            else:
                                cur_hist = json.loads(t_row["history_json"] or "[]")
                                if not cur_hist and reconstructed_history:
                                    conn.execute(
                                        "UPDATE tickets SET history_json = ?, channel_name = COALESCE(NULLIF(channel_name, ''), ?) WHERE channel_id = ?",
                                        (json.dumps(reconstructed_history, ensure_ascii=False), channel_name, cid),
                                    )

                            self._mark_migrated(conn, lkey)

        return migrated_channels

    def migrate_legacy_metrics(self, metrics_json_path: str | Path) -> dict | None:
        """Однократно переносит старый data/metrics.json в kv_store SQLite."""
        mpath = Path(metrics_json_path)
        with self._lock:
            conn = self._connect()
            mkey = f"metrics_json:{mpath.resolve()}"
            if not mpath.exists() or self._is_migrated(conn, mkey):
                return self.get_kv("token_metrics")

            try:
                loaded = json.loads(mpath.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                log_exception("Не удалось прочитать старые метрики для миграции", exc, file=str(mpath))
                return self.get_kv("token_metrics")

            if isinstance(loaded, dict):
                self._safe_backup_json(mpath)
                with conn:
                    if self.get_kv("token_metrics") is None:
                        conn.execute(
                            "INSERT INTO kv_store(key, value_json, updated_at) VALUES (?, ?, ?)",
                            ("token_metrics", json.dumps(loaded, ensure_ascii=False), time.time()),
                        )
                    self._mark_migrated(conn, mkey)
                logger.info("SQLite миграция: перенесена статистика токенов из %s", mpath.name)
            return self.get_kv("token_metrics")


_storages_lock = threading.Lock()
_storages_by_path: dict[Path, BotStorage] = {}


def get_storage(db_path: str | Path | None = None) -> BotStorage:
    """Возвращает синглтон BotStorage для указанного пути к базе."""
    if db_path is None:
        from bot import settings
        resolved = Path(getattr(settings, "SQLITE_DB_PATH", Path(settings.DATA_DIR) / "bot.db")).resolve()
    else:
        resolved = Path(db_path).resolve()

    with _storages_lock:
        inst = _storages_by_path.get(resolved)
        if inst is None:
            inst = BotStorage(resolved)
            _storages_by_path[resolved] = inst
        return inst
