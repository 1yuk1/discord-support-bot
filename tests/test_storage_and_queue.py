"""Тесты SQLite-хранилища, миграции JSON, очереди досылов канала и тихой паузы при ответе стаффа."""

import asyncio
import json
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from bot import settings, ticket_logs
from bot.filters import extract_ticket_problem_text, is_ticket_system_ignore
from bot.handlers import MessageRouter
from bot.state import ConversationStore, store
from bot.storage import BotStorage

TICKET_CATEGORY = 111


class FakeTyping:
    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False


class FakeChannel:
    def __init__(self, channel_id=9100, category_id=TICKET_CATEGORY, name="quest-19000"):
        self.id = channel_id
        self.category_id = category_id
        self.name = name
        self.sent: list[str] = []

    async def send(self, content):
        self.sent.append(content)
        return SimpleNamespace(id=len(self.sent))

    def typing(self):
        return FakeTyping()


class FakeAuthor:
    def __init__(self, author_id=50, is_bot=False, roles=()):
        self.id = author_id
        self.bot = is_bot
        self.roles = [SimpleNamespace(id=r) for r in roles]

    def __str__(self):
        return f"user-{self.id}"


class FakeMessage:
    _seq = 50000

    def __init__(self, content="", channel=None, author=None, attachments=()):
        FakeMessage._seq += 1
        self.id = FakeMessage._seq
        self.content = content
        self.channel = channel or FakeChannel()
        self.author = author or FakeAuthor()
        self.attachments = list(attachments)
        self.embeds = []
        self.mentions = []
        self.role_mentions = []
        self.guild = SimpleNamespace(id=1, get_member=lambda _: None)


class FakeBot:
    def __init__(self):
        self.user = SimpleNamespace(id=999, __str__=lambda self: "bot")

    async def process_commands(self, message):
        pass


# ── 1. SQLite: выживание истории, фактов и processed_message_ids ─────────────
def test_history_facts_and_processed_ids_survive_restart(tmp_path, monkeypatch):
    db_path = tmp_path / "bot.db"
    monkeypatch.setattr(settings, "STATE_SNAPSHOT_FILE", str(tmp_path / "none.json"))

    s1 = ConversationStore(db_path=db_path)
    st = s1.get_or_create(77701)
    st["channel_name"] = "donate-18797"
    s1.append_turn(st, "Где оплата картой?", "Через Boosty.", author_is_bot=False)
    s1.update_facts(st, {"nickname": "Ar1ma", "mode": "lite 1"}, source="ticket_header")
    # Пользовательское предположение не должно затереть факт из шапки анкеты
    s1.update_facts(st, {"nickname": "WrongGuess"}, source="llm_extracted")
    for mid in (1001, 1002, 1003):
        s1.remember_processed(st, mid)
    s1.mark_dirty()
    s1.save()

    s2 = ConversationStore(db_path=db_path)
    s2.load()
    restored = s2.get(77701)
    assert restored is not None
    assert len(restored["history"]) == 2
    assert "Boosty" in restored["history"][1]["content"]
    assert s2.flat_facts(restored)["nickname"] == "Ar1ma"
    assert s2.flat_facts(restored)["mode"] == "lite 1"
    assert {1001, 1002, 1003}.issubset(restored["processed_message_ids"])


def test_open_discord_channel_does_not_expire_by_ttl(tmp_path, monkeypatch):
    db_path = tmp_path / "bot.db"
    monkeypatch.setattr(settings, "STATE_SNAPSHOT_FILE", str(tmp_path / "none.json"))
    monkeypatch.setattr(settings, "STATE_TTL_SECONDS", 3600)

    s1 = ConversationStore(db_path=db_path)
    open_ch = s1.get_or_create(1111)
    open_ch["human_mode"] = True
    open_ch["last_activity"] = time.time() - 30 * 86400  # 30 дней назад!

    closed_ch = s1.get_or_create(2222)
    closed_ch["human_mode"] = True
    closed_ch["last_activity"] = time.time() - 30 * 86400
    s1.mark_dirty()
    s1.save()

    s2 = ConversationStore(db_path=db_path)
    s2.load(active_channel_ids={1111})
    assert s2.get(1111) is not None
    assert s2.get(1111)["human_mode"] is True
    assert s2.get(2222) is None


# ── 2. Идемпотентная миграция со старых JSON (state + active logs + metrics) ─
def test_idempotent_legacy_json_migration_and_backup(tmp_path):
    state_json = tmp_path / "conversation_state.json"
    active_dir = tmp_path / "active"
    active_dir.mkdir()
    metrics_json = tmp_path / "metrics.json"
    db_path = tmp_path / "bot.db"

    state_json.write_text(
        json.dumps({
            "channels": {
                "55501": {
                    "human_mode": True,
                    "bot_disabled": False,
                    "ticket_opening_handled": True,
                    "last_activity": time.time(),
                    "last_processed_message_id": 987654,
                    "reminder_count_today": 2,
                    "last_reminder_time": time.time() - 100,
                }
            },
            "mention_escalations": {
                "100:200": {"violations": 2, "last_violation_time": time.time()}
            },
        }),
        encoding="utf-8",
    )

    (active_dir / "ticket-55501.json").write_text(
        json.dumps([
            {
                "timestamp": "2026-11-29T12:00:00",
                "channel_id": "55501",
                "channel_name": "donate-18900",
                "user_id": "0",
                "username": "user",
                "message": "Как оплатить через бусти?",
                "bot_response": "Перейдите на Boosty и нажмите Send tip.",
                "is_human_transfer": False,
            }
        ]),
        encoding="utf-8",
    )

    metrics_json.write_text(
        json.dumps({"total_requests": 17, "total_tokens": 4200}),
        encoding="utf-8",
    )

    storage = BotStorage(db_path)
    storage.migrate_legacy_state_and_logs(state_json, active_dir, max_history_turns=6)
    # Повторный запуск мигратора не должен дублировать записи!
    storage.migrate_legacy_state_and_logs(state_json, active_dir, max_history_turns=6)

    assert state_json.with_suffix(".json.bak").exists()
    channels, escalations = storage.load_snapshot()
    assert 55501 in channels
    assert channels[55501]["human_mode"] is True
    assert channels[55501]["channel_name"] == "donate-18900"
    assert len(channels[55501]["history"]) == 2
    assert 987654 in channels[55501]["processed_message_ids"]
    assert escalations[(100, 200)]["violations"] == 2
    assert len(storage.load_ticket_entries(55501)) == 1

    migrated_metrics = storage.migrate_legacy_metrics(metrics_json)
    assert metrics_json.with_suffix(".json.bak").exists()
    assert migrated_metrics["total_requests"] == 17
    assert migrated_metrics["total_tokens"] == 4200


# ── 3. Тихая уступка канала живому сотруднику (staff_replied) ─────────────────
def test_staff_reply_silently_pauses_bot_until_resumed(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "TICKET_CATEGORY_IDS", [TICKET_CATEGORY])
    monkeypatch.setattr(settings, "IGNORED_ROLE_IDS", [777])
    monkeypatch.setattr(settings, "MESSAGE_DEBOUNCE_SECONDS", 0)
    monkeypatch.setattr(settings, "RATE_LIMIT_ENABLED", False)
    monkeypatch.setattr(settings, "LOG_ACTIVE_DIR", str(tmp_path / "active"))
    monkeypatch.setattr(settings, "STATE_SNAPSHOT_FILE", str(tmp_path / "state.json"))
    ticket_logs.ensure_directories()
    store._channels.clear()

    agent = SimpleNamespace(
        generate_answer=lambda text, h=None, i=None: "Ответ бота",
        summarize_ticket=lambda t: "сводка",
    )
    router = MessageRouter(FakeBot(), agent)
    channel = FakeChannel(channel_id=8801)

    # 1. Игрок задаёт первый вопрос — бот отвечает
    asyncio.run(router.handle_message(FakeMessage("как приватить территорию?", channel=channel)))
    assert len(channel.sent) == 1

    # 2. В канал отвечает живой хелпер (роль 777) — бот молчит и встаёт на паузу
    staff_msg = FakeMessage(
        "Привет, сейчас помогу тебе с приватом на месте!",
        channel=channel,
        author=FakeAuthor(author_id=700, roles=[777]),
    )
    asyncio.run(router.handle_message(staff_msg))
    assert len(channel.sent) == 1
    st = store.get(channel.id)
    assert st["human_mode"] is True
    assert st["transfer_reason"] == "staff_replied"

    # 3. Игрок отвечает хелперу — бот НЕ перебивает диалог
    asyncio.run(router.handle_message(FakeMessage("жду на спавне 2 лайта", channel=channel)))
    assert len(channel.sent) == 1


# ── 4. Очередь досылов при занятом AI и отмена на «Спасибо» ───────────────────
def test_followup_messages_during_ai_generation_are_queued_not_dropped(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "TICKET_CATEGORY_IDS", [TICKET_CATEGORY])
    monkeypatch.setattr(settings, "IGNORED_ROLE_IDS", [])
    monkeypatch.setattr(settings, "MESSAGE_DEBOUNCE_SECONDS", 0)
    monkeypatch.setattr(settings, "RATE_LIMIT_ENABLED", False)
    monkeypatch.setattr(settings, "LOG_ACTIVE_DIR", str(tmp_path / "active"))
    monkeypatch.setattr(settings, "STATE_SNAPSHOT_FILE", str(tmp_path / "state.json"))
    ticket_logs.ensure_directories()
    store._channels.clear()

    calls: list[tuple[str, int]] = []
    first_started = asyncio.Event()
    allow_finish = asyncio.Event()

    async def slow_async_generate(text, history=None, image_urls=None):
        calls.append((text, len(history or [])))
        if len(calls) == 1:
            first_started.set()
            await allow_finish.wait()
            return "Укажите ваш игровой ник."
        return f"Принято, проверим ник: {text}"

    agent = SimpleNamespace(generate_answer=slow_async_generate, summarize_ticket=lambda t: "")
    router = MessageRouter(FakeBot(), agent)
    channel = FakeChannel(channel_id=8802)

    async def scenario():
        t1 = asyncio.create_task(
            router.handle_message(FakeMessage("не пришёл донат", channel=channel))
        )
        await first_started.wait()
        # Пока AI отвечает на 1-е сообщение, игрок досылает ник — он НЕ должен потеряться!
        await router.handle_message(FakeMessage("мой ник Ar1ma", channel=channel))
        allow_finish.set()
        await t1

    asyncio.run(scenario())
    assert len(calls) == 2
    assert calls[0] == ("не пришёл донат", 0)
    assert calls[1] == ("мой ник Ar1ma", 2)  # Вторая генерация видит историю первого хода!
    assert len(channel.sent) == 2


def test_thanks_preserves_pending_question(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "TICKET_CATEGORY_IDS", [TICKET_CATEGORY])
    monkeypatch.setattr(settings, "IGNORED_ROLE_IDS", [])
    monkeypatch.setattr(settings, "MESSAGE_DEBOUNCE_SECONDS", 0.3)
    monkeypatch.setattr(settings, "RATE_LIMIT_ENABLED", False)
    monkeypatch.setattr(settings, "LOG_ACTIVE_DIR", str(tmp_path / "active"))
    monkeypatch.setattr(settings, "STATE_SNAPSHOT_FILE", str(tmp_path / "state.json"))
    ticket_logs.ensure_directories()
    store._channels.clear()

    agent = SimpleNamespace(generate_answer=lambda *a, **kw: "Лишний ответ", summarize_ticket=lambda t: "")
    router = MessageRouter(FakeBot(), agent)
    channel = FakeChannel(channel_id=8803)

    async def scenario():
        await router.handle_message(FakeMessage("Как получить заказ?", channel=channel))
        await asyncio.sleep(0.05)
        await router.handle_message(FakeMessage("Спасибо", channel=channel))
        await asyncio.sleep(0.35)

    asyncio.run(scenario())
    assert len(channel.sent) == 1


# ── 5. Фикс шаблонов Sinus Tikets и безопасный импорт settings ────────────────
def test_donate_ticket_with_opishite_vashu_problemu_is_not_ignored():
    real_donate_opening = (
        ", создал новый тикет\n"
        "Привет, чтобы задонатить на наш сервер из другой страны используй сервис - https://boosty.to/ingrog.\n"
        "Если твой платёж не проходит даже через бусти, напиши в данный тикет\n"
        "Ваш игровой никнейм Ar1ma\n"
        "Опишите вашу проблему Где покупки картами visa/mastercard на сайте ?"
    )
    assert not is_ticket_system_ignore(real_donate_opening)


def test_quest_form_placeholder_stripped_cleanly():
    raw = (
        ", создал новый тикет Привет, ожидай ответа от администрации. "
        "Ваш никнейм yakurazu Что случилось? *Приложите фото\\видео позже "
        "ЖАЛОБЫ НА ИГРОКОВ И ОБЖАЛОВАНИЕ БАНОВ ПИШУТСЯ В ДРУГУЮ КАТЕГОРИЮ "
        "как получить медийку?"
    )
    cleaned = extract_ticket_problem_text(raw)
    assert "жалобы" not in cleaned.lower()
    assert "обжалование" not in cleaned.lower()
    assert "как получить медийку" in cleaned.lower()


def test_settings_import_without_file_does_not_sys_exit(tmp_path):
    """Импорт пакета в пустом каталоге без settings.toml не должен валить процесс."""
    code = (
        "import os; "
        f"os.environ['APP_BASE_DIR'] = {str(tmp_path)!r}; "
        "import bot.settings as s; "
        "assert s.DISCORD_TOKEN == ''"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(Path(__file__).resolve().parent.parent),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
