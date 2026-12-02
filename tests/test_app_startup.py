"""Проверки сохранности тикетов при запуске и остановке бота."""

import sqlite3
import time
from unittest.mock import AsyncMock, MagicMock, Mock

import pytest

from bot import app, settings
from bot.state import ConversationStore
from bot.storage import get_storage


@pytest.fixture
def saved_ticket(tmp_path, monkeypatch):
    db_path = tmp_path / "bot.db"
    monkeypatch.setattr(settings, "STATE_SNAPSHOT_FILE", str(tmp_path / "legacy.json"))
    monkeypatch.setattr(settings, "STATE_TTL_SECONDS", 60)
    original = ConversationStore(db_path)
    ticket = original.get_or_create(42)
    ticket["human_mode"] = True
    ticket["last_activity"] = time.time() - 86400
    original.append_turn(ticket, "Вопрос", "Ответ", author_is_bot=False)
    original.remember_processed(ticket, 123)
    original.record_mention_violation(1, 2)
    original.save(force=True)

    monkeypatch.setattr(app, "store", ConversationStore(db_path))
    monkeypatch.setattr(app, "_install_shutdown_handlers", lambda bot: None)
    return get_storage(db_path)


def test_build_failure_preserves_snapshot(saved_ticket, monkeypatch):
    before = saved_ticket.load_snapshot()
    monkeypatch.setattr(app, "build_application", Mock(side_effect=RuntimeError("build failed")))
    with pytest.raises(RuntimeError, match="build failed"):
        app.run()
    assert saved_ticket.load_snapshot() == before


def test_login_failure_preserves_old_open_ticket(saved_ticket, monkeypatch):
    before = saved_ticket.load_snapshot()
    bot = MagicMock()
    bot.start = AsyncMock(side_effect=RuntimeError("login failed"))
    monkeypatch.setattr(app, "build_application", lambda: bot)
    with pytest.raises(RuntimeError, match="login failed"):
        app.run()
    bot.start.assert_awaited_once()
    assert saved_ticket.load_snapshot() == before


def test_unreadable_snapshot_stops_before_discord(saved_ticket, monkeypatch):
    bot = MagicMock()
    bot.start = AsyncMock()
    monkeypatch.setattr(app, "build_application", lambda: bot)
    monkeypatch.setattr(saved_ticket, "load_snapshot", Mock(side_effect=sqlite3.OperationalError("read failed")))
    write = Mock(wraps=saved_ticket.save_snapshot)
    monkeypatch.setattr(saved_ticket, "save_snapshot", write)
    with pytest.raises(sqlite3.OperationalError, match="read failed"):
        app.run()
    bot.start.assert_not_awaited()
    write.assert_not_called()


def test_shutdown_saves_changes_after_restore(saved_ticket, monkeypatch):
    async def start(token):
        state = app.store.get(42)
        assert state["human_mode"]
        state["bot_disabled"] = True

    bot = MagicMock()
    bot.start = start
    monkeypatch.setattr(app, "build_application", lambda: bot)
    app.run()
    channels, _ = saved_ticket.load_snapshot()
    assert channels[42]["bot_disabled"]
