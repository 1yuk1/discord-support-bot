import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

from bot import handlers, policy, settings, ticket_logs
from bot.state import ConversationStore


def test_undelivered_reply_does_not_change_history(tmp_path, monkeypatch):
    store = ConversationStore(tmp_path / "bot.db")
    channel = SimpleNamespace(id=12)
    state = store.get_or_create(channel.id)
    agent = SimpleNamespace(agenerate_answer=AsyncMock(return_value=("Ответ", [])))
    router = handlers.MessageRouter(SimpleNamespace(), agent)
    monkeypatch.setattr(handlers, "store", store)
    monkeypatch.setattr(settings, "RATE_LIMIT_ENABLED", False)
    monkeypatch.setattr(handlers, "safe_send", AsyncMock(return_value=None))
    monkeypatch.setattr(ticket_logs, "append_entry", lambda *a, **k: None)
    asyncio.run(router.run_ai_reply(channel, state, "Где мой заказ?", [], False))
    assert not state["history"] and not state["last_answer_time"]
    agent.agenerate_answer.assert_awaited_once()


def test_buffer_is_restored_and_acknowledged_after_delivery(tmp_path, monkeypatch):
    path = tmp_path / "bot.db"
    first = ConversationStore(path)
    part = {"text": "Когда откроется сервер?", "image_urls": [], "author_is_bot": False}
    assert first.storage.enqueue_question(12, 123, part)
    channel = SimpleNamespace(id=12)
    restored = ConversationStore(path)
    monkeypatch.setattr(handlers, "store", restored)
    monkeypatch.setattr(handlers, "safe_send", AsyncMock(return_value=object()))
    monkeypatch.setattr(ticket_logs, "append_entry", lambda *a, **k: None)
    monkeypatch.setattr(settings, "MESSAGE_DEBOUNCE_SECONDS", 0)
    monkeypatch.setattr(settings, "RATE_LIMIT_ENABLED", False)
    agent = SimpleNamespace(agenerate_answer=AsyncMock(return_value=("Ответ", [])))
    router = handlers.MessageRouter(SimpleNamespace(get_channel=lambda _: channel), agent)
    async def restart():
        router.restore_pending()
        await restored.get(12)["debounce_task"]
    asyncio.run(restart())
    assert restored.storage.pending_questions() == []
    assert restored.get(12)["history"][-1]["content"] == "Ответ"


def test_structured_reply_rejects_truncation_and_string_flags():
    assert not policy.parse_agent_response('{"reply": "unfinished').reply
    result = policy.parse_agent_response('{"reply":"Уточните ник","needs_human":"false","ready_for_staff":"false"}')
    assert not result.needs_human and not result.ready_for_staff
