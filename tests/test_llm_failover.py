"""Проверка переключения OpenRouter -> резервный провайдер без реальных API-запросов."""

from bot.llm import LlmProvider, ModelRegistry, SupportAgent


class FakeIndex:
    def search(self, query, top_k=None):
        return "Контекст"


class FakeCompletions:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = []

    def create(self, model, messages, **kwargs):
        self.calls.append({"model": model, "messages": messages, **kwargs})
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome

        choice = type(
            "Choice",
            (), {"message": type("Message", (), {"content": outcome})(), "finish_reason": "stop"},
        )()
        return type("Response", (), {"choices": [choice]})()


class FakeClient:
    def __init__(self, outcomes):
        self.chat = type("Chat", (), {"completions": FakeCompletions(outcomes)})()


def make_agent(primary_outcomes, fallback_outcomes):
    primary = FakeClient(primary_outcomes)
    fallback = FakeClient(fallback_outcomes)
    providers = [
        LlmProvider("openrouter", primary, ModelRegistry("primary-model")),
        LlmProvider("fallback", fallback, ModelRegistry("fallback-model")),
    ]
    return SupportAgent(providers, FakeIndex()), primary, fallback


def test_primary_success_does_not_call_fallback():
    agent, primary, fallback = make_agent(["Основной ответ"], ["Резервный ответ"])

    assert agent.generate_answer("вопрос") == "Основной ответ"
    assert len(primary.chat.completions.calls) == 1
    assert fallback.chat.completions.calls == []


def test_fallback_reuses_request_with_its_own_model():
    agent, primary, fallback = make_agent([TimeoutError("timeout")], ["Резервный ответ"])

    assert agent.generate_answer("вопрос") == "Резервный ответ"
    assert primary.chat.completions.calls[0]["model"] == "primary-model"
    assert fallback.chat.completions.calls[0]["model"] == "fallback-model"
    assert fallback.chat.completions.calls[0]["messages"] == primary.chat.completions.calls[0]["messages"]


def test_fallback_is_used_for_any_primary_error():
    agent, _, fallback = make_agent([ValueError("bad request")], ["Резервный ответ"])

    assert agent.generate_answer("вопрос") == "Резервный ответ"
    assert len(fallback.chat.completions.calls) == 1


def test_reminder_and_summary_use_fallback():
    reminder_agent, _, reminder_fallback = make_agent([RuntimeError("down")], ["Напоминание"])
    summary_agent, _, summary_fallback = make_agent([RuntimeError("down")], ["Сводка"])

    assert reminder_agent.compose_reminder("история") == "Напоминание"
    assert summary_agent.summarize_ticket("история") == "Сводка"
    assert len(reminder_fallback.chat.completions.calls) == 1
    assert len(summary_fallback.chat.completions.calls) == 1


def test_fatal_error_instantly_trips_circuit_breaker():
    # 403 Forbidden / Access denied мгновенно отключает primary провайдер
    agent, primary, fallback = make_agent(
        [Exception("403 Forbidden: Access denied by security policy"), "Не должно вызваться"],
        ["Резервный 1", "Резервный 2"],
    )

    # 1-й вызов: primary падает с 403, срабатывает мгновенный Circuit Breaker, fallback отвечает
    ans1 = agent.generate_answer("вопрос 1")
    assert ans1 == "Резервный 1"
    assert len(primary.chat.completions.calls) == 1

    # 2-й вызов: primary должен быть пропущен сразу, запрос идет сразу в fallback
    ans2 = agent.generate_answer("вопрос 2")
    assert ans2 == "Резервный 2"
    # Количество вызовов primary не увеличилось, т.к. он в кулдауне
    assert len(primary.chat.completions.calls) == 1
    assert len(fallback.chat.completions.calls) == 2


def test_all_providers_in_circuit_breaker_returns_clean_error_not_assertion():
    """Если все провайдеры в Circuit Breaker, бот не должен падать с AssertionError."""
    import time
    from bot.llm import ERROR_RATE_LIMIT

    agent, _, _ = make_agent(["ok"], ["ok"])
    for p in agent._providers:
        p.circuit_open_until = time.time() + 600

    ans = agent.generate_answer("вопрос")
    assert ans == ERROR_RATE_LIMIT


def test_empty_response_is_retryable_and_does_not_instantly_trip_circuit():
    """Пустой ответ reasoning-модели должен повторяться, а не сразу отключать провайдер на 600с."""
    agent, primary, fallback = make_agent(["", "Успешный повтор"], ["Резерв"])

    ans = agent.generate_answer("вопрос")
    assert ans == "Успешный повтор"
    assert len(primary.chat.completions.calls) == 2
    assert len(fallback.chat.completions.calls) == 0
