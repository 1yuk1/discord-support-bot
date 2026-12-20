"""Тесты клиента внутреннего Integration API и его связки с Policy Layer."""

import asyncio
from types import SimpleNamespace

import pytest

from bot import policy, settings
from bot.server_api import ServerApiClient, _extract_purchase_criteria, match_product_id


class _FakeResponse:
    def __init__(self, status_code: int, payload=None):
        self.status_code = status_code
        self._payload = payload

    def json(self):
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload


def _enable_api(monkeypatch):
    monkeypatch.setattr(settings, "SERVER_API_ENABLED", True)
    monkeypatch.setattr(settings, "SERVER_API_URL", "https://api.example.test/v1")
    monkeypatch.setattr(settings, "SERVER_API_KEY", "test-integration-key")
    monkeypatch.setattr(settings, "SERVER_API_USE_PROXY", False)
    monkeypatch.setattr(settings, "SERVER_API_TIMEOUT_SECONDS", 15.0)


def test_extract_purchase_criteria_and_catalog_matching():
    c1 = _extract_purchase_criteria("Вот ID платежа: #1234567890123456789, оплатил вчера")
    assert c1["paymentId"] == "1234567890123456789"
    assert isinstance(c1["paymentId"], str)

    # Слова вроде «чек прикрепил» не должны попадать в paymentId
    c2 = _extract_purchase_criteria("чек прикрепил, оплатил 599 руб 12.12.2026")
    assert "paymentId" not in c2
    assert c2["amount"] == 599.0
    assert c2["date"] == "2026-12-12"

    catalog = [
        {
            "productId": 42,
            "name": "Леденцы",
            "server": "все",
            "variations": [
                {"variationId": 101, "name": "100 леденцов", "amount": 100, "price": 149.0},
                {"variationId": 102, "name": "500 леденцов", "amount": 500, "price": 599.0},
            ],
        },
        {
            "productId": 77,
            "name": "Разбан",
            "server": "Лайт",
            "variations": [],
        },
    ]
    assert match_product_id("купил 500 леденцов на сайте", catalog) == 42
    assert match_product_id("оплатил разбан вчера", catalog) == 77
    assert match_product_id("привет помогите", catalog) is None


def test_whoami_and_punishments_anticheat_and_503(monkeypatch):
    _enable_api(monkeypatch)
    calls: list[dict] = []

    class FakeAsyncClient:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def get(self, url, params=None):
            calls.append({"method": "GET", "url": url, "params": params, "headers": self.kwargs.get("headers")})
            if url.endswith("/whoami"):
                return _FakeResponse(200, {"name": "Бот поддержки"})
            if params and params.get("nick") == "CheaterNick":
                return _FakeResponse(
                    200,
                    {
                        "nick": "CheaterNick",
                        "activeBan": {
                            "type": "BAN",
                            "reason": "Использование читов",
                            "issuedBy": "ANTICHEAT",
                            "issuedAt": "2026-12-11T12:00:00+03:00",
                            "until": "2027-01-10T12:00:00+03:00",
                            "permanent": False,
                        },
                        "activeMute": None,
                    },
                )
            return _FakeResponse(
                503,
                {
                    "error": "punishments_unavailable",
                    "message": "Сейчас не удалось проверить наказания.",
                },
            )

    monkeypatch.setattr("bot.server_api.httpx.AsyncClient", FakeAsyncClient)
    client = ServerApiClient(retry_delay_seconds=0.0)

    who = asyncio.run(client.whoami())
    assert who == {"name": "Бот поддержки"}
    assert calls[0]["headers"]["X-Api-Key"] == "test-integration-key"

    res_ac = asyncio.run(
        client.check_punishments("CheaterNick", discord_user_id=1, ticket_header_nick="CheaterNick")
    )
    assert res_ac.status == "ok"
    assert res_ac.recommended_policy == "auto_resolve"
    assert "античит" in res_ac.prompt_context.lower()

    # Блокировка проверки чужого ника
    res_foreign = asyncio.run(
        client.check_punishments("OtherPlayer", discord_user_id=1, ticket_header_nick="CheaterNick")
    )
    assert res_foreign.status == "forbidden"

    # 503: один повтор и status=unavailable (никогда не «бана нет»)
    res_503 = asyncio.run(client.check_punishments("RestartNick", discord_user_id=2))
    assert res_503.status == "unavailable"
    assert res_503.recommended_policy == "unavailable"


def test_purchase_check_statuses_and_boosty_skip(monkeypatch):
    _enable_api(monkeypatch)
    posted_bodies: list[dict] = []

    class FakeAsyncClient:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def get(self, url, params=None):
            return _FakeResponse(200, [])

        async def post(self, url, json=None):
            posted_bodies.append(dict(json or {}))
            pid = (json or {}).get("paymentId")
            if pid == "1234567890123456789":
                return _FakeResponse(200, {"result": "FOUND", "matches": [{"status": "WAITING_FOR_PLAYER"}]})
            if pid == "999999999":
                return _FakeResponse(
                    422,
                    {"error": "nick_mismatch", "message": "Заказ с таким номером есть, но оформлен на другой ник."},
                )
            return _FakeResponse(200, {"result": "FOUND", "matches": [{"status": "NEEDS_ADMIN"}]})

    monkeypatch.setattr("bot.server_api.httpx.AsyncClient", FakeAsyncClient)
    client = ServerApiClient(retry_delay_seconds=0.0)

    # Без критериев — даже не ходит в сеть
    need = asyncio.run(client.check_purchase(nick="Steve"))
    assert need.status == "need_criteria"
    assert need.recommended_policy == "collect_more"
    assert posted_bodies == []

    # 19-значный paymentId уходит строго строкой; WAITING_FOR_PLAYER -> auto_resolve
    waiting = asyncio.run(
        client.inspect_ticket_context(
            "Оплатил на сайте sinussmp.com, номер платежа 1234567890123456789, не пришёл донат",
            channel_name="donate-19120",
            known_facts={"nickname": "Steve"},
            header_nickname="Steve",
            discord_user_id=10,
        )
    )
    assert waiting is not None
    assert waiting.recommended_policy == "auto_resolve"
    assert posted_bodies[-1] == {"nick": "Steve", "paymentId": "1234567890123456789"}

    # 422 nick_mismatch -> escalate
    mismatch = asyncio.run(
        client.check_purchase(nick="Steve", payment_id="999999999", ticket_header_nick="Steve")
    )
    assert mismatch.status == "nick_mismatch"
    assert mismatch.recommended_policy == "escalate"

    # Чисто Boosty-тикет и внутриигровые /order / /ah не дергают /purchases/check сайта
    boosty_skip = asyncio.run(
        client.inspect_ticket_context(
            "Оплатил 100 леденцов через Boosty, вот скрин",
            channel_name="donate-19110",
            known_facts={"nickname": "vampir", "payment_method": "boosty"},
            header_nickname="vampir",
            discord_user_id=11,
        )
    )
    assert boosty_skip is None

    ingame_order_skip = asyncio.run(
        client.inspect_ticket_context(
            "Пропал заказ в /order и не пришла кирка с аукциона /ah",
            channel_name="quest-19125",
            known_facts={"nickname": "Steve"},
            header_nickname="Steve",
            discord_user_id=12,
        )
    )
    assert ingame_order_skip is None


def test_server_api_rate_limit_and_429_cooldown(monkeypatch):
    _enable_api(monkeypatch)
    hit_count = 0

    class Fake429Client:
        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def get(self, url, params=None):
            nonlocal hit_count
            hit_count += 1
            return _FakeResponse(429, {"error": "rate_limited", "message": "Too many requests"})

    monkeypatch.setattr("bot.server_api.httpx.AsyncClient", Fake429Client)
    client = ServerApiClient(retry_delay_seconds=0.0, max_rpm=50)

    r1 = asyncio.run(client.check_punishments("Steve", discord_user_id=1))
    r2 = asyncio.run(client.check_punishments("Alex", discord_user_id=2))
    assert r1.status == "unavailable"
    assert r2.status == "unavailable"
    # После 429 второй запрос сразу ушёл в кулдаун и не долбил API повторно
    assert hit_count == 1


def test_live_ticket_nick_and_punishment_phrasing(monkeypatch):
    from bot import intake

    _enable_api(monkeypatch)
    seen_calls: list[tuple[str, dict]] = []

    class FakeLiveClient:
        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def get(self, url, params=None):
            seen_calls.append((url, dict(params or {})))
            if url.endswith("/punishments"):
                return _FakeResponse(200, {"nick": "Steve", "activeBan": None, "activeMute": None})
            return _FakeResponse(200, [])

        async def post(self, url, json=None):
            seen_calls.append((url, dict(json or {})))
            return _FakeResponse(200, {"result": "NOT_FOUND", "matches": []})

    monkeypatch.setattr("bot.server_api.httpx.AsyncClient", FakeLiveClient)
    client = ServerApiClient(retry_delay_seconds=0.0)

    # «ник Steve» без двоеточия должен извлекаться из текста
    res_p = intake.parse_ticket_message("Оплатил на сайте sinussmp.com донат, ник Steve, номер платежа 1234567890123456789, не пришло")
    assert res_p.facts.get("nickname") == "Steve"

    # «есть ли бан на нике Steve?» должен вызывать /punishments с nick=Steve
    res_ban_q = intake.parse_ticket_message("А ещё проверь, пожалуйста, есть ли бан на нике Steve?")
    assert res_ban_q.facts.get("nickname") == "Steve"

    api_res = asyncio.run(
        client.inspect_ticket_context(
            "А ещё проверь, пожалуйста, есть ли бан на нике Steve?",
            channel_name="ticket-0118",
            known_facts=res_ban_q.facts,
            discord_user_id=99,
        )
    )
    assert api_res is not None
    assert api_res.kind == "punishments"
    assert api_res.status == "ok"
    assert seen_calls[-1][1] == {"nick": "Steve"}


def test_wrong_payment_id_falls_back_to_product_and_amount_and_relaxes_promo(monkeypatch):
    from bot import intake

    _enable_api(monkeypatch)
    posts: list[dict] = []

    class FakeFallbackClient:
        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def get(self, url, params=None):
            if url.endswith("/catalog"):
                return _FakeResponse(
                    200,
                    [
                        {
                            "productId": 42,
                            "name": "Леденцы",
                            "server": "все",
                            "variations": [
                                {"variationId": 102, "name": "500 леденцов", "amount": 500, "price": 599.0}
                            ],
                        }
                    ],
                )
            return _FakeResponse(200, {})

        async def post(self, url, json=None):
            body = dict(json or {})
            posts.append(body)
            # 1) Банковский/неверный номер платежа не находится
            if body.get("paymentId") == "999888777666":
                return _FakeResponse(
                    422,
                    {"error": "payment_id_not_found", "message": "По ID платежа заказ не найден."},
                )
            # 2) Сумма 599 не подошла (был промокод), возвращаем NOT_FOUND
            if body.get("productId") == 42 and body.get("amount") == 599.0:
                return _FakeResponse(200, {"result": "NOT_FOUND", "matches": []})
            # 3) Ослабленный запрос по productId + date находит реальный заказ
            if body.get("productId") == 42 and "amount" not in body:
                return _FakeResponse(200, {"result": "FOUND", "matches": [{"status": "WAITING_FOR_PLAYER"}]})
            return _FakeResponse(200, {"result": "NOT_FOUND", "matches": []})

    monkeypatch.setattr("bot.server_api.httpx.AsyncClient", FakeFallbackClient)
    client = ServerApiClient(retry_delay_seconds=0.0)

    # Номер телефона не должен приниматься за paymentId
    phone_crit = _extract_purchase_criteria("оплатил с телефона +79991234567 599 руб")
    assert "paymentId" not in phone_crit
    assert phone_crit["amount"] == 599.0

    # «мой никнейм: Steve» работает, а стоп-слово «ник bedrock» игнорируется
    assert intake.parse_ticket_message("мой никнейм: Steve").facts.get("nickname") == "Steve"
    assert "nickname" not in intake.parse_ticket_message("ник bedrock").facts

    res = asyncio.run(
        client.inspect_ticket_context(
            "Купил 500 леденцов за 599 руб 15.12.2026 на сайте, номер операции СБП 999888777666, не пришло",
            channel_name="donate-19150",
            known_facts={"nickname": "Steve"},
            header_nickname="Steve",
            discord_user_id=55,
        )
    )
    assert res is not None
    assert res.status == "ok"
    assert res.recommended_policy == "auto_resolve"
    assert len(posts) == 3
    assert posts[0] == {"nick": "Steve", "paymentId": "999888777666"}
    assert posts[1] == {"nick": "Steve", "productId": 42, "amount": 599.0, "date": "2026-12-15"}
    assert posts[2] == {"nick": "Steve", "productId": 42, "date": "2026-12-15"}


def test_donate_boilerplate_does_not_force_boosty_and_blocks_api(monkeypatch):
    from bot import intake

    _enable_api(monkeypatch)
    posts: list[dict] = []

    class FakeSiteClient:
        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def get(self, url, params=None):
            return _FakeResponse(200, [])

        async def post(self, url, json=None):
            posts.append(dict(json or {}))
            return _FakeResponse(200, {"result": "FOUND", "matches": [{"status": "WAITING_FOR_PLAYER"}]})

    monkeypatch.setattr("bot.server_api.httpx.AsyncClient", FakeSiteClient)
    client = ServerApiClient(retry_delay_seconds=0.0)

    # Шапка Sinus Tikets всегда содержит boosty.to/ingrog и слово «бусти» — это НЕ должно помечать тикет как Boosty
    form_text = (
        ", создал новый тикет Привет, чтобы задонатить на наш сервер из другой страны используй сервис - "
        "https://boosty.to/ingrog. Если твой платёж не проходит даже через бусти, напиши в данный тикет\n"
        "Ваш игровой никнейм Ghoster_2011\n"
        "Опишите вашу проблему я купил 2 ключа и почему то пришёл только 1 и у меня есть чек\n"
        "На какой режим делалась покупка? практик"
    )
    parsed = intake.parse_ticket_message(form_text, channel_name="donate-19146")
    assert parsed.facts.get("nickname") == "Ghoster_2011"
    assert "payment_method" not in parsed.facts

    # На следующем шаге игрок уточняет «я через карту оплатил сбп» — API должен вызываться!
    res = asyncio.run(
        client.inspect_ticket_context(
            "я через карту оплатил сбп, номер заказа 555666777",
            channel_name="donate-19146",
            known_facts=parsed.facts,
            header_nickname="Ghoster_2011",
            discord_user_id=77,
        )
    )
    assert res is not None
    assert res.recommended_policy == "auto_resolve"
    assert posts[-1] == {"nick": "Ghoster_2011", "paymentId": "555666777"}


def test_policy_honors_api_auto_resolve_and_escalate():
    meta = [{"id": "donate_not_received", "transfer_to_human": True, "checklist": "nickname,mode,payment_method,payment_proof"}]
    out = policy.StructuredAgentOutput(
        reply="Заказ оплачен и ждёт вашего входа на сервер. Я передам ваш тикет старшему специалисту.",
        needs_human=True,
        ready_for_staff=True,
        from_json=True,
    )
    clean_reply, status = policy.decide_post_turn_transition(
        clean_question="не пришёл донат",
        matched_metas=meta,
        parsed_output=out,
        known_facts={"nickname": "Steve"},
        collect_step_count=0,
        api_policy_hint="auto_resolve",
    )
    assert status == "AUTO_SUPPORT"
    assert "старшему специалисту" not in clean_reply.lower()

    esc_reply, esc_status = policy.decide_post_turn_transition(
        clean_question="не пришёл донат",
        matched_metas=meta,
        parsed_output=policy.StructuredAgentOutput(reply="Заказ оформлен на другой ник.", from_json=True),
        known_facts={"nickname": "Steve"},
        collect_step_count=0,
        api_policy_hint="escalate",
    )
    assert esc_status == "HUMAN_MODE"
    assert "специалист" in esc_reply.lower()
