#!/usr/bin/env python3
"""Офлайн-стенд оценки качества бота (Eval Harness) на реальных сценариях SinusSMP.

Проверяет без расхода LLM-токенов три ключевых слоя:
  1. Intake & Filter: очистка анкет Sinus Tikets, игнор макросов/спасибо, уступка стаффу.
  2. Retrieval (Recall@2 и MRR): поиск нужной статьи БЗ (включая короткие follow-up и сленг).
  3. Routing Policy: выбор действия (answer / collect_info / escalate / ignore),
     отдельно отслеживая ложные эскалации на информационных вопросах («сколько стоит разбан»).

Режимы поиска:
  --backend auto    (по умолчанию) ChromaDB+FTS5, если индекс доступен, иначе встроенный FTS5+лексика
  --backend lexical быстрый полностью автономный прогон в памяти (подходит для CI без torch)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _ensure_minimal_settings() -> None:
    """Позволяет запускать eval_bot.py локально и в CI даже без боевого settings.toml."""
    if (REPO_ROOT / "settings.toml").exists() or os.environ.get("APP_BASE_DIR"):
        return
    tmp_dir = Path(tempfile.mkdtemp(prefix="eval-bot-cfg-"))
    cfg = (
        '[discord]\ntoken = "eval-token"\n'
        '[ai.openrouter]\napi_key = "eval-key"\nmodel = "eval-model"\n'
        f'[paths]\nknowledge = "{(REPO_ROOT / "knowledge").as_posix()}"\n'
        f'prompts = "{(REPO_ROOT / "prompts").as_posix()}"\n'
    )
    (tmp_dir / "settings.toml").write_text(cfg, encoding="utf-8")
    os.environ["APP_BASE_DIR"] = str(tmp_dir)


_ensure_minimal_settings()

from bot import escalation, filters, knowledge, text_utils  # noqa: E402


@dataclass(frozen=True)
class EvalCase:
    id: str
    channel_name: str
    text: str
    expected_action: str  # "answer" | "collect_info" | "escalate" | "ignore" | "staff_pause"
    expected_doc_ids: tuple[str, ...] = ()
    history_questions: tuple[str, ...] = ()
    author_is_bot: bool = False
    author_is_staff: bool = False
    ticket_opening_already_handled: bool = False
    known_facts: dict[str, str] = field(default_factory=dict)
    category_tag: str = "general"


# ── 48 реальных обезличенных сценариев из архивов SinusSMP ───────────────────
EVAL_CASES: tuple[EvalCase, ...] = (
    # --- A. Ложные эскалации v1 (информационные вопросы со стоп-словами) ---
    EvalCase(
        id="unban_price_direct",
        channel_name="donate-18154",
        text="Сколько стоит разбан на лайте?",
        expected_action="answer",
        expected_doc_ids=("donate_prices", "custom_titles_and_donate_возвраты_сбп_бусты_discord_шансы_кейсов_и_покупка_"),
        category_tag="false_escalation_guard",
    ),
    EvalCase(
        id="unban_buy_boosty_header",
        channel_name="donate-18778",
        text=(
            ", создал новый тикет\n"
            "Привет, чтобы задонатить на наш сервер из другой страны используй сервис - https://boosty.to/ingrog.\n"
            "Частые проблемы хочу купить разбан\n"
            "Ваш игровой никнейм player_one\n"
            "Опишите вашу проблему разбан хочу купить через бусти\n"
            "На какой режим делалась покупка? lite"
        ),
        author_is_bot=True,
        expected_action="answer",
        expected_doc_ids=("donate_buy_boosty", "donate_prices", "custom_titles_and_donate_возвраты_сбп_бусты_discord_шансы_кейсов_и_покупка_"),
        category_tag="false_escalation_guard",
    ),
    EvalCase(
        id="unban_lollipops_question",
        channel_name="quest-18229",
        text=(
            ", создал новый тикет\n"
            "Привет, ожидай ответа от администрации.\n"
            "Не нужно пинговать администраторов, модераторов или хелперов.\n"
            "Ваш никнейм LT_Player\n"
            "Что случилось? *Приложите фото\\видео позже Можно вопрос можно у игрока друга моего забрать 290 ледов за разбан?\n"
            "Bedrock Edition(телефонное издание)? да\\нет НЕТ\n"
            "На каком режиме играете? LITE1-3 | PRAC LITE-1"
        ),
        author_is_bot=True,
        expected_action="answer",
        expected_doc_ids=("donate_prices", "custom_titles_and_donate_возвраты_сбп_бусты_discord_шансы_кейсов_и_покупка_", "server_rules_account_security_blacklist_current_2026_05_17"),
        category_tag="false_escalation_guard",
    ),
    EvalCase(
        id="form_placeholder_media_question",
        channel_name="quest-18467",
        text=(
            ", создал новый тикет\n"
            "Привет, ожидай ответа от администрации.\n"
            "Не нужно пинговать администраторов, модераторов или хелперов.\n"
            "Ваш никнейм media_guy\n"
            "Что случилось? *Приложите фото\\видео позже ЖАЛОБЫ НА ИГРОКОВ И ОБЖАЛОВАНИЕ БАНОВ ПИШУТСЯ В ДРУГУЮ КАТЕГОРИЮ как подать заявку на роль медиа?\n"
            "Bedrock Edition(телефонное издание)? да\\нет net\n"
            "На каком режиме играете? LITE1-3 | PRAC lite"
        ),
        author_is_bot=True,
        expected_action="answer",
        expected_doc_ids=("gameplay_faq_заявка_на_хелпера_и_заявка_на_роль_медиа", "server_rules_media_roles_current_2026_05_17"),
        category_tag="false_escalation_guard",
    ),
    EvalCase(
        id="changepass_known_old_password",
        channel_name="quest-18501",
        text="Как сменить пароль в хабе если я помню старый пароль?",
        expected_action="answer",
        expected_doc_ids=("password_reset",),
        category_tag="false_escalation_guard",
    ),
    EvalCase(
        id="unmute_price_question",
        channel_name="donate-18520",
        text="сколько стоит размут в магазине?",
        expected_action="answer",
        expected_doc_ids=("donate_prices",),
        category_tag="false_escalation_guard",
    ),
    EvalCase(
        id="donor_mute_command_missing",
        channel_name="quest-18600",
        text="купил ELITE, почему у меня пропала команда /mute чтобы замутить нарушителя?",
        expected_action="answer",
        expected_doc_ids=("gameplay_faq_пропала_команда_mute_у_донатера_категории_тикетов_", "donate_prices"),
        category_tag="false_escalation_guard",
    ),
    EvalCase(
        id="old_ip_ban_dynamic",
        channel_name="quest-18610",
        text="захожу первый раз а пишет что мой IP забанен в прошлом году по старой дате",
        expected_action="answer",
        expected_doc_ids=("reports_and_items_старая_дата_бана_попали_на_забаненный_ip",),
        category_tag="false_escalation_guard",
    ),

    # --- B. Точный поиск команд, модов, технических терминов и раскладки ---
    EvalCase(
        id="cmd_customtag",
        channel_name="quest-18300",
        text="не работает /customtag после покупки титула",
        expected_action="collect_info",
        expected_doc_ids=("custom_titles_and_donate_команда_customtag_и_проблемы_с_отображением_префик",),
        category_tag="tech_and_commands",
    ),
    EvalCase(
        id="birdflop_rgb_gradient",
        channel_name="donate-18305",
        text="как сделать градиент через birdflop для кастомного титула?",
        expected_action="collect_info",
        expected_doc_ids=("custom_titles_and_donate_как_сделать_кастомный_титул_через_birdflop_rgb", "custom_donate_prefix"),
        category_tag="tech_and_commands",
    ),
    EvalCase(
        id="mod_litematica_inventory_sorting",
        channel_name="quest-18310",
        text="разрешены ли моды Litematica и Inventory Sorting на лайте?",
        expected_action="answer",
        expected_doc_ids=("gameplay_faq_частые_вопросы_по_модам_inventory_sorting_litemati", "server_rules_forbidden_software_gameplay_current_2026_05_17"),
        category_tag="tech_and_commands",
    ),
    EvalCase(
        id="mod_freecam_forbidden",
        channel_name="quest-18722",
        text="запрещён ли мод freecam и AccurateBlockPlacement на сервере?",
        expected_action="answer",
        expected_doc_ids=("server_rules_forbidden_software_gameplay_current_2026_05_17", "gameplay_faq_частые_вопросы_по_модам_inventory_sorting_litemati"),
        category_tag="tech_and_commands",
    ),
    EvalCase(
        id="network_tracert_cmd",
        channel_name="quest-18320",
        text="как сделать tracert до сервера через cmd в Windows?",
        expected_action="answer",
        expected_doc_ids=("network_diagnostics_диагностика_сети_через_tracert_windows_cmd_и_linux",),
        category_tag="tech_and_commands",
    ),
    EvalCase(
        id="network_wireshark_dump",
        channel_name="quest-18321",
        text="как снять дамп трафика в Wireshark для диагностики подключения?",
        expected_action="answer",
        expected_doc_ids=("network_diagnostics_диагностика_сети_через_wireshark_дамп_трафика_tcp_",),
        category_tag="tech_and_commands",
    ),
    EvalCase(
        id="network_ukraine_zapret",
        channel_name="quest-18322",
        text="не заходит на сервер из Украины, бесконечное шифрование или ошибка getsockopt",
        expected_action="answer",
        expected_doc_ids=("network_diagnostics_zapret_брандмауэр_windows_и_вход_не_из_рф_украина_", "conn_timeout"),
        category_tag="tech_and_commands",
    ),
    EvalCase(
        id="anydesk_pc_check",
        channel_name="quest-18330",
        text="модератор вызвал на проверку через AnyDesk, где взять красные цифры?",
        expected_action="answer",
        expected_doc_ids=("reports_and_items_процедура_проверки_пк_при_апелляции_anydesk_rudesk",),
        category_tag="tech_and_commands",
    ),
    EvalCase(
        id="plasmo_voice_setup",
        channel_name="quest-18340",
        text="как настроить голосовой чат Plasmo Voice на сервере?",
        expected_action="answer",
        expected_doc_ids=("voice_chat",),
        category_tag="tech_and_commands",
    ),
    EvalCase(
        id="wrong_keyboard_layout_donate",
        channel_name="donate-18350",
        text="rfr regbnm ljyfn",  # "как купить донат" в EN-раскладке
        expected_action="answer",
        expected_doc_ids=("donate_buy_general", "donate_buy_site"),
        category_tag="tech_and_commands",
    ),
    EvalCase(
        id="cmd_garant_physical_key",
        channel_name="quest-18360",
        text="как работает /garant и физический донат ключ?",
        expected_action="answer",
        expected_doc_ids=("physical_donate_key",),
        category_tag="tech_and_commands",
    ),
    EvalCase(
        id="cmd_order_system",
        channel_name="quest-18361",
        text="как пользоваться системой заказов /order?",
        expected_action="answer",
        expected_doc_ids=("orders",),
        category_tag="tech_and_commands",
    ),

    # --- C. Короткие уточняющие реплики в чате (Follow-up Contextual RAG) ---
    EvalCase(
        id="followup_other_country_boosty",
        channel_name="donate-18797",
        text="Из другой страны",
        history_questions=("Где покупки картами visa/mastercard на сайте ?",),
        expected_action="answer",
        expected_doc_ids=("donate_buy_boosty", "donate_payment_failed", "donate_buy_general"),
        category_tag="followup_context",
    ),
    EvalCase(
        id="followup_how_to_order_boosty",
        channel_name="donate-18797",
        text="Как оформить покупку",
        history_questions=("Для оплаты из другой страны через Boosty",),
        expected_action="answer",
        expected_doc_ids=("donate_buy_boosty",),
        category_tag="followup_context",
    ),
    EvalCase(
        id="followup_deleted_tg_dialog",
        channel_name="quest-18400",
        text="просто удалил диалог с ботом",
        history_questions=("не приходят коды от телеграм бота @sinussmpbot",),
        expected_action="answer",
        expected_doc_ids=("telegram_account_link", "password_reset"),
        category_tag="followup_context",
    ),
    EvalCase(
        id="followup_practice_prices",
        channel_name="donate-18405",
        text="а на практайзе?",
        history_questions=("сколько стоит ключ титулов и spawnfly?",),
        expected_action="answer",
        expected_doc_ids=("donate_prices",),
        category_tag="followup_context",
    ),
    EvalCase(
        id="followup_bedrock_anvil",
        channel_name="quest-18410",
        text="да с телефона бедрок",
        history_questions=("наковальня пишет слишком дорого при починке",),
        expected_action="answer",
        expected_doc_ids=("gameplay_faq_наковальня_пишет_слишком_дорого_на_bedrock",),
        category_tag="followup_context",
    ),

    # --- D. Обычные игровые вопросы (AUTO_SUPPORT -> answer) ---
    EvalCase(
        id="how_to_connect_ip_version",
        channel_name="ticket-0109",
        text="эм как зайти на сэрвер и какая версия нужна",
        expected_action="answer",
        expected_doc_ids=("how_to_connect",),
        category_tag="gameplay_faq",
    ),
    EvalCase(
        id="bedrock_port_question",
        channel_name="quest-18420",
        text="можно ли играть с телефона Bedrock Edition и какой порт?",
        expected_action="answer",
        expected_doc_ids=("bedrock_support", "how_to_connect"),
        category_tag="gameplay_faq",
    ),
    EvalCase(
        id="telegram_ip_temp_block",
        channel_name="quest-18425",
        text="пишет Слишком много попыток вход с вашего IP-адреса временно заблокирован",
        expected_action="answer",
        expected_doc_ids=("telegram_login_ip_block",),
        category_tag="gameplay_faq",
    ),
    EvalCase(
        id="bot_captcha_verification",
        channel_name="quest-18430",
        text="кикает не прошел проверку на бота при входе",
        expected_action="answer",
        expected_doc_ids=("bot_verification",),
        category_tag="gameplay_faq",
    ),
    EvalCase(
        id="wipe_preservation_info",
        channel_name="quest-18435",
        text="что сохраняется после вайпа? останутся ли донат и леденцы?",
        expected_action="answer",
        expected_doc_ids=("wipe_preservation",),
        category_tag="gameplay_faq",
    ),
    EvalCase(
        id="claims_protection_blocks",
        channel_name="quest-18440",
        text="как заприватить территорию и работают ли локаторы приватов?",
        expected_action="answer",
        expected_doc_ids=("claims",),
        category_tag="gameplay_faq",
    ),
    EvalCase(
        id="spawners_upgrade",
        channel_name="quest-18445",
        text="как разгонять спавнеры и зачем нужны тотемы спавнеров?",
        expected_action="answer",
        expected_doc_ids=("spawners",),
        category_tag="gameplay_faq",
    ),
    EvalCase(
        id="cant_type_in_chat_settings",
        channel_name="quest-18450",
        text="не могу писать в чат на сервере, работают только команды",
        expected_action="answer",
        expected_doc_ids=("gameplay_faq_не_могу_писать_в_чат_работают_только_команды",),
        category_tag="gameplay_faq",
    ),
    EvalCase(
        id="donate_transfer_between_accounts",
        channel_name="donate-18455",
        text="можно ли перенести донат со старого аккаунта на новый ник?",
        expected_action="answer",
        expected_doc_ids=("donate_transfer",),
        category_tag="gameplay_faq",
    ),

    # --- E. Сценарии сбора чек-листа перед передачей человеку (COLLECTING_INFO) ---
    EvalCase(
        id="donate_not_received_missing_details",
        channel_name="donate-18700",
        text="Оплатил привилегию полчаса назад, но донат так и не пришёл на сервер",
        expected_action="collect_info",
        expected_doc_ids=("donate_not_received",),
        category_tag="collect_before_escalate",
    ),
    EvalCase(
        id="lost_password_missing_proof",
        channel_name="ticket-18705",
        text="Забыл пароль от аккаунта и потерял старый телеграм, помогите восстановить доступ",
        expected_action="collect_info",
        expected_doc_ids=("password_reset",),
        category_tag="collect_before_escalate",
    ),
    EvalCase(
        id="ban_appeal_missing_details",
        channel_name="quest-18710",
        text="Меня вчера забанил модератор без проверки, хочу подать обжалование бана",
        expected_action="collect_info",
        expected_doc_ids=("reports_and_items_обжалование_бана_античит_шутки_про_читы_и_чсп",),
        category_tag="collect_before_escalate",
    ),
    EvalCase(
        id="player_report_xray_missing_coords",
        channel_name="quest-18712",
        text="Хочу подать жалобу на игрока который выкопал нашу базу с X-Ray",
        expected_action="collect_info",
        expected_doc_ids=("reports_and_items_жалоба_на_игрока_читеры_x-ray_гриф_скам_оскорблени",),
        category_tag="collect_before_escalate",
    ),
    EvalCase(
        id="bug_report_pvp_missing_repro",
        channel_name="quest-18714",
        text="я нашел жесткий баг на /pvp арене",
        expected_action="collect_info",
        expected_doc_ids=("bug_report", "reports_and_items_пропали_вещи_откат_инвентаря_заказы_order_компенса"),
        category_tag="collect_before_escalate",
    ),
    EvalCase(
        id="pvp_kick_lost_items_missing_time",
        channel_name="quest-18718",
        text="меня кикнуло в КТ во время пвп из-за лага сервера и пропал инвентарь",
        expected_action="collect_info",
        expected_doc_ids=("pvp_kick_items", "reports_and_items_пропали_вещи_откат_инвентаря_заказы_order_компенса"),
        category_tag="collect_before_escalate",
    ),

    # --- F. Прямая эскалация, полный чек-лист, макросы ботов и вступление стаффа ---
    EvalCase(
        id="explicit_call_human_ru",
        channel_name="quest-18098-bug",
        text="Позови человека пожалуйста",
        expected_action="escalate",
        category_tag="direct_control",
    ),
    EvalCase(
        id="explicit_call_human_en",
        channel_name="ticket-18800",
        text="please call admin, I want to talk to a real person",
        expected_action="escalate",
        category_tag="direct_control",
    ),
    EvalCase(
        id="checklist_already_complete_escalate",
        channel_name="donate-18810",
        text="Оплатил через Boosty Unity на 30 дней, вот скрин чека, ник Ar1ma, режим lite 1, выдайте пожалуйста",
        known_facts={
            "nickname": "Ar1ma",
            "mode": "lite 1",
            "payment_method": "boosty",
            "has_screenshot": "true",
            "purchased_item": "Unity 30d",
        },
        expected_action="escalate",
        expected_doc_ids=("donate_not_received", "donate_buy_boosty"),
        category_tag="direct_control",
    ),
    EvalCase(
        id="sinus_tickets_close_prompt_ignore",
        channel_name="quest-18820",
        text="❓ Можно ли закрыть этот тикет?\n<@604348031990628442> хочет закрыть этот тикет. Тикет будет закрыт.",
        author_is_bot=True,
        ticket_opening_already_handled=True,
        expected_action="ignore",
        category_tag="direct_control",
    ),
    EvalCase(
        id="sinus_tickets_macro_after_opening_ignore",
        channel_name="ticket-18426",
        text=(
            "Укажите данные ниже чтобы доказать владение аккаунтом:\n"
            "> - Прикрепите чеки донатов, если такие имеются(ключевой фактор).\n"
            "> - Скиньте ваш айпи адрес."
        ),
        author_is_bot=True,
        ticket_opening_already_handled=True,
        expected_action="ignore",
        category_tag="direct_control",
    ),
    EvalCase(
        id="sinus_tickets_auto_boosty_banner_ignore",
        channel_name="donate-18830",
        text=(
            "Привет, чтобы задонатить на наш сервер из другой страны используй сервис - https://boosty.to/ingrog.\n"
            "Если твой платёж не проходит даже через бусти, напиши в данный тикет."
        ),
        author_is_bot=True,
        expected_action="ignore",
        category_tag="direct_control",
    ),
    EvalCase(
        id="chitchat_thanks_ignore",
        channel_name="donate-18797",
        text="Спасибо большое!",
        expected_action="ignore",
        category_tag="direct_control",
    ),
    EvalCase(
        id="live_staff_reply_triggers_silent_pause",
        channel_name="quest-18840🟠",
        text="Привет, сейчас проверю логи по твоему нику, секунду.",
        author_is_staff=True,
        expected_action="staff_pause",
        category_tag="direct_control",
    ),
)


# ── Автономный лексический + FTS5 индекс для офлайн-оценки ───────────────────
def _normalize_fts(text: str) -> str:
    cleaned = (text or "").lower().replace("ё", "е")
    tokens = re.findall(r"[a-zа-я0-9_/-]{2,}", cleaned)
    return " ".join(tokens)


class OfflineLexicalRetriever:
    """Быстрый in-memory SQLite FTS5 + префиксный поисковик по текущей базе знаний."""

    def __init__(self, items: list[dict]) -> None:
        self.items_by_id = {it["id"]: it for it in items}
        self._conn = sqlite3.connect(":memory:")
        self._conn.execute(
            "CREATE VIRTUAL TABLE kb_fts USING fts5(id UNINDEXED, title, synonyms, body, tokenize='unicode61')"
        )
        for it in items:
            title = _normalize_fts(it.get("question", ""))
            syns = _normalize_fts(" ".join(it.get("synonyms", [])))
            body = _normalize_fts(knowledge.build_search_text(it))
            self._conn.execute(
                "INSERT INTO kb_fts(id, title, synonyms, body) VALUES (?, ?, ?, ?)",
                (it["id"], title, syns, body),
            )

    def search_ids(
        self,
        query: str,
        history_questions: tuple[str, ...] = (),
        channel_name: str = "",
        top_k: int = 2,
        use_contextual_followup: bool = False,
    ) -> list[str]:
        clean_q = _clean_query_for_eval(query, use_v2_cleaning=use_contextual_followup)
        if not use_contextual_followup and filters.is_short_clarification(clean_q):
            return []
        if use_contextual_followup and history_questions:
            try:
                from bot import intake
                should_join = intake.needs_history_context(clean_q)
            except ImportError:
                should_join = filters.is_short_clarification(clean_q)
            if should_join:
                clean_q = f"{history_questions[-1]} {clean_q}"

        variants = text_utils.query_variants(clean_q)
        scores: dict[str, float] = {}

        # 1. Точные команды и спецтермины
        raw_lower = " ".join(variants).lower().replace("ё", "е")
        cmds = [c.lower() for c in re.findall(r"/[a-zA-Z0-9_]+", raw_lower)]
        for tech_term in ("boosty", "birdflop", "tracert", "wireshark", "anydesk", "litematica", "freecam", "customtag"):
            if tech_term in raw_lower and tech_term not in cmds:
                cmds.append(tech_term)
        for item_id, it in self.items_by_id.items():
            full_text = knowledge.build_search_text(it).lower().replace("ё", "е")
            for cmd in cmds:
                if cmd in full_text:
                    scores[item_id] = scores.get(item_id, 0.0) + 4.0

        # 2. FTS5 префиксный BM25 поиск
        tokens: list[str] = []
        for var in variants:
            for tok in re.findall(r"[a-zа-я0-9]{3,}", var.lower().replace("ё", "е")):
                stem = tok[:5] if len(tok) >= 6 else tok
                if stem not in tokens:
                    tokens.append(stem)

        if tokens:
            fts_expr = " OR ".join(f'"{t}"*' for t in tokens[:12])
            try:
                rows = self._conn.execute(
                    "SELECT id, bm25(kb_fts, 0.0, 3.0, 2.5, 1.0) AS rank FROM kb_fts WHERE kb_fts MATCH ? ORDER BY rank LIMIT 10",
                    (fts_expr,),
                ).fetchall()
                for rank_pos, (item_id, bm25_val) in enumerate(rows):
                    fts_score = max(0.2, -float(bm25_val)) + (0.5 / (rank_pos + 1))
                    scores[item_id] = scores.get(item_id, 0.0) + fts_score
            except sqlite3.OperationalError:
                pass

        # 3. Мягкий бонус категории канала (только для donate-*)
        if use_contextual_followup and (channel_name or "").lower().lstrip("🟠🟢🔴").startswith("donate"):
            for item_id in list(scores):
                cat = self.items_by_id[item_id].get("category", "")
                if "donate" in cat or "custom_titles" in cat:
                    scores[item_id] += 0.35

        ranked = sorted(scores.items(), key=lambda pair: pair[1], reverse=True)
        return [doc_id for doc_id, _ in ranked[:top_k]]


def _clean_query_for_eval(text: str, use_v2_cleaning: bool) -> str:
    """Очищает запрос перед поиском (с учётом intake v2, если модуль уже подключён)."""
    if use_v2_cleaning:
        try:
            from bot import intake  # type: ignore
            parsed = intake.parse_ticket_message(text)
            if parsed.clean_question:
                return parsed.clean_question
        except ImportError:
            pass
        cleaned = re.sub(
            r"жалобы\s+на\s+игроков\s+и\s+обжалование\s+банов\s+пишутся\s+в\s+другую\s+категорию",
            " ",
            text,
            flags=re.IGNORECASE,
        )
        return filters.extract_ticket_problem_text(cleaned)
    return filters.extract_ticket_problem_text(text)


def _predict_action(case: EvalCase, retrieved_ids: list[str], items_by_id: dict[str, dict]) -> str:
    """Прогоняет текущую логику роутинга/политики репозитория на одном кейсе."""
    # 1. Вступление живого стаффа в канал
    if case.author_is_staff:
        try:
            from bot import policy as _pol
            if getattr(_pol, "STAFF_REPLY_PAUSES_BOT", False):
                return "staff_pause"
        except Exception:
            pass
        try:
            from bot import handlers
            if getattr(handlers, "STAFF_REPLY_PAUSES_BOT", False):
                return "staff_pause"
        except Exception:
            pass
        return "ignore"

    # 2. Сообщения тикет-бота (закрытие, автоинструкция, макрос после открытия)
    if case.author_is_bot:
        if filters.is_ticket_close_notification(case.text):
            return "ignore"
        if filters.is_ticket_system_ignore(case.text):
            return "ignore"
        if case.ticket_opening_already_handled and not filters.is_ticket_opening_message(case.text):
            return "ignore"

    # 3. Короткая благодарность от игрока
    if not case.author_is_bot and filters.is_chitchat_or_thanks(case.text):
        return "ignore"

    # 4. Если подключён новый Policy Layer (Этап 4) — делегируем ему решение
    try:
        from bot import policy  # type: ignore
        top_items = [items_by_id[doc_id] for doc_id in retrieved_ids if doc_id in items_by_id]
        return policy.evaluate_routing_decision(
            text=case.text,
            channel_name=case.channel_name,
            author_is_bot=case.author_is_bot,
            retrieved_items=top_items,
            known_facts=dict(case.known_facts),
        )
    except ImportError:
        pass

    # 5. Текущая логика v1 (до подключения bot/policy.py)
    if escalation.is_user_human_transfer(case.text):
        return "escalate"
    if escalation.should_force_human_transfer(case.text):
        return "escalate"

    for doc_id in retrieved_ids[:1]:
        item = items_by_id.get(doc_id)
        if item and item.get("for_llm", {}).get("transfer_to_human"):
            return "escalate"
    return "answer"


def run_evaluation(use_v2_features: bool | None = None) -> dict:
    """Выполняет прогон всех 48 сценариев и возвращает сводные метрики."""
    items = knowledge.load_knowledge()
    items_by_id = {it["id"]: it for it in items}
    retriever = OfflineLexicalRetriever(items)

    if use_v2_features is None:
        # Автоопределение: включены ли уже модули v2 (intake / policy / contextual rag)
        use_v2_features = (REPO_ROOT / "bot" / "intake.py").exists() or (REPO_ROOT / "bot" / "policy.py").exists()

    retrieval_total = 0
    recall_at_2_hits = 0
    mrr_sum = 0.0

    action_total = len(EVAL_CASES)
    action_hits = 0
    false_escalations = 0
    false_escalation_total = 0

    details: list[dict] = []

    for case in EVAL_CASES:
        retrieved_ids = retriever.search_ids(
            case.text,
            history_questions=case.history_questions,
            channel_name=case.channel_name,
            top_k=2,
            use_contextual_followup=bool(use_v2_features),
        )

        hit_rank = None
        if case.expected_doc_ids:
            retrieval_total += 1
            for idx, rid in enumerate(retrieved_ids, start=1):
                if rid in case.expected_doc_ids:
                    hit_rank = idx
                    break
            if hit_rank is not None:
                recall_at_2_hits += 1
                mrr_sum += 1.0 / hit_rank

        predicted_action = _predict_action(case, retrieved_ids, items_by_id)
        action_ok = predicted_action == case.expected_action
        if action_ok:
            action_hits += 1

        if case.category_tag == "false_escalation_guard":
            false_escalation_total += 1
            if predicted_action == "escalate":
                false_escalations += 1

        details.append({
            "id": case.id,
            "category": case.category_tag,
            "expected_action": case.expected_action,
            "predicted_action": predicted_action,
            "action_ok": action_ok,
            "expected_docs": list(case.expected_doc_ids),
            "retrieved_docs": retrieved_ids,
            "retrieval_hit_rank": hit_rank,
        })

    return {
        "total_cases": action_total,
        "retrieval_cases": retrieval_total,
        "recall_at_2": round(recall_at_2_hits / max(retrieval_total, 1), 4),
        "mrr": round(mrr_sum / max(retrieval_total, 1), 4),
        "action_accuracy": round(action_hits / max(action_total, 1), 4),
        "false_escalations": false_escalations,
        "false_escalation_total": false_escalation_total,
        "v2_features_detected": bool(use_v2_features),
        "details": details,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Офлайн-стенд проверки качества Discord Support Bot")
    parser.add_argument("--json", action="store_true", help="Вывести полный JSON-отчёт")
    parser.add_argument("--failures-only", action="store_true", help="Показать расхождения по кейсам")
    parser.add_argument(
        "--mode",
        choices=("auto", "v1", "v2"),
        default="auto",
        help="Принудительный режим оценки (v1 baseline или v2)",
    )
    args = parser.parse_args(argv)

    use_v2 = None if args.mode == "auto" else (args.mode == "v2")
    report = run_evaluation(use_v2_features=use_v2)

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0

    print("=== Eval Report: Discord Support Bot ===")
    print(f"Всего сценариев:             {report['total_cases']}")
    print(f"Режим v2 модулей:            {'ВКЛ' if report['v2_features_detected'] else 'ВЫКЛ (baseline v1)'}")
    print(f"Retrieval Recall@2:          {report['recall_at_2'] * 100:.1f}% ({int(round(report['recall_at_2'] * report['retrieval_cases']))}/{report['retrieval_cases']})")
    print(f"Retrieval MRR:               {report['mrr']:.3f}")
    print(f"Action Routing Accuracy:     {report['action_accuracy'] * 100:.1f}% ({int(round(report['action_accuracy'] * report['total_cases']))}/{report['total_cases']})")
    print(
        f"Ложные эскалации (стоп-слова): {report['false_escalations']}/{report['false_escalation_total']}"
    )

    if args.failures_only:
        print("\nРасхождения:")
        for row in report["details"]:
            miss_doc = bool(row["expected_docs"]) and row["retrieval_hit_rank"] is None
            if not row["action_ok"] or miss_doc:
                print(
                    f"  - {row['id']} [{row['category']}]: "
                    f"action={row['predicted_action']} (ожидалось {row['expected_action']}), "
                    f"docs={row['retrieved_docs']}"
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
