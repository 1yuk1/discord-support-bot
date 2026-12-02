# Discord Support Bot (SinusSMP) — Архитектура и карта проекта (v2.1)

Асинхронный саппорт-бот первой линии для тикет-каналов Discord (`Sinus Tikets`). Отвечает на вопросы игроков по базе знаний (ChromaDB + SQLite FTS5), аккуратно дособирает недостающие данные по чек-листу перед передачей администратору, сохраняет память и историю в SQLite WAL и тихо уступает диалог живому сотруднику поддержки.

---

## 1. Структура проекта

```text
discord-bot/
├── discord_bot.py              # Точка входа для запуска бота (вызывает bot.app.run())
├── indexer.py                  # Сборка гибридного индекса (ChromaDB + SQLite FTS5)
├── Dockerfile                  # Образ Python 3.14-slim с CPU PyTorch, Pillow и bootstrap
├── entrypoint.sh               # Bootstrap контейнера: автообновление кода из git + запуск start.sh
├── egg.json                    # Переменные панели Pterodactyl (синхронизированы с settings.py)
├── pyproject.toml              # Метаданные пакета и настройки pytest
├── requirements.txt            # Боевые зависимости (discord.py, chromadb, openai, httpx, Pillow...)
├── requirements-dev.txt        # Зависимости для тестирования (pytest)
├── GEMINI.md                   # Архитектурные правила по прокси, SOCKS5 и синхронизации Pterodactyl
├── README.md                   # Этот файл: карта проекта, модулей, функций и команд
│
├── bot/                        # Основной пакет бота
│   ├── app.py                  # Сборка приложения, Discord-клиент, фоновые задачи, shutdown
│   ├── settings.py             # Загрузка settings.toml + settings.local.toml, hot-reload (/config reload)
│   ├── logging_setup.py        # Ротируемое логирование в logs/latest.log и консоль
│   ├── proxy.py                # Пул прокси (SOCKS5/SOCKS5H/SOCKS4/HTTP), Failover и Round-Robin
│   ├── storage.py              # Единое SQLite-хранилище (WAL), single-writer executor, авто-мигратор JSON
│   ├── state.py                # Фасад состояния тикетов, истории, фактов и нарушений упоминаний
│   ├── ticket_logs.py          # Журналирование тикетов в SQLite + JSON и архивация в .zip
│   ├── metrics.py              # Учёт расхода токенов AI по провайдерам, моделям, задачам и дням
│   ├── filters.py              # Фильтры шума, благодарностей, системных баннеров и макросов тикет-бота
│   ├── intake.py               # Парсер анкет Sinus Tikets (quest/donate/ticket), извлечение фактов за 0 токенов
│   ├── text_utils.py           # Конвертация раскладки (ghbdtn -> привет), дедупликация, разбивка >2000 симв.
│   ├── limits.py               # Глобальный рейт-лимитер, кулдаун канала, антифлуд, футер ответов
│   ├── escalation.py           # Явные фразы вызова человека, маркеры [TRANSFER_TO_HUMAN], узкий предохранитель
│   ├── policy.py               # Детерминированный Policy Layer поверх Structured JSON Output (чеклисты, шаги)
│   ├── embeddings.py           # Загрузка модели эмбеддингов (multilingual-e5-large-instruct) и форматирование
│   ├── knowledge.py            # Загрузчик БЗ (.md с YAML frontmatter / .json с synonyms и checklist)
│   ├── rag.py                  # Гибридный поиск: ChromaDB векторы + SQLite FTS5 BM25 + точные /команды
│   ├── images.py               # Умное сжатие скриншотов через Pillow (EXIF, ресайз, fallback без Pillow)
│   ├── llm.py                  # Нативный AsyncOpenAI + httpx.AsyncClient, ретраи, fallback-провайдер, Circuit Breaker
│   ├── incidents.py            # Живые инциденты (data/incidents.md), подмешиваемые в системный промпт
│   ├── prompt.py               # Загрузка и hot-reload промптов из prompts/*.md
│   ├── reminders.py            # Напоминания персоналу по расписанию (1h -> 6h -> 1d -> AFK) и тихие часы
│   ├── mention_moderation.py   # Прогрессивные таймауты за запрещённые пинги ролей/админов
│   ├── discord_client.py       # Безопасная отправка сообщений (retry), эфемерные ответы, удаление пинг-спама
│   ├── handlers.py             # MessageRouter: очередь канала (asyncio.Lock), debounce, авто-пауза при ответе стаффа
│   ├── commands.py             # Slash и префиксные команды админа (включая русскую локализацию)
│   └── server_api.py           # Read-only клиент внутреннего API проекта (по умолчанию выключен)
│
├── knowledge/                  # База знаний (.md и .json файлы с инструкциями, ценами, правилами)
├── prompts/                    # Системные промпты: system.md, summary.md, reminder.md
├── scripts/
│   ├── start.sh                # Скрипт запуска в контейнере: конфиг, проверка подписи индекса, старт
│   ├── generate_settings.py    # Генерация settings.toml из переменных окружения Pterodactyl
│   └── eval_bot.py             # Офлайн-стенд проверки качества RAG и роутинга (48 реальных кейсов)
├── tests/                      # Автотесты (pytest): логика, SQLite, RAG, роутер, деплой, конфиг
└── .github/workflows/
    └── docker.yml              # CI: прогон pytest + валидация + сборка и публикация образа в GHCR
```

---

## 2. Как обрабатывается сообщение (жизненный цикл тикета)

```text
Входящее сообщение в Discord (handlers.MessageRouter.handle_message)
  ├─ 1. Игнор своих сообщений + модерация запрещённых пингов (mention_moderation)
  ├─ 2. Проверка категории тикета и префикса команд (!stop, !start, ...)
  ├─ 3. Отметка активности для напоминаний (reminders.record_activity)
  ├─ 4. Если написал живой сотрудник стаффа -> тихая авто-пауза бота (human_mode=True, reason="staff_replied")
  ├─ 5. Фильтры ботов/макросов (filters) и разбор анкеты (intake.parse_ticket_message)
  ├─ 6. Если явная просьба человека / экстренный взлом -> немедленный перевод в HUMAN_MODE
  ├─ 7. Если благодарность ("Спасибо") -> отмена буфера склейки и тишина
  ├─ 8. Склейка быстрых сообщений (debounce) + очередь канала (per-channel asyncio.Lock + queued_followups)
  ├─ 9. Гибридный поиск по БЗ (rag.KnowledgeIndex.search_with_metadata):
  │      ├─ Контекстуализация коротких реплик через предыдущий вопрос (intake.needs_history_context)
  │      ├─ Точные /команды и тех-термины (Chroma $contains)
  │      ├─ Лексический BM25 (SQLite FTS5)
  │      └─ Семантика (ChromaDB + E5-Large-Instruct) + мягкий бонус для donate-*
  ├─ 10. Асинхронный вызов AI (llm.SupportAgent.agenerate_answer):
  │      ├─ Сжатие скриншотов в thread pool (images.optimize_image_bytes)
  │      ├─ AsyncOpenAI + Structured JSON Output (require_parameters=True + текстовый fallback)
  │      └─ Отказоустойчивость: retry -> ротация прокси -> Circuit Breaker -> fallback-провайдер
  └─ 11. Детерминированный Policy Layer (policy.decide_post_turn_transition):
         ├─ AUTO_SUPPORT    — ответ по базе, канал остаётся активным
         ├─ COLLECTING_INFO — досбор недостающих полей чек-листа (до 3 шагов)
         └─ HUMAN_MODE      — чек-лист собран / достигнут лимит шагов / запрос человека
```

---

## 3. Описание модулей и ключевых функций

### Ядро, запуск и конфигурация
- **[`bot/app.py`](bot/app.py)**: `build_application()`, `run()`, `_create_bot()`, `_register_events()`, `_collect_live_channel_ids()`. Инициализирует БД, промпты, индекс и `SupportAgent`, запускает фоновые циклы (`persist_state_loop`, `cleanup_state_loop`, `archive_logs_loop`, `reminders_loop`) и корректно закрывает HTTP-клиенты при `SIGTERM`.
- **[`bot/settings.py`](bot/settings.py)**: Загружает `settings.toml` и `settings.local.toml`, предоставляет `get_guild_config()` (мультисерверные настройки), `reminder_config_for()`, `validate_runtime_settings()` и `reload()` для горячего обновления без рестарта.
- **[`bot/proxy.py`](bot/proxy.py)**: `ProxyPool` (стратегии `failover` и `round-robin`), `ProxyEndpoint`, `normalize_proxy_url()`, `build_single_proxy_url()`. Поддерживает `socks5`, `socks5h`, `socks4`, `http`, `https` и раздельные флаги `DISCORD_USE_PROXY`, `OPENROUTER_USE_PROXY`, `FALLBACK_AI_USE_PROXY`.

### Хранение данных и состояние тикетов
- **[`bot/storage.py`](bot/storage.py)**: `BotStorage` — работа с единой БД `data/bot.db` в режиме `WAL` через однопоточный `ThreadPoolExecutor`. Реализует `save_snapshot()`, `load_snapshot()`, `append_ticket_entry()`, `create_backup()` (SQLite Backup API) и идемпотентный мигратор `migrate_legacy_state_and_logs()` / `migrate_legacy_metrics()` с `.bak`-бэкапами.
- **[`bot/state.py`](bot/state.py)**: `ConversationStore` (синглтон `store`) — управляет состоянием каналов (`human_mode`, `bot_disabled`, `ticket_status`, `facts`, `history`, `processed_message_ids`), гарантирует, что открытые каналы Discord не сбрасываются по TTL, и защищает факты из шапки анкеты (`ticket_header`) от перезаписи догадками модели (`update_facts`).
- **[`bot/ticket_logs.py`](bot/ticket_logs.py)**: `append_entry()`, `archive_closed_ticket()`, `archive_orphaned_logs()`. Пишет события тикета в SQLite и в `logs/active/ticket-<id>.json`, при удалении канала переносит лог в `logs/archives/<категория>/*.zip`.
- **[`bot/metrics.py`](bot/metrics.py)**: `TokenMetricsTracker` (синглтон `metrics`) — агрегирует статистику токенов в `kv_store` SQLite и строит отчёт для `/tokens`.

### Обработка сообщений, фильтры и политика
- **[`bot/handlers.py`](bot/handlers.py)**: `MessageRouter` — маршрутизация всех сообщений:
  - `queue_message()` / `_debounce_flush()`: склейка пачек сообщений;
  - `run_ai_reply()`: сериализация обработки по каналу (`asyncio.Lock`) и очередь досылов `queued_followups`, если игрок написал во время генерации ответа;
  - тихая авто-пауза при сообщении сотрудника стаффа (`STAFF_REPLY_PAUSES_BOT = True`).
- **[`bot/filters.py`](bot/filters.py)**: `is_ticket_system_ignore()`, `is_chitchat_or_thanks()`, `is_short_clarification()`, `extract_ticket_problem_text()`, `extract_message_text()`, `extract_image_urls()`, `is_staff_member()`.
- **[`bot/intake.py`](bot/intake.py)**: `parse_ticket_message()`, `normalize_channel_prefix()`, `needs_history_context()`. Извлекает `nickname`, `mode`, `is_bedrock`, `payment_method`, `ip_address` и чистую суть вопроса из анкет `Sinus Tikets` за 0 токенов.
- **[`bot/escalation.py`](bot/escalation.py)**: `is_user_human_transfer()`, `should_force_human_transfer()`, `is_llm_human_transfer()`, `strip_transfer_tag()`. Пре-фильтр сужен только до экстренных тем взлома/кражи аккаунта.
- **[`bot/policy.py`](bot/policy.py)**: `STRUCTURED_RESPONSE_FORMAT`, `parse_agent_response()`, `build_policy_instruction()`, `compute_missing_checklist()`, `decide_post_turn_transition()`, `evaluate_routing_decision()`. Защищает от prompt injection, ведёт сбор чек-листа и управляет переходами состояний в коде.

### AI, база знаний, RAG и изображения
- **[`bot/knowledge.py`](bot/knowledge.py)**: `load_knowledge()`, `validate_item()`, `build_search_text()`, `build_document()`, `build_metadata()`. Поддерживает `.md` (с YAML frontmatter и `<!-- checklist: ... -->`) и `.json` с синонимами и шагами.
- **[`bot/embeddings.py`](bot/embeddings.py)**: `load_embedder()`, `format_embedding_text()`, `embedding_fingerprint()`.
- **[`bot/rag.py`](bot/rag.py)**: `KnowledgeIndex`, `build_fts_index()`, `open_knowledge_index()`. Совмещает точный поиск команд/терминов, `SQLite FTS5` (`kb_fts.sqlite3`) и векторный поиск `ChromaDB`.
- **[`bot/images.py`](bot/images.py)**: `optimize_image_bytes()` — EXIF-поворот, ресайз больших скриншотов в JPEG/PNG, сохранение мелких `<250 КБ` без пережатия, защита от decompression bomb и fallback при отсутствии `Pillow`.
- **[`bot/llm.py`](bot/llm.py)**: `SupportAgent`, `LlmProvider`, `fetch_images_as_base64_async()`. Реализует `agenerate_answer()`, `acompose_reminder()`, `asummarize_ticket()` и синхронные методы, Circuit Breaker и переключение на резервного провайдера.
- **[`bot/incidents.py`](bot/incidents.py)** и **[`bot/prompt.py`](bot/prompt.py)**: управление живыми инцидентами (`data/incidents.md`) и шаблонами промптов (`prompts/*.md`).

### Сервисы и интеграции
- **[`bot/commands.py`](bot/commands.py)**: slash-команды (с русской локализацией) и префиксные дубли: `/stop`, `/start`, `/status`, `/resume_bot`, `/clear_history`, `/summarize`, `/reminders ...`, `/incident ...`, `/model ...`, `/tokens`, `/config reload`, `/ping`, `/help`.
- **[`bot/reminders.py`](bot/reminders.py)**: `ReminderService`, `should_remind()`, `is_in_quiet_hours()`. Напоминает персоналу о забытых тикетах по расписанию с учётом ночного окна тишины и проверкой последних сообщений канала.
- **[`bot/mention_moderation.py`](bot/mention_moderation.py)**: прогрессивные таймауты игрокам за пинги защищённых ролей и пользователей.
- **[`bot/discord_client.py`](bot/discord_client.py)**: `safe_send()`, `send_reminder()`, `reply_private()`, `moderate_ping_spam()`.
- **[`bot/server_api.py`](bot/server_api.py)**: `ServerApiClient` (выключен по умолчанию, включается через `SERVER_API_ENABLED=true`) — read-only клиент с проверкой, что запрашиваемый ник совпадает с владельцем тикета из шапки.

---

## 4. Локальный запуск и проверка

```bash
# 1. Индексация базы знаний (ChromaDB + SQLite FTS5)
python indexer.py

# 2. Запуск бота
python discord_bot.py

# 3. Прогон автотестов
python -m pytest -q

# 4. Офлайн-оценка качества RAG и роутинга (0 токенов)
python scripts/eval_bot.py --failures-only
```

При переиндексации ChromaDB и FTS5 собираются вместе в новом подкаталоге
`generations` каталога базы. После успешной проверки индексатор атомарно
переключает файл `.active-*.json`. Уже запущенные процессы продолжают читать
свою версию. Удалять прежние поколения можно после остановки старых процессов,
сохраняя все каталоги, на которые указывают файлы `.active-*.json`.
