#!/bin/bash
# Запуск бота: подготовка каталогов, настройки, база знаний.
#
# Этот файл лежит в репозитории и обновляется автообновлением, поэтому его
# правки применяются после обычного рестарта, без пересборки образа.
set -euo pipefail

cd /home/container

export HF_HOME=/home/container/model_cache
# TRANSFORMERS_CACHE устарел в пользу HF_HOME и вызывает предупреждение.
unset TRANSFORMERS_CACHE 2>/dev/null || true

# data/ хранит то, что бот пишет сам (инциденты). Автообновление этот каталог
# не трогает, в отличие от bot/, prompts/ и knowledge/.
mkdir -p chroma_db logs logs/active logs/archives model_cache data

# ── Настройки ────────────────────────────────────────────────────────────────
# Файл создаётся только при первом старте. Дальше он принадлежит пользователю:
# правки в settings.toml переживают рестарт. Пересоздать — удалить файл или
# задать SETTINGS_FORCE_REGENERATE=true.
echo "Проверка settings.toml..."
if ! python scripts/generate_settings.py; then
    echo "" >&2
    echo "Бот не запущен: проблема с settings.toml." >&2
    echo "Причина указана выше. Исправьте и перезапустите." >&2
    exit 1
fi

if [ ! -f "settings.toml" ]; then
    echo "Бот не запущен: settings.toml не появился после генерации." >&2
    exit 1
fi

# ── База знаний ──────────────────────────────────────────────────────────────
echo "Проверка базы знаний ChromaDB..."
if python indexer.py --if-needed; then
    :
else
    exit_code=$?
    if [ "$exit_code" != "2" ]; then
        exit "$exit_code"
    fi
    echo "Автоиндексация отключена, использую текущую базу"
fi

echo "Запуск бота..."
exec python discord_bot.py
