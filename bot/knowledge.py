"""Загрузка, валидация и подготовка базы знаний из knowledge/*.md и knowledge/*.json.

Поддерживает два равноправных формата:
1. Markdown (.md) — человекочитаемые статьи с опциональной YAML-шапкой (`--- ... ---`)
   и inline-метаданными секций (`<!-- checklist: nickname, mode -->`, `<!-- synonyms: ... -->`).
2. JSON (.json) — структурированный формат со списками `synonyms`, `steps`, `diagnostics`
   и опциональным `checklist` для управляемого сбора данных перед передачей человеку.
"""

from collections import defaultdict
import json
from pathlib import Path
import re

from bot import settings
from bot.text_utils import apply_templates, find_unknown_placeholders

ALLOWED_PRIORITIES = ("low", "medium", "high")
_LIST_OF_STR_FIELDS = ("diagnostics", "steps")
_FRONTMATTER_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.DOTALL)
_HTML_META_RE = re.compile(r"<!--\s*([a-zA-Z0-9_]+)\s*:\s*(.*?)\s*-->")


class KnowledgeError(Exception):
    """Ошибка в содержимом базы знаний."""


def _slugify(text: str) -> str:
    """Генерирует безопасный slug для идентификатора секции."""
    slug = re.sub(r"[^\w\-_]", "_", text.lower().strip())
    slug = re.sub(r"_+", "_", slug).strip("_")
    return slug[:50] or "section"


def _parse_simple_frontmatter(raw_block: str) -> dict:
    """Парсит плоский YAML frontmatter (строки, булевы, списки `[a, b]` или `- item`) без внешних пакетов."""
    meta: dict = {}
    current_list_key: str | None = None

    for raw_line in raw_block.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("- ") and current_list_key:
            val = line[2:].strip().strip("'\"")
            if val:
                meta.setdefault(current_list_key, []).append(val)
            continue

        current_list_key = None
        if ":" not in line:
            continue
        key, raw_val = line.split(":", 1)
        key = key.strip()
        val_str = raw_val.strip()

        if not val_str:
            current_list_key = key
            meta[key] = []
        elif val_str.startswith("[") and val_str.endswith("]"):
            inner = val_str[1:-1].strip()
            meta[key] = [
                part.strip().strip("'\"")
                for part in inner.split(",")
                if part.strip().strip("'\"")
            ] if inner else []
        elif val_str.lower() in ("true", "yes"):
            meta[key] = True
        elif val_str.lower() in ("false", "no"):
            meta[key] = False
        else:
            meta[key] = val_str.strip("'\"")

    return meta


def _extract_checklist(item: dict) -> list[str]:
    for_llm = item.get("for_llm") if isinstance(item.get("for_llm"), dict) else {}
    raw = item.get("checklist") if "checklist" in item else for_llm.get("checklist", [])
    if isinstance(raw, str):
        return [p.strip() for p in raw.split(",") if p.strip()]
    if isinstance(raw, list):
        return [str(p).strip() for p in raw if str(p).strip()]
    return []


def validate_item(item: dict, source: str) -> None:
    """Проверяет структуру блока. Падает с понятным сообщением при ошибке."""
    item_id = item.get("id", "<без id>")
    prefix = f"{source}: блок '{item_id}'"

    if not isinstance(item.get("id"), str) or not item["id"].strip():
        raise KnowledgeError(f"{prefix} — id должен быть непустой строкой")
    if not isinstance(item.get("question"), str) or not item["question"].strip():
        raise KnowledgeError(f"{prefix} — question должен быть непустой строкой")
    if not isinstance(item.get("category"), str) or not item["category"].strip():
        raise KnowledgeError(f"{prefix} — category должен быть непустой строкой")

    synonyms = item.get("synonyms", [])
    if not isinstance(synonyms, list) or not all(isinstance(v, str) for v in synonyms):
        raise KnowledgeError(f"{prefix} — synonyms должен быть списком строк")

    if "checklist" in item:
        cl = item["checklist"]
        if not isinstance(cl, list) or not all(isinstance(v, str) and v.strip() for v in cl):
            raise KnowledgeError(f"{prefix} — checklist должен быть списком непустых строк")

    priority = item.get("priority", "medium")
    if priority not in ALLOWED_PRIORITIES:
        raise KnowledgeError(
            f"{prefix} — priority='{priority}', допустимо только {ALLOWED_PRIORITIES}"
        )

    for_llm = item.get("for_llm")
    content = item.get("content")

    if for_llm is None and not content:
        raise KnowledgeError(f"{prefix} — нужен либо for_llm, либо content (Markdown)")

    if for_llm is not None:
        if not isinstance(for_llm, dict):
            raise KnowledgeError(f"{prefix} — for_llm должен быть объектом")

        if (
            not str(for_llm.get("quick_answer", "")).strip()
            and not str(for_llm.get("full_solution", "")).strip()
            and not content
        ):
            raise KnowledgeError(
                f"{prefix} — нужен хотя бы один из for_llm.quick_answer / for_llm.full_solution"
            )

        for field in _LIST_OF_STR_FIELDS:
            value = for_llm.get(field, [])
            if not isinstance(value, list) or not all(isinstance(entry, str) for entry in value):
                raise KnowledgeError(f"{prefix} — for_llm.{field} должен быть списком строк")


def _check_placeholders(item: dict | str, source: str) -> None:
    """Ловит опечатки в {SERVER_*}: без проверки они уезжают игроку как есть."""
    unknown: set[str] = set()

    def walk(value) -> None:
        if isinstance(value, str):
            unknown.update(find_unknown_placeholders(value, settings.TEMPLATE_VARS))
        elif isinstance(value, list):
            for entry in value:
                walk(entry)
        elif isinstance(value, dict):
            for entry in value.values():
                walk(entry)

    walk(item)
    if unknown:
        name = item.get("id") if isinstance(item, dict) else source
        raise KnowledgeError(
            f"{source}: '{name}' — неизвестные подстановки "
            f"{sorted(unknown)}. Доступны: {sorted(settings.TEMPLATE_VARS)}"
        )


def _parse_markdown_file(path: Path) -> list[dict]:
    """Парсит Markdown-файл (с опциональным YAML frontmatter и HTML-метаданными секций)."""
    try:
        raw_text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise KnowledgeError(f"Не удалось прочитать {path.name}: {exc}") from exc

    _check_placeholders(raw_text, path.name)
    text = apply_templates(raw_text, settings.TEMPLATE_VARS).strip()
    if not text:
        return []

    file_meta: dict = {}
    fm_match = _FRONTMATTER_RE.match(text)
    if fm_match:
        file_meta = _parse_simple_frontmatter(fm_match.group(1))
        text = text[fm_match.end():].strip()
        if not text:
            return []

    lines = text.splitlines()
    doc_title = str(file_meta.get("title") or path.stem.replace("_", " ").title())
    category = str(file_meta.get("category") or path.stem.lower())
    default_priority = str(file_meta.get("priority") or "medium")
    file_synonyms = file_meta.get("synonyms") if isinstance(file_meta.get("synonyms"), list) else []
    file_checklist = file_meta.get("checklist") if isinstance(file_meta.get("checklist"), list) else []

    for line in lines:
        if line.startswith("# "):
            doc_title = line[2:].strip()
            break

    sections: list[tuple[str, str]] = []
    current_title = doc_title
    current_lines: list[str] = []

    for line in lines:
        if line.startswith("## "):
            if current_lines and "\n".join(current_lines).strip():
                sections.append((current_title, "\n".join(current_lines).strip()))
            current_title = line[3:].strip()
            current_lines = []
        elif not (line.startswith("# ") and not current_lines and current_title == doc_title):
            current_lines.append(line)

    if current_lines and "\n".join(current_lines).strip():
        sections.append((current_title, "\n".join(current_lines).strip()))

    if not sections:
        sections = [(doc_title, text)]

    items: list[dict] = []
    for idx, (title, raw_section_content) in enumerate(sections, 1):
        sec_meta: dict[str, str] = {}
        for m_key, m_val in _HTML_META_RE.findall(raw_section_content):
            sec_meta[m_key.strip().lower()] = m_val.strip()
        content = _HTML_META_RE.sub("", raw_section_content).strip()

        slug = _slugify(title)
        explicit_id = sec_meta.get("id") or (str(file_meta["id"]) if len(sections) == 1 and file_meta.get("id") else "")
        item_id = explicit_id or (f"{category}_{slug}" if len(sections) > 1 else category)
        if len(sections) > 1 and not explicit_id and item_id in [it["id"] for it in items]:
            item_id = f"{item_id}_{idx}"

        if "requires_human" in sec_meta:
            transfer_needed = sec_meta["requires_human"].lower() in ("true", "1", "yes")
        elif len(sections) == 1 and ("requires_human" in file_meta or "transfer_to_human" in file_meta):
            transfer_needed = bool(file_meta.get("requires_human", file_meta.get("transfer_to_human")))
        else:
            transfer_needed = (
                "[transfer_to_human]" in content.lower()
                or "передать старшему специалисту" in content.lower()
                or "передать человеку" in content.lower()
            )

        sec_checklist = (
            [p.strip() for p in sec_meta["checklist"].split(",") if p.strip()]
            if "checklist" in sec_meta
            else list(file_checklist)
        )
        sec_synonyms = (
            [p.strip() for p in sec_meta["synonyms"].split(",") if p.strip()]
            if "synonyms" in sec_meta
            else (list(file_synonyms) if len(sections) == 1 else [])
        )
        sec_priority = sec_meta.get("priority", default_priority)

        item = {
            "id": item_id,
            "question": title,
            "synonyms": sec_synonyms,
            "checklist": sec_checklist,
            "category": category,
            "priority": sec_priority,
            "content": content,
            "for_llm": {
                "problem": title,
                "quick_answer": content[:300].strip(),
                "full_solution": content,
                "transfer_to_human": transfer_needed,
                "checklist": sec_checklist,
            },
        }
        items.append(item)

    return items


def load_knowledge(directory: str | Path | None = None) -> list[dict]:
    """Читает все Markdown (.md) и JSON (.json) файлы базы знаний, валидирует и подставляет переменные."""
    knowledge_dir = Path(directory or settings.KNOWLEDGE_DIR)
    if not knowledge_dir.is_dir():
        raise KnowledgeError(f"Директория базы знаний не найдена: {knowledge_dir}")

    json_files = sorted(knowledge_dir.glob("*.json"))
    md_files = sorted(knowledge_dir.glob("*.md"))

    if not json_files and not md_files:
        raise KnowledgeError(f"В директории базы знаний нет .md или .json файлов: {knowledge_dir}")

    items: list[dict] = []
    seen_ids: dict[str, str] = {}

    for path in md_files:
        md_items = _parse_markdown_file(path)
        for item in md_items:
            validate_item(item, path.name)
            item_id = item["id"]
            if item_id in seen_ids:
                raise KnowledgeError(
                    f"Дубликат id '{item_id}': {path.name} и {seen_ids[item_id]}"
                )
            seen_ids[item_id] = path.name
            items.append(item)

    for path in json_files:
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, json.JSONDecodeError) as exc:
            raise KnowledgeError(f"Не удалось прочитать {path.name}: {exc}") from exc

        if not isinstance(data, list):
            raise KnowledgeError(f"{path.name}: ожидается JSON-массив объектов")

        for raw_item in data:
            if not isinstance(raw_item, dict):
                raise KnowledgeError(f"{path.name}: каждый элемент должен быть объектом")

            _check_placeholders(raw_item, path.name)
            item = apply_templates(raw_item, settings.TEMPLATE_VARS)
            checklist = _extract_checklist(item)
            if checklist:
                item["checklist"] = checklist
            validate_item(item, path.name)

            item_id = item["id"]
            if item_id in seen_ids:
                raise KnowledgeError(
                    f"Дубликат id '{item_id}': {path.name} и {seen_ids[item_id]}"
                )
            seen_ids[item_id] = path.name
            items.append(item)

    return items


def build_search_text(item: dict) -> str:
    """Текст, который векторизуется и индексируется в FTS5."""
    parts: list[str] = [item.get("question", "")]

    synonyms = item.get("synonyms", [])
    if synonyms:
        parts.append(" ".join(synonyms))

    if item.get("content"):
        parts.append(item["content"])
    else:
        for_llm = item.get("for_llm", {})
        if for_llm.get("problem") and for_llm["problem"] != item.get("question"):
            parts.append(for_llm["problem"])
        if for_llm.get("quick_answer"):
            parts.append(for_llm["quick_answer"])
        if for_llm.get("full_solution") and for_llm["full_solution"] != for_llm.get("quick_answer"):
            parts.append(for_llm["full_solution"])
        if for_llm.get("steps"):
            parts.append(" ".join(for_llm["steps"]))
        if for_llm.get("diagnostics"):
            parts.append(" ".join(for_llm["diagnostics"]))

    cleaned = [part.strip() for part in parts if part and part.strip()]
    return ". ".join(cleaned)[:2200]


def build_document(item: dict) -> str:
    """Компактный Markdown-документ для контекста LLM без лишнего дублирования токенов."""
    if item.get("content"):
        return f"# {item['question']}\n\n{item['content']}"

    for_llm = item.get("for_llm", {})
    sections = [f"## Проблема\n{for_llm.get('problem') or item['question']}"]

    if for_llm.get("diagnostics"):
        sections.append(
            "\n## Диагностика\n" + "\n".join(f"- {entry}" for entry in for_llm["diagnostics"])
        )

    quick = str(for_llm.get("quick_answer") or "").strip()
    full = str(for_llm.get("full_solution") or "").strip()
    steps = for_llm.get("steps") or []

    if quick:
        sections.append(f"\n## Быстрый ответ\n{quick}")
    if full and full.lower() != quick.lower():
        if not (steps and len(quick) > 80 and len(full) <= len(quick) * 1.25):
            sections.append(f"\n## Полное решение\n{full}")
    if steps:
        sections.append("\n## Инструкция по шагам\n" + "\n".join(steps))
    if for_llm.get("immediate_action") and not steps and not quick:
        sections.append(f"\n## Следующее действие\n{for_llm['immediate_action']}")

    return "\n".join(sections)


def build_metadata(item: dict) -> dict:
    for_llm = item.get("for_llm", {})
    checklist = _extract_checklist(item)
    return {
        "id": item["id"],
        "question": item["question"],
        "category": item.get("category", "unknown"),
        "priority": item.get("priority", "medium"),
        "transfer_to_human": bool(for_llm.get("transfer_to_human", False)),
        "checklist": ",".join(checklist),
    }


def find_synonym_conflicts(knowledge_base: list[dict]) -> dict[str, list[str]]:
    """Синонимы, ведущие в несколько блоков."""
    owners: dict[str, list[str]] = defaultdict(list)
    for item in knowledge_base:
        for synonym in item.get("synonyms", []):
            key = synonym.lower().strip()
            if key and item["id"] not in owners[key]:
                owners[key].append(item["id"])
    return {synonym: ids for synonym, ids in sorted(owners.items()) if len(ids) > 1}


def count_by_category(knowledge_base: list[dict]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for item in knowledge_base:
        category = item.get("category", "unknown")
        counts[category] = counts.get(category, 0) + 1
    return dict(sorted(counts.items()))
