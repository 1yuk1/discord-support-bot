"""Поиск по базе знаний: гибридный (ChromaDB векторы + SQLite FTS5 BM25 + точные команды/термины)."""

from __future__ import annotations

import json
from pathlib import Path
import re
import sqlite3

from bot import settings
from bot.index_layout import active_directory
from bot.embeddings import MODE_QUERY, format_embedding_text, load_embedder
from bot.intake import normalize_channel_prefix
from bot.knowledge import build_document, build_metadata, build_search_text, load_knowledge
from bot.logging_setup import log_exception, logger
from bot.text_utils import query_variants

FTS_FILENAME = "kb_fts.sqlite3"

# Высокосигнальные технические термины, которые стоит дополнительно искать по точному вхождению.
_EXACT_TECH_TERMS: tuple[str, ...] = (
    "tracert",
    "traceroute",
    "getsockopt",
    "birdflop",
    "customtag",
    "plasmo",
    "easydonate",
    "boosty",
    "bedrock",
    "x-ray",
    "чсп",
    "anydesk",
    "rudesk",
    "wireshark",
    "zapret",
    "litematica",
    "freecam",
    "accurateblockplacement",
    "2ip",
)

_STOPWORDS_RU_EN = frozenset({
    "как", "что", "где", "это", "или", "для", "при", "под", "над", "про", "без",
    "если", "мне", "меня", "мой", "моя", "мои", "ваш", "вас", "нам", "нас",
    "его", "её", "она", "они", "оно", "тут", "там", "вот", "уже", "еще", "ещё",
    "есть", "было", "будет", "быть", "можно", "нужно", "надо", "очень", "почему",
    "сервер", "сервере", "сервера", "игрок", "помогите", "помощь", "привет", "здравствуйте",
    "the", "and", "for", "with", "how", "what", "why", "can", "you", "help", "server",
})


def _normalize_fts_text(text: str) -> str:
    cleaned = (text or "").lower().replace("ё", "е")
    tokens = re.findall(r"[a-zа-я0-9_/-]{2,}", cleaned)
    return " ".join(tokens)


def _tokenize_for_rerank(text: str) -> set[str]:
    """Извлекает значимые лексемы/корни (3+ символа) для лексического буста."""
    words = re.findall(r"[a-zA-Zа-яА-ЯёЁ0-9_/-]{3,}", (text or "").lower().replace("ё", "е"))
    stems: set[str] = set()
    for word in words:
        if word in _STOPWORDS_RU_EN:
            continue
        stems.add(word)
        if len(word) >= 6:
            stems.add(word[:5])
    return stems


def _lexical_overlap_boost(query_tokens: set[str], doc_text: str) -> float:
    """Возвращает бонус к релевантности [0.0 .. 0.12] за совпадение ключевых слов."""
    if not query_tokens or not doc_text:
        return 0.0
    doc_lower = doc_text.lower().replace("ё", "е")
    hits = sum(1 for tok in query_tokens if tok in doc_lower)
    ratio = hits / max(len(query_tokens), 1)
    return min(ratio * 0.12, 0.12)


def build_fts_index(knowledge_base: list[dict], fts_db_path: str | Path) -> Path:
    """Атомарно собирает лексический индекс SQLite FTS5 рядом с ChromaDB."""
    target = Path(fts_db_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(".sqlite3.tmp")
    tmp_path.unlink(missing_ok=True)

    conn = sqlite3.connect(str(tmp_path))
    try:
        with conn:
            conn.execute(
                """
                CREATE VIRTUAL TABLE kb_fts USING fts5(
                    id UNINDEXED,
                    document UNINDEXED,
                    metadata_json UNINDEXED,
                    title,
                    synonyms,
                    body,
                    tokenize='unicode61'
                )
                """
            )
            for item in knowledge_base:
                doc = build_document(item)
                meta = build_metadata(item)
                title = _normalize_fts_text(item.get("question", ""))
                syns = _normalize_fts_text(" ".join(item.get("synonyms", [])))
                body = _normalize_fts_text(build_search_text(item))
                conn.execute(
                    "INSERT INTO kb_fts(id, document, metadata_json, title, synonyms, body) VALUES (?, ?, ?, ?, ?, ?)",
                    (item["id"], doc, json.dumps(meta, ensure_ascii=False), title, syns, body),
                )
    finally:
        conn.close()

    tmp_path.replace(target)
    return target


class KnowledgeIndexError(Exception):
    """База знаний недоступна или несовместима с текущей моделью."""


class KnowledgeIndex:
    """Гибридная обёртка над коллекцией ChromaDB, эмбеддером и лексическим индексом FTS5."""

    def __init__(self, collection, embedder, fts_db_path: str | Path | None = None) -> None:
        self._collection = collection
        self._embedder = embedder
        self._fts_db_path = Path(fts_db_path) if fts_db_path else None

    @property
    def collection_name(self) -> str:
        return getattr(self._collection, "name", settings.CHROMA_COLLECTION_NAME)

    def _find_keyword_matches(self, query: str, limit: int = 2) -> list[tuple[str, dict]]:
        """Ищет документы по точным ключевым словам (/cmd и технические термины) в Chroma."""
        commands = re.findall(r"/[a-zA-Z0-9_]+", query)
        lower_query = (query or "").lower()
        terms: list[str] = [cmd.lower() for cmd in commands]
        for tech in _EXACT_TECH_TERMS:
            if tech in lower_query and tech not in terms:
                terms.append(tech)

        matches: list[tuple[str, dict]] = []
        seen: set[str] = set()

        for term in terms:
            try:
                results = self._collection.get(
                    where_document={"$contains": term},
                    limit=max(16, limit * 4),
                )
                docs = results.get("documents") or []
                metas = results.get("metadatas") or [{} for _ in docs]
                for idx, doc in enumerate(docs):
                    meta = metas[idx] if idx < len(metas) and isinstance(metas[idx], dict) else {}
                    if doc and doc not in seen:
                        seen.add(doc)
                        matches.append((doc, meta))
                        logger.info("RAG Гибридный поиск: точное совпадение по '%s'", term)
            except Exception as exc:
                logger.debug("Ошибка поиска по ключевому слову %s: %s", term, exc)

        return matches

    def _find_fts_matches(self, variants: list[str], limit: int = 4) -> list[tuple[float, str, dict]]:
        """Ищет кандидатов по префиксному BM25 в SQLite FTS5."""
        if self._fts_db_path is None or not self._fts_db_path.exists():
            return []

        tokens: list[str] = []
        for var in variants:
            for tok in re.findall(r"[a-zа-я0-9]{3,}", var.lower().replace("ё", "е")):
                if tok in _STOPWORDS_RU_EN:
                    continue
                stem = tok[:5] if len(tok) >= 6 else tok
                if stem not in tokens:
                    tokens.append(stem)

        if not tokens:
            return []

        fts_expr = " OR ".join(f'"{t}"*' for t in tokens[:10])
        hits: list[tuple[float, str, dict]] = []
        try:
            with sqlite3.connect(str(self._fts_db_path)) as conn:
                rows = conn.execute(
                    """
                    SELECT document, metadata_json, bm25(kb_fts, 0.0, 0.0, 0.0, 3.0, 2.5, 1.0) AS rank
                    FROM kb_fts
                    WHERE kb_fts MATCH ?
                    ORDER BY rank
                    LIMIT ?
                    """,
                    (fts_expr, limit),
                ).fetchall()
            for pos, (doc, meta_json, bm25_val) in enumerate(rows):
                raw_strength = max(0.0, -float(bm25_val))
                try:
                    meta = json.loads(meta_json or "{}")
                except json.JSONDecodeError:
                    meta = {}
                norm_score = min(0.88, 0.62 + min(raw_strength * 0.03, 0.22) + (0.04 / (pos + 1)))
                hits.append((norm_score, doc, meta if isinstance(meta, dict) else {}))
        except sqlite3.Error as exc:
            logger.debug("Ошибка чтения индекса FTS5: %s", exc)

        return hits

    @staticmethod
    def _category_bonus(channel_name: str, meta: dict) -> float:
        """Мягкий бонус за совпадение префикса канала donate-* с категорией статьи."""
        if not channel_name or not isinstance(meta, dict):
            return 0.0
        prefix = normalize_channel_prefix(channel_name)
        cat = str(meta.get("category") or "").lower()
        if prefix == "donate" and ("donate" in cat or "custom_titles" in cat):
            return 0.06
        return 0.0

    def search_with_metadata(
        self,
        query: str,
        top_k: int | None = None,
        threshold: float | None = None,
        channel_name: str = "",
    ) -> tuple[str, list[dict]]:
        """Возвращает `(контекст_для_LLM, список_метаданных_выбранных_статей)`."""
        limit = top_k or settings.SEARCH_TOP_K
        max_dist = threshold if threshold is not None else settings.CHROMA_DISTANCE_THRESHOLD
        variants = query_variants(query)
        fetch_k = max(limit * 3, 6)

        # doc -> (best_score, metadata)
        candidates_by_doc: dict[str, tuple[float, dict]] = {}

        query_lower = query.lower()
        exact_terms = {word.lower() for word in re.findall(r"/[a-zA-Z0-9_]+", query)}
        exact_terms.update(term for term in _EXACT_TECH_TERMS if term in query_lower)

        def upsert_candidate(score: float, doc: str, meta: dict) -> None:
            if not doc:
                return
            adj_score = score + self._category_bonus(channel_name, meta)
            title = str(meta.get("question", "")).lower()
            if any(re.search(r"(?<!\w)" + re.escape(term) + r"(?!\w)", title) for term in exact_terms):
                adj_score += 0.35
            prev = candidates_by_doc.get(doc)
            if prev is None or adj_score > prev[0]:
                merged_meta = meta if meta else (prev[1] if prev else {})
                candidates_by_doc[doc] = (adj_score, merged_meta)

        # 1. Точные совпадения команд (/cmd) и технических терминов
        if settings.ENABLE_HYBRID_SEARCH:
            for doc, meta in self._find_keyword_matches(query, limit=limit):
                upsert_candidate(0.86, doc, meta)

        # 2. Лексический поиск SQLite FTS5 (BM25 по синонимам, заголовкам и русским основам)
        if settings.ENABLE_HYBRID_SEARCH:
            for fts_score, doc, meta in self._find_fts_matches(variants, limit=max(limit * 2, 4)):
                upsert_candidate(fts_score, doc, meta)

        # 3. Семантический векторный поиск в ChromaDB
        query_tokens = _tokenize_for_rerank(" ".join(variants))
        succeeded = 0
        for variant in variants:
            try:
                embedding = self._embedder.encode(
                    format_embedding_text(variant, MODE_QUERY),
                    normalize_embeddings=True,
                ).tolist()
                results = self._collection.query(
                    query_embeddings=[embedding],
                    n_results=fetch_k,
                    include=["documents", "metadatas", "distances"],
                )
            except Exception as exc:
                log_exception(
                    "Ошибка варианта поиска в ChromaDB", exc, variant_preview=variant[:200]
                )
                continue

            succeeded += 1
            documents = (results.get("documents") or [[]])[0] or []
            metadatas = (results.get("metadatas") or [[]])[0] or []
            distances = (results.get("distances") or [[]])[0] or []

            for doc, meta, dist in zip(documents, metadatas, distances):
                meta_dict = meta if isinstance(meta, dict) else {}
                doc_id = meta_dict.get("id", "unknown")
                logger.info(
                    "RAG кандидат | id=%s | distance=%.4f | max_threshold=%.2f",
                    doc_id,
                    dist,
                    max_dist,
                )
                if dist > max_dist:
                    logger.info("RAG кандидат %s отклонён: distance %.4f > %.2f", doc_id, dist, max_dist)
                    continue

                boost = _lexical_overlap_boost(query_tokens, doc)
                score = (1.0 - float(dist)) + boost
                upsert_candidate(score, doc, meta_dict)

        if succeeded == 0 and not candidates_by_doc:
            raise KnowledgeIndexError("Ни один вариант поиска не выполнился")

        ranked = sorted(candidates_by_doc.items(), key=lambda item: item[1][0], reverse=True)[:limit]
        selected_docs = [doc for doc, _ in ranked]
        selected_metas = [meta for _, (_, meta) in ranked]
        return "\n\n".join(selected_docs), selected_metas

    def search(self, query: str, top_k: int | None = None, threshold: float | None = None) -> str:
        """Ищет релевантные блоки и возвращает их как единый контекст (совместимый интерфейс)."""
        text, _ = self.search_with_metadata(query, top_k=top_k, threshold=threshold)
        return text


def _verify_embedding_compatibility(collection) -> None:
    """Сверяет модель, которой собрана база, с текущей моделью бота."""
    metadata = getattr(collection, "metadata", None) or {}
    indexed_model = metadata.get("embedding_model")

    if not indexed_model:
        logger.warning(
            "В коллекции '%s' нет отпечатка модели — база собрана старой версией "
            "индексатора. Переиндексируйте её, чтобы включить проверку совместимости.",
            getattr(collection, "name", "?"),
        )
        return

    if indexed_model == settings.EMBEDDING_MODEL:
        logger.info("Модель эмбеддингов совпадает с базой: %s", indexed_model)
        return

    message = (
        f"База знаний собрана моделью '{indexed_model}', а бот запущен с "
        f"'{settings.EMBEDDING_MODEL}'. Векторы несовместимы, поиск будет "
        f"возвращать нерелевантные блоки. Требуется переиндексация: python indexer.py"
    )
    if settings.STRICT_EMBEDDING_CHECK:
        raise KnowledgeIndexError(message)
    logger.warning("%s (проверка отключена в конфиге)", message)


def open_knowledge_index() -> KnowledgeIndex:
    """Подключается к ChromaDB, проверяет FTS5-индекс и загружает модель эмбеддингов."""
    import chromadb

    logger.info("Подключение к ChromaDB: %s", settings.DB_PATH)
    try:
        directory = active_directory()
        client = chromadb.PersistentClient(path=str(directory))
    except Exception as exc:
        raise KnowledgeIndexError(f"Не удалось открыть ChromaDB в {settings.DB_PATH}: {exc}") from exc

    available = []
    try:
        available = [item.name for item in client.list_collections()]
    except Exception as exc:
        log_exception("Не удалось получить список коллекций ChromaDB", exc)

    if settings.CHROMA_COLLECTION_NAME not in available:
        raise KnowledgeIndexError(
            f"Коллекция '{settings.CHROMA_COLLECTION_NAME}' не найдена в {settings.DB_PATH}. "
            f"Доступны: {available or 'ни одной'}. Запустите индексацию: python indexer.py"
        )

    collection = client.get_collection(settings.CHROMA_COLLECTION_NAME)
    _verify_embedding_compatibility(collection)

    fts_path = directory / FTS_FILENAME
    if not fts_path.exists():
        try:
            kb_items = load_knowledge()
            build_fts_index(kb_items, fts_path)
            logger.info("Собран отсутствующий лексический индекс FTS5: %s", fts_path)
        except Exception as exc:
            logger.warning("Не удалось собрать FTS5-индекс на лету (%s), работаем на векторах", exc)

    try:
        total = collection.count()
    except Exception:
        total = -1
    logger.info(
        "База знаний подключена | коллекция=%s | блоков=%s | fts5=%s",
        settings.CHROMA_COLLECTION_NAME,
        total if total >= 0 else "?",
        fts_path.exists(),
    )

    logger.info("Загрузка модели эмбеддингов: %s", settings.EMBEDDING_MODEL)
    try:
        embedder = load_embedder()
    except Exception as exc:
        raise KnowledgeIndexError(
            f"Не удалось загрузить модель '{settings.EMBEDDING_MODEL}': {exc}"
        ) from exc

    return KnowledgeIndex(collection, embedder, fts_db_path=fts_path)
