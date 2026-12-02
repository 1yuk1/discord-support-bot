"""Publish a matching Chroma and FTS pair with one atomic pointer update."""

import hashlib
import json
from pathlib import Path
from uuid import UUID

from bot import settings


def manifest_path() -> Path:
    key = hashlib.sha256(settings.CHROMA_COLLECTION_NAME.encode()).hexdigest()[:20]
    return Path(settings.DB_PATH) / f".active-{key}.json"


def active_directory() -> Path:
    manifest = manifest_path()
    if not manifest.exists():
        return manifest.parent  # Existing installations store both indices here.
    generation = UUID(hex=json.loads(manifest.read_text(encoding="utf-8"))["generation"]).hex
    return manifest.parent / "generations" / generation


def input_signature() -> str:
    digest = hashlib.sha256()
    config = [settings.EMBEDDING_MODEL, settings.EMBEDDING_MODEL_TYPE,
              settings.CHROMA_COLLECTION_NAME, settings.CHROMA_DISTANCE_METRIC,
              settings.TEMPLATE_VARS, str(settings.KNOWLEDGE_DIR)]
    digest.update(json.dumps(config, sort_keys=True).encode())
    base = Path(__file__).resolve().parents[1]
    paths = [base / name for name in ("indexer.py", "bot/index_layout.py", "bot/knowledge.py",
                                       "bot/embeddings.py", "bot/text_utils.py", "bot/rag.py")]
    knowledge = Path(settings.KNOWLEDGE_DIR)
    if knowledge.is_dir():
        paths.extend(sorted(p for p in knowledge.iterdir() if p.is_file() and p.suffix in (".json", ".md")))
    for path in paths:
        digest.update(path.name.encode())
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()
