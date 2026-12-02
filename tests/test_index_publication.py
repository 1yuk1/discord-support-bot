import pytest

pytest.importorskip("chromadb")

import indexer
from bot import rag, settings
from bot.index_layout import active_directory, manifest_path


def test_failed_rebuild_keeps_both_previous_indices(tmp_path, monkeypatch):
    from test_indexer_run import FakeEmbedder
    monkeypatch.setattr(settings, "DB_PATH", str(tmp_path))
    monkeypatch.setattr(indexer, "load_embedder", FakeEmbedder)
    monkeypatch.setattr(rag, "load_embedder", FakeEmbedder)
    indexer.main()
    before = manifest_path().read_bytes()
    old_dir = active_directory()
    with monkeypatch.context() as patch:
        def fail(*args):
            raise OSError("no space")
        patch.setattr(indexer, "build_fts_index", fail)
        with pytest.raises(OSError):
            indexer.main()
    assert manifest_path().read_bytes() == before
    assert active_directory() == old_dir
    assert rag.open_knowledge_index()._collection.count() > 0
    monkeypatch.setattr(settings, "EMBEDDING_MODEL", "new-model")
    indexer.main()
    assert active_directory() != old_dir
    assert rag.open_knowledge_index()._collection.metadata["embedding_model"] == "new-model"
