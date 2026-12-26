import numpy as np
import pytest

import picovdb.pico_vdb as pico_vdb
from picovdb.pico_vdb import K_ID, K_VECTOR, PicoVectorDB, _HAS_FAISS


def make_items(n: int, dim: int) -> list[dict]:
    rng = np.random.default_rng(123)
    return [
        {K_ID: f"id{i}", K_VECTOR: rng.random(dim, dtype=np.float32)}
        for i in range(n)
    ]


@pytest.mark.skipif(not _HAS_FAISS, reason="FAISS not available")
def test_explicit_numpy_backend_skips_faiss(tmp_path):
    db = PicoVectorDB(
        embedding_dim=4,
        storage_file=str(tmp_path / "numpy_backend"),
        query_backend="numpy",
    )
    db.upsert(make_items(10, 4))

    res = db.query(np.ones(4, dtype=np.float32), top_k=3)

    assert len(res) == 3
    assert db._engine.state()["last_query_backend"] == "numpy"
    assert db.stats()["faiss_dirty"] is True


@pytest.mark.skipif(not _HAS_FAISS, reason="FAISS not available")
def test_auto_backend_uses_numpy_for_small_candidate_sets(tmp_path):
    db = PicoVectorDB(
        embedding_dim=4,
        storage_file=str(tmp_path / "auto_small"),
        query_backend="auto",
    )
    db.upsert(make_items(10, 4))
    db.rebuild_index()

    db.query(np.ones(4, dtype=np.float32), top_k=3)

    assert db._engine.state()["last_query_backend"] == "numpy"


@pytest.mark.skipif(not _HAS_FAISS, reason="FAISS not available")
def test_auto_backend_uses_faiss_for_large_clean_candidate_sets(tmp_path, monkeypatch):
    monkeypatch.setattr(pico_vdb, "AUTO_FAISS_MIN_CANDIDATES", 4)
    db = PicoVectorDB(
        embedding_dim=4,
        storage_file=str(tmp_path / "auto_large"),
        query_backend="auto",
    )
    db.upsert(make_items(10, 4))
    db.rebuild_index()

    db.query(np.ones(4, dtype=np.float32), top_k=3)

    assert db._engine.state()["last_query_backend"] == "faiss"


@pytest.mark.skipif(not _HAS_FAISS, reason="FAISS not available")
def test_manual_faiss_policy_auto_query_avoids_rebuild(tmp_path):
    db = PicoVectorDB(
        embedding_dim=4,
        storage_file=str(tmp_path / "manual_auto"),
        query_backend="auto",
        faiss_rebuild_policy="manual",
    )
    db.upsert(make_items(10, 4))

    res = db.query(np.ones(4, dtype=np.float32), top_k=3)

    assert len(res) == 3
    assert db._engine.state()["last_query_backend"] == "numpy"
    assert db.stats()["faiss_dirty"] is True


@pytest.mark.skipif(not _HAS_FAISS, reason="FAISS not available")
def test_manual_faiss_policy_forced_faiss_requires_rebuild(tmp_path):
    db = PicoVectorDB(
        embedding_dim=4,
        storage_file=str(tmp_path / "manual_forced"),
        faiss_rebuild_policy="manual",
    )
    db.upsert(make_items(10, 4))

    with pytest.raises(RuntimeError, match="FAISS index is dirty"):
        db.query(np.ones(4, dtype=np.float32), top_k=3, query_backend="faiss")

    db.rebuild_index()
    res = db.query(np.ones(4, dtype=np.float32), top_k=3, query_backend="faiss")
    assert len(res) == 3
    assert db._engine.state()["last_query_backend"] == "faiss"


@pytest.mark.skipif(not _HAS_FAISS, reason="FAISS not available")
def test_eager_faiss_policy_rebuilds_on_mutation(tmp_path):
    db = PicoVectorDB(
        embedding_dim=4,
        storage_file=str(tmp_path / "eager"),
        faiss_rebuild_policy="eager",
    )

    db.upsert(make_items(8, 4))

    assert db.stats()["faiss_dirty"] is False
    assert db._engine.state()["faiss_ntotal"] == db.count()


@pytest.mark.skipif(not _HAS_FAISS, reason="FAISS not available")
def test_stats_expose_query_backend_policy_and_dirty_state(tmp_path):
    db = PicoVectorDB(
        embedding_dim=4,
        storage_file=str(tmp_path / "stats_policy"),
        query_backend="auto",
        faiss_rebuild_policy="manual",
    )
    db.upsert(make_items(2, 4))

    stats = db.stats()

    assert stats["query_backend"] == "auto"
    assert stats["faiss_rebuild_policy"] == "manual"
    assert stats["faiss_dirty"] is True
