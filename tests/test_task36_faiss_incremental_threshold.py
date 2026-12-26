import numpy as np
import pytest

from picovdb.pico_vdb import PicoVectorDB, _HAS_FAISS, K_VECTOR, K_ID


@pytest.mark.skipif(not _HAS_FAISS, reason="FAISS not available")
def test_faiss_incremental_vs_full_threshold(tmp_path):
    base = str(tmp_path / "faiss_thr")
    # Use a moderate threshold for clear split
    db = PicoVectorDB(
        embedding_dim=8, storage_file=base, faiss_incremental_threshold_ratio=0.2
    )

    # Insert 40 vectors
    items = [
        {K_VECTOR: np.random.rand(8).astype(np.float32), K_ID: f"id{i}"}
        for i in range(40)
    ]
    db.upsert(items)

    # First query builds index (full)
    _ = db.query(np.random.rand(8).astype(np.float32), top_k=5)
    assert db._engine.state()["faiss_rebuild_mode"] == "full"

    def add(first, count):
        db.upsert(
            [
                {K_VECTOR: np.random.rand(8).astype(np.float32), K_ID: f"id{i}"}
                for i in range(first, first + count)
            ]
        )
        _ = db.query(np.random.rand(8).astype(np.float32), top_k=5)
        assert db._engine.state()["faiss_ntotal"] == db.count()
        return db._engine.state()["faiss_rebuild_mode"]

    # Few new rows (1/40 <= 0.2) are added to the existing index
    assert add(40, 1) == "incremental"
    # Many (12/41 > 0.2) trigger a full rebuild
    assert add(41, 12) == "full"
    # Replacing a row does too, however few: HNSW cannot remove the old entry
    assert add(53, 1) == "incremental"
    assert add(0, 1) == "full"


@pytest.mark.skipif(not _HAS_FAISS, reason="FAISS not available")
@pytest.mark.parametrize("policy", ["lazy", "eager"])
def test_small_delete_keeps_other_rows_searchable(tmp_path, policy):
    """Up to 0.2.2 this emptied the index, so queries found nothing."""
    db = PicoVectorDB(
        embedding_dim=8, storage_file=str(tmp_path / "del"), faiss_rebuild_policy=policy
    )
    vecs = np.random.default_rng(0).normal(size=(100, 8))
    db.upsert([{K_VECTOR: v, K_ID: str(i)} for i, v in enumerate(vecs)])
    assert len(db.query(vecs[5], top_k=5)) == 5
    db.delete(["1"])
    res = db.query(vecs[5], top_k=5, query_backend="faiss")
    assert len(res) == 5 and res[0][K_ID] == "5"
    assert "1" not in {r[K_ID] for r in db.query(vecs[1], top_k=99)}
