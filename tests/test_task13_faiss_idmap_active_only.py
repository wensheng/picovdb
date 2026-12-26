import numpy as np
import pytest

from picovdb.pico_vdb import PicoVectorDB, _HAS_FAISS, K_VECTOR, K_ID


@pytest.mark.skipif(not _HAS_FAISS, reason="FAISS not available")
def test_faiss_uses_idmap_and_active_only(tmp_path):
    base = str(tmp_path / "faiss_idmap")
    db = PicoVectorDB(embedding_dim=8, storage_file=base)

    # Insert 10, delete 5, then rebuild lazily via query
    items = [
        {K_VECTOR: np.random.rand(8).astype(np.float32), K_ID: f"id{i}"}
        for i in range(10)
    ]
    db.upsert(items)
    db.delete([f"id{i}" for i in range(5)])
    # Trigger rebuild on first query
    _ = db.query(np.random.rand(8).astype(np.float32), top_k=10)

    assert db._engine.state()["faiss_ntotal"] == db.count()

    # Deleted items never come back, and every live one is reachable
    res = db.query(np.random.rand(8).astype(np.float32), top_k=10)
    assert db._engine.state()["last_query_backend"] == "faiss"
    assert {r[K_ID] for r in res} == {f"id{i}" for i in range(5, 10)}
