import numpy as np
import pytest

from picovdb.pico_vdb import PicoVectorDB, K_VECTOR, K_ID, K_METRICS


def test_zero_vector_is_stored_as_first_axis(tmp_path):
    db = PicoVectorDB(embedding_dim=5, storage_file=str(tmp_path / "n"), no_faiss=True)
    # with and without an ID, which normalize through different code
    db.upsert([{K_VECTOR: np.zeros(5), K_ID: "z"}, {K_VECTOR: np.zeros(5)}])
    for rec in db.get_all(include_vector=True):
        assert rec[K_VECTOR].dtype == np.float32
        assert rec[K_VECTOR].tolist() == [1, 0, 0, 0, 0]


def test_upsert_zero_vector_becomes_unit(tmp_path):
    db = PicoVectorDB(embedding_dim=3, storage_file=str(tmp_path / "z"), no_faiss=True)
    db.upsert([{K_VECTOR: np.zeros(3, dtype=np.float32), K_ID: "z"}])
    # querying with the same zero vector should return itself with high score
    res = db.query(np.zeros(3, dtype=np.float32), top_k=1)
    assert res[0][K_ID] == "z"
    assert pytest.approx(res[0][K_METRICS], rel=1e-5) == 1.0


def test_query_zero_vector_is_unit_and_deterministic(tmp_path):
    # Build basis vectors e0,e1,e2
    e0 = np.array([1, 0, 0], dtype=np.float32)
    e1 = np.array([0, 1, 0], dtype=np.float32)
    e2 = np.array([0, 0, 1], dtype=np.float32)
    db = PicoVectorDB(embedding_dim=3, storage_file=str(tmp_path / "qz"), no_faiss=True)
    db.upsert(
        [
            {K_VECTOR: e0, K_ID: "0"},
            {K_VECTOR: e1, K_ID: "1"},
            {K_VECTOR: e2, K_ID: "2"},
        ]
    )
    # Zero query should map to e0 deterministically
    res = db.query(np.zeros(3, dtype=np.float32), top_k=3)
    assert res[0][K_ID] == "0"
