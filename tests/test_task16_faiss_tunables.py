import logging

import numpy as np
import pytest

from picovdb.pico_vdb import PicoVectorDB, _HAS_FAISS, K_VECTOR, K_ID

pytestmark = pytest.mark.skipif(not _HAS_FAISS, reason="FAISS not available")


def recall(db, queries, **kwargs):
    exact = db.query(queries, top_k=10, query_backend="numpy")
    approx = db.query(queries, top_k=10, **kwargs)
    assert db._engine.state()["last_query_backend"] == "faiss"
    hits = sum(
        len({r[K_ID] for r in a} & {r[K_ID] for r in b}) for a, b in zip(exact, approx)
    )
    return hits / (10 * len(queries))


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    return rng.normal(size=(3000, 48)), rng.normal(size=(100, 48))


def build(tmp_path, vecs, **kwargs):
    db = PicoVectorDB(embedding_dim=48, storage_file=str(tmp_path / "t"), **kwargs)
    db.upsert([{K_VECTOR: v, K_ID: i} for i, v in enumerate(vecs)])
    return db


@pytest.mark.parametrize("name", ["ef_search_default", "hnsw_ef_search_default"])
def test_ef_search_default_and_override(tmp_path, data, name):
    vecs, queries = data
    db = build(tmp_path, vecs, **{name: 10})
    low = recall(db, queries)
    assert recall(db, queries, ef_search=400) > low + 0.1
    assert recall(db, queries, hnsw_ef_search=400) > low + 0.1
    # The override lasts for one call only, and the new name wins.
    assert recall(db, queries) == low
    assert recall(db, queries, ef_search=400, hnsw_ef_search=10) == low


def test_threads_setting_is_accepted(tmp_path, data, caplog, monkeypatch):
    with caplog.at_level(logging.WARNING, logger="picovdb"):
        build(tmp_path, data[0][:10], faiss_threads=1).query(data[1])
        monkeypatch.setenv("PICOVDB_FAISS_THREADS", "1")
        build(tmp_path, data[0][:10]).query(data[1])
    assert not caplog.records
