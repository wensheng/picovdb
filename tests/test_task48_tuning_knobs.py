import numpy as np

from picovdb.pico_vdb import PicoVectorDB, K_VECTOR, K_ID


def test_numpy_tuning_knobs_are_accepted_and_harmless(tmp_path, monkeypatch):
    """They tuned the old NumPy search; existing code may still pass them."""
    vecs = np.random.default_rng(0).random((100, 4))
    query = np.ones(4)

    def results(**kwargs):
        db = PicoVectorDB(
            embedding_dim=4, storage_file=str(tmp_path / "k"), no_faiss=True, **kwargs
        )
        db.upsert([{K_ID: i, K_VECTOR: v} for i, v in enumerate(vecs)])
        return db.query(query, top_k=10)

    plain = results()
    assert results(adaptive_buffer=11, argsort_threshold=0.0) == plain
    monkeypatch.setenv("PICOVDB_ADAPTIVE_BUFFER", "7")
    monkeypatch.setenv("PICOVDB_ARGSORT_THRESHOLD", "0.9")
    assert results() == plain
