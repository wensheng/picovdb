import numpy as np

from picovdb.pico_vdb import PicoVectorDB, K_VECTOR, K_ID


def check(db, expected):
    """Every way of listing live items agrees."""
    assert {r[K_ID] for r in db.get_all()} == expected
    assert db.count() == len(expected)
    found = db.query(np.random.rand(4), top_k=100, query_backend="numpy")
    assert {r[K_ID] for r in found} == expected


def test_live_items_track_mutations(tmp_path):
    def item(name):
        return {K_VECTOR: np.random.rand(4).astype(np.float32), K_ID: name}

    db = PicoVectorDB(embedding_dim=4, storage_file=str(tmp_path / "store"))
    db.upsert([item(f"id{i}") for i in range(5)])
    check(db, {"id0", "id1", "id2", "id3", "id4"})

    db.delete(["id1", "id3"])
    check(db, {"id0", "id2", "id4"})

    # reuses a free slot
    db.upsert([item("new")])
    check(db, {"id0", "id2", "id4", "new"})
    assert db.capacity() == 5

    db.save()
    db2 = PicoVectorDB(embedding_dim=4, storage_file=str(tmp_path / "store"))
    check(db2, {"id0", "id2", "id4", "new"})
