import numpy as np

from picovdb.pico_vdb import K_ID, K_VECTOR, PicoVectorDB


def test_reuses_lowest_deleted_slots(tmp_path):
    db = PicoVectorDB(
        embedding_dim=3,
        storage_file=str(tmp_path / "slots"),
        no_faiss=True,
    )
    db.upsert(
        [
            {K_ID: f"id{i}", K_VECTOR: np.eye(3, dtype=np.float32)[i % 3]}
            for i in range(6)
        ]
    )
    db.delete(["id1", "id4", "id2"])

    db.upsert(
        [
            {K_ID: "new_a", K_VECTOR: [1, 1, 0]},
            {K_ID: "new_b", K_VECTOR: [1, 0, 1]},
        ]
    )

    slots = [r[K_ID] for r in db.get_all(include_deleted=True)]
    assert slots == ["id0", "new_a", "new_b", "id3", "id4", "id5"]
    assert db.get("id4") is None
    assert [r[K_ID] for r in db.get_all()] == ["id0", "new_a", "new_b", "id3", "id5"]


def test_reloaded_free_slots_reuse_lowest_index(tmp_path):
    base = str(tmp_path / "reload_slots")
    db = PicoVectorDB(embedding_dim=2, storage_file=base, no_faiss=True)
    db.upsert(
        [
            {K_ID: f"id{i}", K_VECTOR: [float(i + 1), 1.0]}
            for i in range(5)
        ]
    )
    db.delete(["id3", "id1"])
    db.save()

    db2 = PicoVectorDB(embedding_dim=2, storage_file=base, no_faiss=True)
    db2.upsert([{K_ID: "new", K_VECTOR: [1.0, 1.0]}])

    slots = [r[K_ID] for r in db2.get_all(include_deleted=True)]
    assert slots == ["id0", "new", "id2", "id3", "id4"]
    assert db2.get("id3") is None
