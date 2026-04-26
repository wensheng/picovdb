import numpy as np

from picovdb.pico_vdb import K_ID, K_VECTOR, PicoVectorDB


def ids_from_query_result(result):
    if result and isinstance(result[0], list):
        result = result[0]
    return [r[K_ID] for r in result]


def make_indexed_db(tmp_path):
    db = PicoVectorDB(
        embedding_dim=3,
        storage_file=str(tmp_path / "idx"),
        no_faiss=True,
        indexed_fields=["keep", "cat", "tags"],
    )
    items = [
        {
            K_ID: "a",
            K_VECTOR: np.array([1, 0, 0], dtype=np.float32),
            "keep": True,
            "cat": "x",
            "tags": ["red"],
        },
        {
            K_ID: "b",
            K_VECTOR: np.array([0, 1, 0], dtype=np.float32),
            "keep": False,
            "cat": "y",
            "tags": ["blue"],
        },
        {
            K_ID: "c",
            K_VECTOR: np.array([0, 0, 1], dtype=np.float32),
            "keep": True,
            "cat": "z",
            "tags": ["red", "blue"],
        },
    ]
    db.upsert(items)
    return db


def test_indexed_equality_filter_matches_callable(tmp_path):
    db = make_indexed_db(tmp_path)
    q = np.array([1, 1, 1], dtype=np.float32)

    r_indexed = db.query(q, top_k=10, where={"keep": True})
    r_callable = db.query(q, top_k=10, where=lambda d: d.get("keep") is True)

    assert [r[K_ID] for r in r_indexed] == [r[K_ID] for r in r_callable]


def test_indexed_in_filter_matches_callable(tmp_path):
    db = make_indexed_db(tmp_path)
    q = np.array([1, 1, 1], dtype=np.float32)

    r_indexed = db.query(q, top_k=10, where={"cat": {"$in": ["x", "z"]}})
    r_callable = db.query(q, top_k=10, where=lambda d: d.get("cat") in {"x", "z"})

    assert [r[K_ID] for r in r_indexed] == [r[K_ID] for r in r_callable]


def test_indexed_filter_updates_stale_entries(tmp_path):
    db = make_indexed_db(tmp_path)
    q = np.array([1, 0, 0], dtype=np.float32)

    db.upsert(
        [
            {
                K_ID: "a",
                K_VECTOR: np.array([1, 0, 0], dtype=np.float32),
                "keep": True,
                "cat": "moved",
            }
        ]
    )

    assert ids_from_query_result(db.query(q, top_k=10, where={"cat": "x"})) == []
    assert ids_from_query_result(db.query(q, top_k=10, where={"cat": "moved"})) == [
        "a"
    ]


def test_indexed_filter_delete_vacuum_and_reload(tmp_path):
    base = str(tmp_path / "idx_persist")
    db = PicoVectorDB(
        embedding_dim=3,
        storage_file=base,
        no_faiss=True,
        indexed_fields=["cat"],
    )
    db.upsert(
        [
            {K_ID: "a", K_VECTOR: [1, 0, 0], "cat": "x"},
            {K_ID: "b", K_VECTOR: [0, 1, 0], "cat": "x"},
            {K_ID: "c", K_VECTOR: [0, 0, 1], "cat": "z"},
        ]
    )
    db.delete(["b"])
    db.vacuum()
    db.save()

    db2 = PicoVectorDB(
        embedding_dim=3,
        storage_file=base,
        no_faiss=True,
        indexed_fields=["cat"],
    )
    q = np.array([1, 1, 1], dtype=np.float32)

    assert [r[K_ID] for r in db2.query(q, top_k=10, where={"cat": "x"})] == ["a"]


def test_unhashable_indexed_values_fall_back_to_scan(tmp_path):
    db = make_indexed_db(tmp_path)
    q = np.array([1, 1, 1], dtype=np.float32)

    r = db.query(q, top_k=10, where={"tags": ["red"]})

    assert [x[K_ID] for x in r] == ["a"]
