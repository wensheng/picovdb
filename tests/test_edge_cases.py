"""Behaviour that is easy to break from the Rust side."""

import gc
import inspect
import json
import sys
import weakref

import numpy as np
import pytest

from picovdb import K_ID, K_VECTOR, PicoVectorDB


@pytest.fixture
def db(tmp_path):
    return PicoVectorDB(2, storage_file=str(tmp_path / "e"), no_faiss=True)


def test_invalid_batch_stores_nothing(db):
    good = {K_ID: "a", K_VECTOR: [1, 0]}
    for bad, error in [
        ({K_ID: "b", K_VECTOR: [1, 0, 0]}, ValueError),
        ({K_ID: "b"}, KeyError),
        ({K_ID: ["unhashable"], K_VECTOR: [1, 0]}, TypeError),
        ({K_ID: "b", K_VECTOR: ["x", "y"]}, ValueError),
    ]:
        with pytest.raises(error):
            db.upsert([good, bad])
        assert db.count() == 0


def test_same_id_twice_in_one_batch(db):
    report = db.upsert(
        [{K_ID: "a", K_VECTOR: [1, 0], "v": 1}, {K_ID: "a", K_VECTOR: [0, 1], "v": 2}]
    )
    assert report == {"insert": ["a"], "update": ["a"]}
    assert db.get("a")["v"] == 2
    assert db.query([0, 1])[0]["_metrics_"] == 1.0


def test_caller_objects_are_left_alone(db):
    vec = np.array([3.0, 4.0], dtype=np.float32)
    item = {K_VECTOR: vec, "tag": 1}
    db.upsert([item])
    assert set(item) == {K_VECTOR, "tag"} and vec.tolist() == [3, 4]
    db.get_all()[0]["tag"] = "changed"
    db.query(vec)[0]["tag"] = "changed"
    assert db.get_all()[0]["tag"] == 1
    assert vec.tolist() == [3, 4]


def test_nothing_eligible_returns_one_list_per_query(db):
    assert db.query([1, 0]) == [[]]
    assert db.query(np.ones((3, 2))) == [[], [], []]
    db.upsert([{K_ID: "a", K_VECTOR: [1, 0]}])
    assert db.query([1, 0], ids=["nope"]) == [[]]
    assert db.query([1, 0], better_than=2) == []
    assert db.query([1, 0], top_k=0) == []
    assert db.query(np.empty((0, 2))) == []


def test_bad_arguments(db):
    db.upsert([{K_ID: "a", K_VECTOR: [1, 0]}])
    with pytest.raises(ValueError, match="top_k"):
        db.query([1, 0], top_k=-1)
    with pytest.raises(ValueError, match="query_backend"):
        db.query([1, 0], query_backend="nope")
    with pytest.raises(TypeError, match="not callable"):
        db.query([1, 0], where={"a": 1, "b": 2})
    with pytest.raises(ZeroDivisionError):
        db.query([1, 0], where=lambda d: 1 / 0)
    # still usable after a failing filter
    assert len(db.query([1, 0])) == 1


def test_unserializable_metadata_fails_before_writing(db, tmp_path):
    db.upsert([{K_ID: "a", K_VECTOR: [1, 0]}])
    db.save()
    before = (tmp_path / "e.meta.json").read_bytes()
    db.upsert([{K_ID: "b", K_VECTOR: [1, 0], "x": object()}])
    with pytest.raises(TypeError):
        db.save()
    assert (tmp_path / "e.meta.json").read_bytes() == before
    assert json.loads((tmp_path / "e.ids.json").read_text()) == ["a"]


def test_missing_directory_is_an_os_error(tmp_path):
    db = PicoVectorDB(2, storage_file=str(tmp_path / "no" / "dir"))
    with pytest.raises(FileNotFoundError):
        db.save()


@pytest.mark.parametrize("indexed", [None, ["cat"]])
def test_filter_for_none_matches_missing_fields(tmp_path, indexed):
    db = PicoVectorDB(2, storage_file=str(tmp_path / "n"), indexed_fields=indexed)
    db.upsert(
        [
            {K_ID: "missing", K_VECTOR: [1, 0]},
            {K_ID: "none", K_VECTOR: [1, 0], "cat": None},
            {K_ID: "set", K_VECTOR: [1, 0], "cat": "x"},
        ]
    )
    found = {r[K_ID] for r in db.query([1, 0], where={"cat": None})}
    assert found == {"missing", "none"}


def test_references_are_released(tmp_path):
    class Tag:
        pass

    db = PicoVectorDB(2, storage_file=str(tmp_path / "r"), indexed_fields=["tag"])
    tags = [Tag() for _ in range(3)]
    refs = [weakref.ref(t) for t in tags]
    db.upsert([{K_ID: i, K_VECTOR: [1, i], "tag": t} for i, t in enumerate(tags)])
    del tags
    db.query([1, 0], where={"tag": refs[0]()})
    db.query([1, 0], where=lambda d: True)
    db.delete([0])
    db.upsert([{K_ID: 1, K_VECTOR: [1, 1]}])
    gc.collect()
    assert refs[0]() is None and refs[1]() is None and refs[2]() is not None
    del db
    gc.collect()
    assert refs[2]() is None


def test_methods_are_introspectable():
    assert PicoVectorDB.save.__name__ == "save"
    assert "top_k" in inspect.signature(PicoVectorDB.query).parameters


def test_large_integer_and_mixed_ids(db):
    ids = [2**70, "2", 2, sys.maxsize]
    db.upsert([{K_ID: i, K_VECTOR: [1, 0]} for i in ids])
    assert [r[K_ID] for r in db.get(ids)] == ids
    assert db.get(2)[K_ID] == 2 and db.get("2")[K_ID] == "2"
    assert db.delete([2]) == [2]
    assert db.get("2") is not None
