"""Files are interchangeable with those of the pure-Python picovdb 0.2.2.

`data/v0_2_2.*` was written by that version.
"""

import shutil
from pathlib import Path

import numpy as np
import pytest

from picovdb import K_ID, K_VECTOR, PicoVectorDB

OLD = Path(__file__).parent / "data" / "v0_2_2"
SUFFIXES = (".ids.json", ".meta.json", ".vecs.npy")


@pytest.fixture
def store(tmp_path):
    for suffix in SUFFIXES:
        shutil.copy(f"{OLD}{suffix}", tmp_path / f"s{suffix}")
    return str(tmp_path / "s")


@pytest.mark.parametrize("memmap", [False, True])
def test_reads_old_files(store, memmap):
    db = PicoVectorDB(4, storage_file=store, use_memmap=memmap)
    assert (db.count(), db.capacity()) == (3, 4)
    assert db.get("a") == {K_ID: "a", "text": "héllo ✓", "n": 1.5}
    assert db.get(7) == {K_ID: 7, "tags": ["x", None, True]}
    assert db.get("gone") is None
    assert db.get_additional_data() == {"model": "mini", "dims": [4]}
    assert db.query([4, 3, 2, 1], top_k=1)[0][K_ID] == 7
    # An item stored without an ID is recognized, not duplicated.
    report = db.upsert([{K_VECTOR: [0, 0, 5, 0]}])
    assert len(report["update"]) == 1 and report["insert"] == []


@pytest.mark.parametrize("memmap", [False, True])
def test_writes_the_same_bytes(store, memmap):
    PicoVectorDB(4, storage_file=store, use_memmap=memmap).save()
    for suffix in SUFFIXES:
        assert Path(store + suffix).read_bytes() == Path(f"{OLD}{suffix}").read_bytes()


@pytest.mark.parametrize(
    "suffix, content, message",
    [
        (".ids.json", "{", "invalid ids file"),
        (".ids.json", '{"a": 1}', "expected a JSON list"),
        (".ids.json", '["a", 7, "x", "a"]', "duplicate id"),
        (".ids.json", '["a"]', "metadata length mismatch"),
        (".meta.json", "[]", "expected a JSON object"),
        (".meta.json", '{"data": [1, 2, 3, 4]}', "must be objects or null"),
        (".meta.json", '{"embedding_dim": 5}', "embedding dimension mismatch"),
        (".vecs.npy", "junk", "invalid vector file"),
    ],
)
def test_damaged_files_are_rejected(store, suffix, content, message):
    Path(store + suffix).write_text(content)
    with pytest.raises(ValueError, match=message):
        PicoVectorDB(4, storage_file=store)


def test_missing_metadata_is_reported(store, caplog):
    Path(store + ".meta.json").unlink()
    db = PicoVectorDB(4, storage_file=store)
    assert db.count() == 0
    assert "is missing" in caplog.text


def test_wrong_dtype(store):
    np.save(store + ".vecs.npy", np.zeros((4, 4), dtype=np.float64))
    assert PicoVectorDB(4, storage_file=store).count() == 3  # converted
    with pytest.raises(ValueError, match="dtype mismatch"):
        PicoVectorDB(4, storage_file=store, use_memmap=True)
    np.save(store + ".vecs.npy", np.zeros((4, 4), dtype=np.int32))
    with pytest.raises(ValueError, match="dtype mismatch"):
        PicoVectorDB(4, storage_file=store)
