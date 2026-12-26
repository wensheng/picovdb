import numpy as np

from picovdb.pico_vdb import PicoVectorDB, K_VECTOR, K_ID


def test_any_vector_layout_is_stored_as_float32(tmp_path):
    dim = 10
    base = str(tmp_path / "c32")
    db = PicoVectorDB(embedding_dim=dim, storage_file=base, no_faiss=True)

    x = np.arange(2 * dim, dtype=np.float32)[1::2]  # non-contiguous slice
    assert not x.flags["C_CONTIGUOUS"]
    db.upsert([{K_VECTOR: x, K_ID: "a"}])
    db.upsert([{K_VECTOR: np.arange(dim, dtype=np.float64), K_ID: "b"}])  # wrong dtype

    db.save()
    db2 = PicoVectorDB(embedding_dim=dim, storage_file=base, no_faiss=True)
    on_disk = np.load(f"{base}.vecs.npy")
    assert on_disk.dtype == np.float32 and on_disk.flags["C_CONTIGUOUS"]
    for i, (key, raw) in enumerate([("a", x), ("b", np.arange(dim))]):
        want = raw / np.linalg.norm(raw)
        for store in (db, db2):
            got = store.get(key, include_vector=True)[K_VECTOR]
            assert got.dtype == np.float32
            np.testing.assert_allclose(got, want, rtol=1e-6)
        np.testing.assert_allclose(on_disk[i], want, rtol=1e-6)


def test_memmap_reload_returns_same_vectors(tmp_path):
    dim = 6
    base = str(tmp_path / "mm")
    db = PicoVectorDB(
        embedding_dim=dim, storage_file=base, use_memmap=True, no_faiss=True
    )
    items = [
        {K_VECTOR: np.random.rand(dim).astype(np.float32), K_ID: str(i)}
        for i in range(4)
    ]
    db.upsert(items)
    db.save()

    db2 = PicoVectorDB(
        embedding_dim=dim, storage_file=base, use_memmap=True, no_faiss=True
    )
    assert db2._engine.state()["mapped"]
    for a, b in zip(db.get_all(include_vector=True), db2.get_all(include_vector=True)):
        assert a[K_ID] == b[K_ID]
        np.testing.assert_array_equal(a[K_VECTOR], b[K_VECTOR])


def test_query_accepts_noncontiguous_inputs(tmp_path):
    dim = 8
    db = PicoVectorDB(
        embedding_dim=dim, storage_file=str(tmp_path / "qnc"), no_faiss=True
    )
    db.upsert([{K_VECTOR: np.random.rand(dim).astype(np.float32), K_ID: "x"}])

    # Fortran-ordered 2D input
    qs = np.asfortranarray(np.random.rand(3, dim).astype(np.float32))
    res = db.query(qs, top_k=1)
    assert isinstance(res, list) and len(res) == 3
