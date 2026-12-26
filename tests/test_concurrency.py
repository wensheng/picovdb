import multiprocessing
import sys
import threading
import time

import numpy as np
import pytest

from picovdb.pico_vdb import PicoVectorDB, K_METRICS, K_VECTOR, K_ID


def make_db(tmp_path, n, dim=64):
    db = PicoVectorDB(embedding_dim=dim, storage_file=str(tmp_path / "c"), no_faiss=True)
    vecs = np.random.default_rng(0).normal(size=(n, dim)).astype(np.float32)
    db.upsert([{K_ID: i, K_VECTOR: v, "gen": 0} for i, v in enumerate(vecs)])
    return db, vecs


def run_all(*targets):
    """Run callables in threads, re-raising the first failure. Never hangs."""
    errors = []

    def guarded(fn):
        try:
            fn()
        except BaseException as e:  # noqa: BLE001
            errors.append(e)

    threads = [threading.Thread(target=guarded, args=(t,), daemon=True) for t in targets]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
        assert not t.is_alive(), "deadlock"
    if errors:
        raise errors[0]


def test_results_come_from_one_consistent_state(tmp_path):
    """A result's metadata always belongs to the vector that was scored."""
    db = PicoVectorDB(embedding_dim=32, storage_file=str(tmp_path / "s"), no_faiss=True)
    axes = np.eye(32, dtype=np.float32)

    def fill(axis):
        db.upsert([{K_ID: i, K_VECTOR: axes[axis], "axis": axis} for i in range(3000)])

    fill(0)
    done = threading.Event()

    def writer():
        try:
            for step in range(60):
                fill(step % 2)
                db.delete(list(range(0, 3000, 7)))
        finally:
            done.set()

    def reader():
        while not done.is_set():
            for r in db.query(axes[0], top_k=50):
                assert r[K_METRICS] == (1.0 if r["axis"] == 0 else 0.0)

    run_all(writer, reader, reader, reader)


def test_filter_may_call_back_into_the_database(tmp_path):
    db, vecs = make_db(tmp_path, 50)
    found = []

    def where(doc):
        if doc[K_ID] == 3:
            db.delete([4])
            db.upsert([{K_ID: 5, K_VECTOR: vecs[5], "gen": 1}])
        return db.get(doc[K_ID]) is not None or doc[K_ID] == 4

    run_all(lambda: found.extend(db.query(vecs[0], top_k=100, where=where)))
    ids = {r[K_ID] for r in found}
    # 4 was deleted and 5 replaced while filtering, so neither is reported stale
    assert ids == set(range(50)) - {4, 5}


def test_slow_filter_does_not_block_writers(tmp_path):
    db, vecs = make_db(tmp_path, 3)
    entered, wrote = threading.Event(), threading.Event()

    def where(doc):
        entered.set()
        assert wrote.wait(10), "writer was blocked by the filter"
        return True

    def writer():
        assert entered.wait(10)
        db.upsert([{K_ID: "new", K_VECTOR: vecs[0]}])
        wrote.set()

    run_all(lambda: db.query(vecs[0], where=where), writer)


def test_search_releases_the_gil(tmp_path):
    db, vecs = make_db(tmp_path, 40_000, dim=256)
    batch = np.repeat(vecs[:256], 4, axis=0)
    done = threading.Event()
    ticks = []

    def search():
        try:
            db.query(batch, top_k=1)
        finally:
            done.set()

    def ticker():
        while not done.is_set():
            ticks.append(time.perf_counter())
            time.sleep(0.0005)

    start = time.perf_counter()
    run_all(search, ticker)
    took = time.perf_counter() - start
    # Holding the GIL throughout would allow only a handful of ticks.
    assert len(ticks) > 5 and max(np.diff(ticks)) < max(took * 0.8, 0.02)


def _query_in_child(db, vec, queue):
    queue.put(db.query(vec, top_k=1)[0][K_ID])


@pytest.mark.skipif(sys.platform == "win32", reason="needs fork")
def test_forked_child_can_search(tmp_path):
    db, vecs = make_db(tmp_path, 20_000, dim=128)
    assert db.query(vecs[7], top_k=1)[0][K_ID] == 7  # starts the thread pool
    ctx = multiprocessing.get_context("fork")
    queue = ctx.Queue()
    child = ctx.Process(target=_query_in_child, args=(db, vecs[9], queue), daemon=True)
    child.start()
    try:
        assert queue.get(timeout=20) == 9
    finally:
        child.join(timeout=5)
        if child.is_alive():
            child.kill()
