import os
import argparse
import csv
import inspect
import json
import time
from typing import Any, Callable, Optional

import numpy as np

import set_path
from picovdb import K_ID, K_VECTOR, PicoVectorDB, _HAS_FAISS

# Defaults (overridable by CLI)
DIMENSION = 1024
NUM_QUERIES = 50
TOP_K = 10


def get_db_paths(base_path: str):
    return [
        f"{base_path}.ids.json",
        f"{base_path}.meta.json",
        f"{base_path}.vecs.npy",
        f"{base_path}.vecs.npy.faiss",
    ]


def cleanup_db_files(base_path: str, verbose: bool = False):
    for p in get_db_paths(base_path):
        if os.path.exists(p):
            try:
                os.remove(p)
            except OSError:
                if verbose:
                    print(f"Failed to remove {p}")


def accepts_kwarg(callable_obj: Callable[..., Any], name: str) -> bool:
    return name in inspect.signature(callable_obj).parameters


def maybe_kwargs(callable_obj: Callable[..., Any], **kwargs: Any) -> dict[str, Any]:
    return {k: v for k, v in kwargs.items() if accepts_kwarg(callable_obj, k)}


def setup_db(
    db_size: int,
    storage_file_base: str,
    *,
    no_faiss: bool,
    use_memmap: bool = False,
    indexed_fields: Optional[list[str]] = None,
    faiss_rebuild_policy: Optional[str] = None,
    query_backend: Optional[str] = None,
    verbose: bool = False,
) -> PicoVectorDB:
    if verbose:
        print(f"Setting up DB: {storage_file_base} with {db_size:,} vectors …")
    cleanup_db_files(storage_file_base, verbose=verbose)

    ctor_kwargs: dict[str, Any] = {
        "embedding_dim": DIMENSION,
        "storage_file": storage_file_base,
        "no_faiss": no_faiss,
        "use_memmap": use_memmap,
    }
    if indexed_fields:
        ctor_kwargs.update(maybe_kwargs(PicoVectorDB, indexed_fields=indexed_fields))
    if faiss_rebuild_policy is not None:
        ctor_kwargs.update(
            maybe_kwargs(PicoVectorDB, faiss_rebuild_policy=faiss_rebuild_policy)
        )
    if query_backend is not None:
        ctor_kwargs.update(maybe_kwargs(PicoVectorDB, query_backend=query_backend))

    db = PicoVectorDB(
        **ctor_kwargs,
    )

    rng = np.random.default_rng(123)
    vectors_to_insert = rng.random((db_size, DIMENSION), dtype=np.float32)

    data_to_upsert = []
    for i in range(db_size):
        data_to_upsert.append(
            {
                K_VECTOR: vectors_to_insert[i],
                K_ID: f"id_{i}",
                "content": f"Document content for id_{i}",
                "category_id": i % 10,  # for where filters (10% buckets)
                "group": f"g{i % 100}",
            }
        )

    t0 = time.perf_counter()
    db.upsert(data_to_upsert)
    t1 = time.perf_counter()
    if use_memmap:
        db.save()
        db = PicoVectorDB(**ctor_kwargs)
    if verbose:
        print(f"Inserted {db_size:,} vectors in {(t1 - t0):.3f}s")
    return db


def time_query(
    db: PicoVectorDB,
    q: np.ndarray,
    where_fn: Optional[Callable] = None,
    where: Optional[dict[str, Any]] = None,
    better_than: Optional[float] = None,
    ids: Optional[list[str]] = None,
    query_backend: Optional[str] = None,
) -> tuple[float, Any]:
    query_kwargs: dict[str, Any] = {
        "top_k": TOP_K,
        "where": where if where is not None else where_fn,
        "better_than": better_than,
        "ids": ids,
    }
    if query_backend is not None:
        query_kwargs.update(maybe_kwargs(db.query, query_backend=query_backend))
    t0 = time.perf_counter()
    result = db.query(q, **query_kwargs)
    t1 = time.perf_counter()
    return t1 - t0, result


def summarize(times: list[float]) -> dict[str, float]:
    arr = np.array(times, dtype=np.float64)
    return {
        "mean_ms": float(arr.mean() * 1000.0),
        "p50_ms": float(np.percentile(arr, 50) * 1000.0),
        "p95_ms": float(np.percentile(arr, 95) * 1000.0),
        "p99_ms": float(np.percentile(arr, 99) * 1000.0),
        "ops_sec": float(len(arr) / arr.sum()) if arr.sum() > 0 else float("inf"),
    }


def scenario_generators(db: PicoVectorDB, db_size: int):
    # Precompute id lists for ID-restricted scenarios
    ids_all = [f"id_{i}" for i in range(db_size)]
    rng = np.random.default_rng(42)
    idxs_1p = rng.choice(db_size, size=max(1, db_size // 100), replace=False)
    idxs_10p = rng.choice(db_size, size=max(1, db_size // 10), replace=False)
    ids_1p = [ids_all[i] for i in idxs_1p]
    ids_10p = [ids_all[i] for i in idxs_10p]

    def where_even(meta):
        return meta.get("category_id", -1) % 2 == 0  # ~50%

    def where_10p(meta):
        return meta.get("category_id", -1) == 0  # ~10%

    def where_1p(meta):
        return meta.get("group") == "g0"  # ~1%

    return [
        ("baseline", lambda: dict(where=None, better_than=None, ids=None)),
        ("dict_eq_10%", lambda: dict(where={"category_id": 0}, better_than=None, ids=None)),
        (
            "dict_in_20%",
            lambda: dict(
                where={"category_id": {"$in": [0, 1]}}, better_than=None, ids=None
            ),
        ),
        ("where_even(50%)", lambda: dict(where=where_even, better_than=None, ids=None)),
        ("where_10%(10%)", lambda: dict(where=where_10p, better_than=None, ids=None)),
        ("where_1%(1%)", lambda: dict(where=where_1p, better_than=None, ids=None)),
        ("ids_10%(10%)", lambda: dict(where=None, better_than=None, ids=ids_10p)),
        ("ids_1%(1%)", lambda: dict(where=None, better_than=None, ids=ids_1p)),
        ("better_than(0.1)", lambda: dict(where=None, better_than=0.1, ids=None)),
        (
            "where_even+bt(0.1)",
            lambda: dict(where=where_even, better_than=0.1, ids=None),
        ),
    ]


def run_suite(
    db_size: int,
    num_queries: int,
    batch_sizes: list[int],
    backend_modes: list[str],
    include_memmap: bool,
    include_delete_heavy: bool,
    verbose: bool = False,
):
    modes = ["numpy"]
    if _HAS_FAISS:
        modes.extend(m for m in backend_modes if m != "numpy")
    if include_memmap:
        modes.append("numpy_memmap")

    for mode in modes:
        base = f"temp_db_{mode}_{db_size}"
        no_faiss = not mode.startswith("faiss")
        use_memmap = mode.endswith("memmap")
        db = setup_db(
            db_size,
            base,
            no_faiss=no_faiss,
            use_memmap=use_memmap,
            indexed_fields=["category_id", "group"],
            query_backend="auto" if mode == "faiss_auto" else None,
            verbose=verbose,
        )
        if mode == "faiss_dirty":
            db.delete(["id_0"])
            db.upsert(
                [
                    {
                        K_ID: "dirty_new",
                        K_VECTOR: np.ones(DIMENSION, dtype=np.float32),
                        "category_id": 0,
                        "group": "g0",
                    }
                ]
            )
        if include_delete_heavy:
            delete_ids = [f"id_{i}" for i in range(0, db_size, 5)]
            db.delete(delete_ids)
        yield from run_db_suite(
            db=db,
            db_size=db_size,
            mode=mode,
            num_queries=num_queries,
            batch_sizes=batch_sizes,
            verbose=verbose,
        )
        cleanup_db_files(base, verbose=verbose)


def run_db_suite(
    db: PicoVectorDB,
    db_size: int,
    mode: str,
    num_queries: int,
    batch_sizes: list[int],
    verbose: bool = False,
):
    try:
        rng = np.random.default_rng(99)
        # Single-query scenarios
        qs = rng.random((num_queries, DIMENSION), dtype=np.float32)
        scenarios = scenario_generators(db, db_size)
        # Active docs and IDs for candidate accounting
        active_docs = db.get_all()
        active_ids = {rec[K_ID] for rec in active_docs}
        active_count = len(active_docs)
        print(
            f"\nMode: {mode} | DB: {db_size:,} vectors | active={active_count:,} | "
            f"dim={DIMENSION} | top_k={TOP_K}"
        )
        for name, cfg_fn in scenarios:
            cfg = cfg_fn()
            # Estimate candidate count pre-score (by filters only)
            if cfg["ids"] is not None:
                candidates = sum(1 for _id in cfg["ids"] if _id in active_ids)
            elif callable(cfg["where"]):
                candidates = sum(1 for rec in active_docs if cfg["where"](rec))
            elif isinstance(cfg["where"], dict):
                candidates = sum(1 for rec in active_docs if matches_where(rec, cfg["where"]))
            else:
                candidates = active_count
            times = []
            result_len = 0
            for i in range(num_queries):
                elapsed, result = time_query(
                    db,
                    qs[i],
                    where_fn=cfg["where"] if callable(cfg["where"]) else None,
                    where=cfg["where"] if isinstance(cfg["where"], dict) else None,
                    better_than=cfg["better_than"],
                    ids=cfg["ids"],
                    query_backend="auto" if mode == "faiss_auto" else None,
                )
                times.append(elapsed)
                result_len = len(result)
            stats = summarize(times)
            selected_backend = getattr(db, "_last_query_backend", None)
            k_eff = getattr(db, "_last_k_eff", None)
            expansion_rounds = getattr(db, "_last_expansion_rounds", None)
            print(
                f"  {name:18s}  mean={stats['mean_ms']:.3f}ms  "
                f"p50={stats['p50_ms']:.3f}ms  p95={stats['p95_ms']:.3f}ms  "
                f"p99={stats['p99_ms']:.3f}ms  ops/s={stats['ops_sec']:.1f}"
            )
            yield {
                "mode": "single",
                "backend_mode": mode,
                "selected_backend": selected_backend,
                "db_size": db_size,
                "dim": DIMENSION,
                "top_k": TOP_K,
                "scenario": name,
                "num_queries": num_queries,
                "batch_size": 1,
                "active_count": active_count,
                "candidates": candidates,
                "cand_frac": (candidates / active_count) if active_count else 0.0,
                "result_len": result_len,
                "k_eff": k_eff,
                "expansion_rounds": expansion_rounds,
                **stats,
            }

        # Batch-query scenarios (2D inputs)
        for b in batch_sizes:
            if b <= 1:
                continue
            q_batch = rng.random((b, DIMENSION), dtype=np.float32)
            t, result = time_query(
                db,
                q_batch,
                query_backend="auto" if mode == "faiss_auto" else None,
            )
            selected_backend = getattr(db, "_last_query_backend", None)
            print(f"  batch({b:>4d})        mean={t*1000.0:.3f}ms  per_q={t*1000.0/b:.3f}ms")
            yield {
                "mode": "batch",
                "backend_mode": mode,
                "selected_backend": selected_backend,
                "db_size": db_size,
                "dim": DIMENSION,
                "top_k": TOP_K,
                "scenario": f"batch_{b}",
                "num_queries": 1,
                "batch_size": b,
                "active_count": active_count,
                "candidates": active_count,
                "cand_frac": 1.0,
                "result_len": sum(len(x) for x in result),
                "k_eff": getattr(db, "_last_k_eff", None),
                "expansion_rounds": getattr(db, "_last_expansion_rounds", None),
                "mean_ms": t * 1000.0,
                "p50_ms": t * 1000.0,  # single measurement
                "p95_ms": t * 1000.0,
                "p99_ms": t * 1000.0,
                "ops_sec": (b / t) if t > 0 else float("inf"),
            }
    finally:
        pass


def matches_where(rec: dict[str, Any], where: dict[str, Any]) -> bool:
    if len(where) != 1:
        return False
    (key, value), = where.items()
    if isinstance(value, dict) and set(value.keys()) == {"$in"}:
        return rec.get(key) in set(value["$in"])
    return rec.get(key) == value


def main(
    db_sizes_to_test: list[int],
    num_queries: int,
    batch_sizes: list[int],
    backend_modes: list[str],
    include_memmap: bool,
    include_delete_heavy: bool,
    verbose: bool,
    csv_path: Optional[str],
    json_path: Optional[str],
):
    print("PicoVectorDB Query Path Summary")
    print("=" * 40)
    rows: list[dict] = []
    for size in db_sizes_to_test:
        for row in run_suite(
            size,
            num_queries=num_queries,
            batch_sizes=batch_sizes,
            backend_modes=backend_modes,
            include_memmap=include_memmap,
            include_delete_heavy=include_delete_heavy,
            verbose=verbose,
        ):
            rows.append(row)

    # Optional exports
    if csv_path:
        fieldnames = [
            "mode",
            "backend_mode",
            "selected_backend",
            "db_size",
            "dim",
            "top_k",
            "scenario",
            "num_queries",
            "batch_size",
            "mean_ms",
            "p50_ms",
            "p95_ms",
            "p99_ms",
            "ops_sec",
            "active_count",
            "candidates",
            "cand_frac",
            "result_len",
            "k_eff",
            "expansion_rounds",
        ]
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            for r in rows:
                w.writerow({k: r.get(k) for k in fieldnames})
        print(f"Wrote CSV: {csv_path}")
    if json_path:
        with open(json_path, "w") as f:
            json.dump(rows, f, indent=2)
        print(f"Wrote JSON: {json_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Profile PicoVectorDB query paths")
    parser.add_argument(
        "--db_sizes",
        type=str,
        default="10000,50000",
        help="Comma-separated database sizes (e.g., 10000,50000,100000)",
    )
    parser.add_argument("--dim", type=int, default=DIMENSION, help="Embedding dimension")
    parser.add_argument(
        "--num_queries",
        type=int,
        default=NUM_QUERIES,
        help="Queries per scenario (single-vector path)",
    )
    parser.add_argument(
        "--batch_sizes",
        type=str,
        default="1,8,32",
        help="Comma-separated batch sizes for 2D query inputs",
    )
    parser.add_argument(
        "--backends",
        type=str,
        default="numpy,faiss,faiss_auto,faiss_dirty",
        help="Comma-separated backend modes. FAISS modes are skipped if faiss-cpu is unavailable.",
    )
    parser.add_argument(
        "--memmap",
        action="store_true",
        help="Also benchmark a saved and reloaded NumPy memmap store.",
    )
    parser.add_argument(
        "--delete_heavy",
        action="store_true",
        help="Delete 20%% of rows before query benchmarks.",
    )
    parser.add_argument("--top_k", type=int, default=TOP_K, help="Top-k neighbors")
    parser.add_argument("--verbose", action="store_true", help="Verbose setup logs")
    parser.add_argument("--csv", type=str, default=None, help="Write summary CSV to path")
    parser.add_argument("--json", type=str, default=None, help="Write summary JSON to path")
    args = parser.parse_args()

    # apply CLI overrides
    DIMENSION = args.dim
    NUM_QUERIES = args.num_queries
    TOP_K = args.top_k

    try:
        db_sizes = [int(s.strip()) for s in args.db_sizes.split(",") if s.strip()]
    except ValueError:
        print("Invalid --db_sizes; use comma-separated integers.")
        raise SystemExit(2)

    try:
        batch_sizes = [int(s.strip()) for s in args.batch_sizes.split(",") if s.strip()]
    except ValueError:
        print("Invalid --batch_sizes; use comma-separated integers.")
        raise SystemExit(2)

    backend_modes = [s.strip() for s in args.backends.split(",") if s.strip()]

    main(
        db_sizes_to_test=db_sizes,
        num_queries=NUM_QUERIES,
        batch_sizes=batch_sizes,
        backend_modes=backend_modes,
        include_memmap=args.memmap,
        include_delete_heavy=args.delete_heavy,
        verbose=args.verbose,
        csv_path=args.csv,
        json_path=args.json,
    )
    print("\nDone.")
