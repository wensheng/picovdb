# Query Performance Implementation Plan

This plan covers performance items that improve read, load, or query behavior. It intentionally does not optimize write throughput unless the write-side change directly improves later reads or queries.

## Scope

Included from `docs/improvement_ideas.md`:

- Use `.npy`-aware memory mapping for persisted vectors.
- Maintain optional metadata indexes for common `where` filters.
- Add a backend selection heuristic for NumPy vs FAISS/HNSW.
- Make FAISS rebuild policy configurable to avoid query-time latency spikes.
- Improve filtered top-k retrieval with adaptive candidate expansion.
- Reuse lower free slots first when that improves read locality and active row predictability.
- Add benchmark coverage for query-focused workloads.

Excluded for now:

- Batch-normalize vectors in `upsert()`, because it is primarily write throughput.
- Avoid repeated full-matrix copies while growing the in-memory vector array, because it is primarily insert throughput.
- Avoid converting appended memmap data into memory, except where the read path depends on correct `.npy` memory mapping.

## 1. `.npy`-Aware Memory Mapping

Goal: make `use_memmap=True` load persisted vector data correctly and efficiently without copying the entire `.npy` file into memory.

Current code area:

- `PicoVectorDB._load_or_init()`
- `PicoVectorDB.save()`
- memmap-related tests in `tests/test_more.py`, `tests/test_memmap_capacity.py`, and `tests/test_task17_float32_contiguity.py`

Implementation outline:

- Replace raw `np.memmap(vecs_file, dtype=Float, mode="r+", shape=(count, self.dim))` with `np.load(vecs_file, mmap_mode="r+")`.
- Validate that the loaded array has shape `(count, self.dim)` and dtype compatible with `Float`.
- If dtype is not `float32`, either convert during load for non-memmap mode or raise a clear error for memmap mode.
- For new preallocated memmap stores, use `np.lib.format.open_memmap()` so the file is a valid `.npy` file from creation.
- Keep `flush()` behavior working for arrays returned by `.npy` memory mapping.

Tests:

- Persist a memmap-backed DB, reload it with `use_memmap=True`, and verify vectors match normalized values.
- Verify `np.load(path, mmap_mode="r+")` can open the saved vector file.
- Add a regression test that raw `.npy` header bytes are not interpreted as vector data.
- Verify `flush()` persists in-place vector updates after reload.

Acceptance checks:

- Existing memmap tests pass.
- A query against a reloaded memmap DB returns the same top result as the non-memmap path.
- Loading a large memmap DB does not materialize the full vector matrix in memory.

## 2. Metadata Indexes for Common Filters

Goal: reduce filtered query overhead for simple dict filters by avoiding repeated Python scans over `_docs`.

Current code area:

- `PicoVectorDB.__init__()`
- `PicoVectorDB._load_or_init()`
- `PicoVectorDB.upsert()`
- `PicoVectorDB.delete()`
- `PicoVectorDB.vacuum()`
- `PicoVectorDB.query()`

Implementation outline:

- Add an optional constructor argument such as `indexed_fields: Optional[list[str]] = None`.
- Maintain `self._meta_indexes: dict[str, dict[Any, set[int]]]` for configured fields.
- Build indexes on load from `_docs` and `_active_indices`.
- Update indexes during insert, update, delete, and vacuum.
- In `query()`, detect supported dict filters:
  - `{field: value}`
  - `{field: {"$in": [...]}}`
- If the field is indexed, produce `candidate_idx` from the index instead of scanning documents.
- If the field is not indexed, keep the current simple dict fallback behavior.
- Keep callable `where` filters unchanged.

Tests:

- Verify indexed equality filters return the same IDs and order as current unindexed filters.
- Verify indexed `$in` filters return the same IDs and order as current unindexed filters.
- Verify update changes remove stale index entries and add new ones.
- Verify delete and vacuum remove deleted rows from indexes.
- Verify index rebuild on load preserves filtered query results.

Acceptance checks:

- Indexed filter candidate selection is O(number of matching rows) rather than O(active rows).
- Query results are identical to the current dict-filter behavior.
- Unindexed filters and callable filters remain backward compatible.

## 3. Backend Selection Heuristic

Goal: choose the fastest read/query backend for the query shape instead of always using FAISS when available and unfiltered.

Current code area:

- `PicoVectorDB.query()`
- FAISS initialization and `_rebuild_faiss()`
- NumPy top-k logic in `query()`

Implementation outline:

- Add a query backend mode, for example `query_backend: Literal["auto", "numpy", "faiss"] = "auto"`.
- Preserve current behavior under `query_backend="faiss"` when FAISS is available.
- Preserve exact NumPy behavior under `query_backend="numpy"`.
- In `auto` mode, choose based on:
  - active row count
  - candidate count after filters
  - batch query size
  - `top_k`
  - whether FAISS is dirty and would need query-time rebuild
- Start with conservative thresholds, such as:
  - use NumPy for small candidate sets or filtered candidate sets
  - use NumPy if FAISS is dirty and the caller has not opted into query-time rebuild
  - use FAISS for large unfiltered candidate sets when the index is current
- Store the selected backend in a debug/testing hook like `_last_query_backend`.
- Keep result shape and metadata unchanged.

Tests:

- Verify explicit `"numpy"` mode never calls FAISS.
- Verify explicit `"faiss"` mode uses FAISS when available.
- Verify `"auto"` chooses NumPy for small datasets and restricted candidate sets.
- Verify `"auto"` chooses FAISS for large unfiltered datasets when FAISS is clean.
- Verify FAISS and NumPy paths return compatible results on deterministic simple data.

Acceptance checks:

- Backward-compatible default results.
- No FAISS rebuild occurs inside a query when auto mode chooses NumPy due to dirty index state.
- Benchmark results show no regression for small exact-search workloads.

## 4. Configurable FAISS Rebuild Policy

Goal: avoid unexpected query latency spikes caused by lazy FAISS rebuilds.

Current code area:

- Dirty flag handling in `upsert()` and `delete()`
- Query-time rebuild block in `query()`
- `rebuild_index()`
- `_rebuild_faiss()`

Implementation outline:

- Add a constructor argument such as `faiss_rebuild_policy: Literal["lazy", "manual", "eager"] = "lazy"`.
- Keep `"lazy"` as the backward-compatible default.
- Under `"manual"`, mutating operations mark FAISS dirty, but `query()` does not rebuild; `query()` should either:
  - use NumPy in auto mode, or
  - raise a clear error if the caller explicitly forces FAISS while dirty.
- Under `"eager"`, mutating operations rebuild or incrementally update FAISS before returning.
- Ensure `rebuild_index()` remains the explicit repair path for manual mode.
- Add a lightweight status field to `stats()`, for example `faiss_dirty`.

Tests:

- Lazy mode preserves current query-triggered rebuild behavior.
- Manual mode query does not rebuild FAISS implicitly.
- Manual mode plus `rebuild_index()` makes FAISS available again.
- Eager mode leaves `_dirty == False` after mutation when FAISS is present.
- `stats()` exposes dirty state.

Acceptance checks:

- Users can guarantee that a read query will not pay rebuild cost by selecting manual mode plus auto/NumPy fallback.
- Existing tests relying on lazy rebuild behavior still pass under the default policy.

## 5. Adaptive Filtered Top-K Candidate Expansion

Goal: reduce underfilled filtered results without over-fetching too many candidates for every filtered query.

Current code area:

- NumPy filtered query path in `query()`
- `_adaptive_buffer`
- `_last_k_eff`

Implementation outline:

- Replace fixed `top_k + adaptive_buffer` with a selectivity-aware estimate.
- Estimate selectivity from candidate count:
  - If dict/index filtering produces a candidate set before scoring, score exactly that set and use `min(top_k, candidate_count)`.
  - If callable filtering must be applied after ranking, maintain an estimated pass rate per callable identity or use a conservative one-query local loop.
- For callable filters, consider iterative expansion:
  - Start with `k_eff = min(top_k + adaptive_buffer, candidate_count)`.
  - Build results.
  - If results underfill and candidates remain, expand `k_eff` geometrically and repeat top-k extraction or use a larger partial selection.
- Cap expansion at the candidate count.
- Expose debug hooks for final `k_eff` and number of expansion rounds.

Tests:

- Existing adaptive-buffer tests continue to pass.
- Sparse callable filter, such as 1 percent selectivity, fills `top_k` when enough matches exist.
- Dense callable filter does not expand beyond a small candidate window.
- Dict/index filters avoid unnecessary adaptive expansion because filtering happens before scoring.

Acceptance checks:

- Filtered queries return up to `top_k` whenever enough matching candidates exist.
- Sparse filters improve result fill rate without always sorting the full candidate set.
- Dense filters do not regress versus the fixed-buffer behavior.

## 6. Lower Free-Slot Reuse for Read Locality

Goal: improve active row locality and predictable scan order for delete-heavy stores.

Current code area:

- `_free` initialization in `_load_or_init()`
- `_free` use in `upsert()`
- `_active_indices` maintenance
- `delete()`
- `vacuum()`

Implementation outline:

- Change `_free` from LIFO behavior to a min-oriented structure:
  - Simple option: keep `_free` sorted and pop index `0` for smaller stores.
  - Better option: use `heapq` for deleted slot reuse.
- Ensure preallocated stores initially allocate slots in ascending order.
- Keep `_active_indices` either sorted or cheaply sortable when query paths benefit from contiguous access.
- Avoid reordering visible query results beyond score ordering.
- Measure whether sorted active rows reduce cache misses or candidate slicing overhead for delete-heavy workloads.

Tests:

- Delete several rows, insert new rows, and verify reused indices are the lowest available slots.
- Verify `get_all()` active order remains deterministic.
- Verify query results remain score-ordered.
- Verify vacuum still compacts correctly.

Acceptance checks:

- Delete-heavy benchmark scenarios show equal or better query latency.
- No behavior regression in ID lookup, deletion, or active count.

## 7. Query-Focused Benchmark Coverage

Goal: make read/query performance changes measurable and repeatable before implementation work starts.

Current code area:

- `bench/numpy_query_profiler.py`
- `bench/README.md`
- existing tests around argsort, filtering, FAISS, and memmap

Implementation outline:

- Extend the profiler to cover:
  - exact NumPy baseline
  - FAISS/HNSW clean index
  - FAISS dirty index under lazy/manual/auto behavior
  - memmap load and query
  - dict equality filters
  - dict `$in` filters
  - callable filters at 50 percent, 10 percent, and 1 percent selectivity
  - delete-heavy datasets before and after vacuum
- Emit CSV/JSON rows with:
  - backend selected
  - active rows
  - candidate rows
  - query batch size
  - `top_k`
  - mean, p50, p95, and p99 latency
  - expansion rounds and final `k_eff` where applicable
- Add benchmark presets small enough for local development and larger presets for release profiling.
- Document benchmark commands in `bench/README.md`.

Tests:

- Add a smoke test for benchmark scenario generation if practical.
- Keep performance assertions out of unit tests unless they are structural, such as verifying selected backend or candidate count.

Acceptance checks:

- Each query-performance change has a before/after measurement path.
- Benchmark output distinguishes algorithmic improvements from write/setup cost.
- The README documents how to reproduce query-specific measurements.

## Suggested Order

1. Add benchmark coverage first, so each later change has a baseline.
2. Fix `.npy`-aware memmap loading, because it affects correctness and read-path memory behavior.
3. Add backend selection and FAISS rebuild policy together, because their read-latency decisions overlap.
4. Add metadata indexes for dict filters.
5. Replace fixed adaptive buffer with selectivity-aware expansion.
6. Evaluate lower free-slot reuse after delete-heavy benchmarks can show whether it helps query latency.
