# Improvement Ideas

This document identifies candidate improvements only. It is not an implementation plan.

## Performance

- Batch-normalize vectors in `upsert()` instead of normalizing one item at a time.
- Avoid repeated full-matrix copies when growing the in-memory vector array; use a growth buffer, chunked storage, or a preallocation strategy for non-memmap stores.
- Use `.npy`-aware memory mapping for persisted vectors and avoid converting appended memmap-backed data into an in-memory array.
- Maintain optional metadata indexes for common `where` filters, such as equality and `$in`, to avoid Python-loop scans over documents.
- Add a backend selection heuristic so small datasets use exact NumPy search while larger datasets can use FAISS/HNSW when it is likely to win.
- Make FAISS rebuild policy configurable, including lazy, eager, and manual modes, because first-query rebuilds can create latency spikes.
- Improve filtered top-k retrieval by adapting candidate expansion to observed filter selectivity rather than using a fixed adaptive buffer.
- Reuse lower free slots first in preallocated stores to improve locality and make active row order more predictable.
- Add benchmark coverage for filtered queries, delete-heavy workloads, memmap stores, and mixed upsert/query workloads.

## Usability

- Validate constructor options at runtime, especially unsupported metrics, negative tuning values, and invalid FAISS/HNSW parameters.
- Provide clearer errors for malformed upsert items, missing `_vector_`, invalid IDs, non-JSON-serializable metadata, and invalid `top_k`.
- Document all public tuning knobs, including `adaptive_buffer`, `argsort_threshold`, `faiss_threads`, HNSW parameters, and related environment variables.
- Offer an optional `picovdb[faiss]` package extra for users who want FAISS acceleration.
- Add a context manager or explicit lifecycle pattern for common create/upsert/save usage.
- Clarify ID semantics: whether IDs are strings only, any JSON-serializable scalar, or arbitrary hashable values.
- Consider returning a copy from `get_additional_data()` so callers do not accidentally mutate internal state.
- Improve query result consistency for empty databases and empty candidate sets so single-vector queries return `[]`, not `[[]]`.
- Add higher-level APIs for common metadata filters instead of requiring users to choose between dict filters and callables.
- Expand README examples to cover deletes, filtered queries, memmap usage, FAISS behavior, and vacuuming.

## Robustness

- Load `.npy` vector files with `np.load(..., mmap_mode="r+")` or `np.lib.format.open_memmap()` instead of raw `np.memmap`, which does not account for the `.npy` header.
- Validate persisted state on load: vector shape, embedding dimension, IDs length, metadata length, active/deleted consistency, and file compatibility.
- Add a manifest or transaction marker so multi-file saves cannot leave mixed old/new files after a partial failure.
- Add process-level file locking for save/load paths to avoid corruption when multiple processes access the same storage files.
- Make snapshot reads truly stable under concurrent writes by copying candidate vectors or using a versioned/copy-on-write storage strategy.
- Prevent writer starvation in `_RWLock` by tracking waiting writers or using a fair reader/writer lock.
- Handle FAISS incremental-update fallback more defensively if `remove_ids()` fails or removes fewer IDs than expected.
- Clean up unused locking state and ensure decorated methods preserve names/signatures with `functools.wraps`.
- Validate persisted FAISS indexes beyond dimension, including expected active count and ID coverage.
- Add crash/corruption tests for partial saves, malformed JSON, missing files, truncated vector files, and mismatched metadata.

## Algorithm

- Add explicit support for additional metrics, such as inner product and L2 distance, or reject unsupported metrics clearly.
- Revisit zero-vector behavior; mapping zero vectors to the first basis vector is deterministic but can bias cosine search results.
- Offer an exact FAISS `IndexFlatIP` option for users who prefer exact search over HNSW approximation.
- Expose recall-oriented search controls more explicitly, including per-query and database-level HNSW `efSearch` guidance.
- Explore hybrid filtered search strategies that combine metadata prefiltering with vector search rather than always falling back to NumPy for restricted candidate sets.
- Consider maintaining tombstone-aware compact indexes so delete-heavy workloads do not depend on frequent full rebuilds or vacuuming.
- Add optional score calibration or normalization metadata so users can interpret `better_than` thresholds consistently across metrics and backends.
- Support batch query streaming or chunked evaluation for very large query batches to limit peak score-matrix memory.
- Explore approximate preselection in NumPy mode, such as blockwise top-k, to avoid materializing the full query-by-database score matrix.
