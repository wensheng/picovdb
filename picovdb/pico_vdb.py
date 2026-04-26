"""
PicoVectorDB: A simple and fast vector database
"""

import os
import json
import hashlib
import heapq
import logging
import warnings
import time
from typing import Any, Callable, Literal, Optional, Union
from threading import RLock
import threading
from contextlib import contextmanager

import numpy as np

# optional FAISS --------------------------------------------------------------
try:
    import faiss  # type: ignore
    _HAS_FAISS = True
except ImportError:  # pragma: no cover
    _HAS_FAISS = False


Float = np.float32
HNSW_M = 32  # number of connections each vertex will have
HNSW_EFC = 40  # depth of layers explored during index construction
HNSW_EFS = 32  # depth of layers explored during search
ADAPTIVE_BUFFER = 32  # extra candidates to fetch under filters
AUTO_FAISS_MIN_CANDIDATES = 4096
K_ID = "_id_"
K_VECTOR = "_vector_"
K_METRICS = "_metrics_"

logger = logging.getLogger("picovdb")

# -----------------------------------------------------------------------------
# Utility functions
# -----------------------------------------------------------------------------


def _ids_path(base: str) -> str:
    return f"{base}.ids.json"


def _meta_path(base: str) -> str:
    return f"{base}.meta.json"


def _vecs_path(base: str) -> str:
    return f"{base}.vecs.npy"


def _hash_vec(v: np.ndarray) -> str:
    return hashlib.md5(v.tobytes()).hexdigest()


def _normalize(v: np.ndarray) -> np.ndarray:
    # Single-pass normalization with zero-safe handling (no recursion)
    vec = np.asarray(v, dtype=Float)
    n = float(np.linalg.norm(vec))
    if n == 0.0:
        # deterministically map zero to a unit vector on first axis
        out = np.zeros_like(vec, dtype=Float)
        if out.size:
            out.flat[0] = Float(1.0)
        return out
    return (vec / n).astype(Float, copy=False)


def _to_c_f32(a: np.ndarray) -> np.ndarray:
    """Return a C-contiguous float32 view/copy of the array."""
    return np.ascontiguousarray(a, dtype=Float)


def _is_hashable(value: Any) -> bool:
    try:
        hash(value)
    except TypeError:
        return False
    return True


def _load_vectors_file(path: str, count: int, dim: int, use_memmap: bool) -> np.ndarray:
    """Load and validate a persisted .npy vector matrix."""
    if use_memmap:
        arr = np.load(path, mmap_mode="r+")
        if arr.dtype != np.dtype(Float):
            raise ValueError(
                f"vector file dtype mismatch: expected {np.dtype(Float)}, got {arr.dtype}"
            )
    else:
        arr = _to_c_f32(np.load(path))
    expected_shape = (count, dim)
    if arr.shape != expected_shape:
        raise ValueError(
            f"vector file shape mismatch: expected {expected_shape}, got {arr.shape}"
        )
    return arr


# -----------------------------------------------------------------------------
# Main class
# -----------------------------------------------------------------------------


def _timed(name: str):
    """Decorator for DEBUG-level timing."""

    def decorator(func):
        def wrapper(*args, **kwargs):
            start = time.perf_counter()
            result = func(*args, **kwargs)
            end = time.perf_counter()
            logger.debug("%s took %.4f ms", name, (end - start) * 1000)
            return result

        return wrapper

    return decorator


class PicoVectorDB:
    """Cosine‑only vector DB with metadata persistence.

    * Saves **both** quick‑load ids file and full metadata file (*my_store.ids.json* + *my_store.meta.json*).
    * Stores contiguous float32 matrix for fast similarity search.
    * Supports optional Faiss acceleration for large datasets.
    """

    def __init__(
        self,
        embedding_dim: int = 1024,
        metric: Literal["cosine"] = "cosine",
        storage_file: str = "picovdb",
        use_memmap: bool = False,
        capacity: Optional[int] = None,
        no_faiss: bool = False,
        query_backend: Literal["auto", "numpy", "faiss"] = "faiss",
        faiss_rebuild_policy: Literal["lazy", "manual", "eager"] = "lazy",
        indexed_fields: Optional[list[str]] = None,
        faiss_threads: Optional[int] = None,
        # FAISS HNSW tunables
        hnsw_m: Optional[int] = None,
        hnsw_ef_construction: Optional[int] = None,
        # Back-compat name kept; prefer `hnsw_ef_search_default` if both provided
        ef_search_default: Optional[int] = None,
        hnsw_ef_search_default: Optional[int] = None,
        # Threshold ratio deciding incremental vs full rebuild (changes/ntotal)
        faiss_incremental_threshold_ratio: float = 0.2,
        # NumPy top-k tuning knobs
        adaptive_buffer: Optional[int] = None,
        argsort_threshold: Optional[float] = None,
    ) -> None:
        # Initialize RWLock for thread safety
        self._lock = RLock()
        self._rwlock = _RWLock()
        self.dim = embedding_dim
        self.metric = metric
        self._path = storage_file
        self._use_memmap = use_memmap
        self._capacity = capacity
        if query_backend not in {"auto", "numpy", "faiss"}:
            raise ValueError("query_backend must be one of: auto, numpy, faiss")
        if faiss_rebuild_policy not in {"lazy", "manual", "eager"}:
            raise ValueError(
                "faiss_rebuild_policy must be one of: lazy, manual, eager"
            )
        self._query_backend = query_backend
        self._faiss_rebuild_policy = faiss_rebuild_policy

        # in‑memory parallel lists ------------------------------------------------
        self._vectors: np.ndarray  # (N, dim) float32 & L2‑normalised
        self._ids: list[str]
        self._docs: list[Optional[dict[str, Any]]]
        self._free: list[int] = []
        self._id2idx: dict[str, int] = {}
        self._additional: dict[str, Any] = {}
        self._indexed_fields = tuple(indexed_fields or [])
        self._meta_indexes: dict[str, dict[Any, set[int]]] = {
            field: {} for field in self._indexed_fields
        }
        # Active (non-deleted) row indices for fast filtering
        self._active_indices: np.ndarray = np.empty(0, dtype=np.int64)

        # HNSW params (store resolved values)
        self._hnsw_m: int = int(hnsw_m) if hnsw_m is not None else HNSW_M
        self._hnsw_efc: int = (
            int(hnsw_ef_construction)
            if hnsw_ef_construction is not None
            else HNSW_EFC
        )
        # NumPy tuning knobs with env fallbacks
        ab_env = os.getenv("PICOVDB_ADAPTIVE_BUFFER")
        thr_env = os.getenv("PICOVDB_ARGSORT_THRESHOLD")
        self._adaptive_buffer: int = (
            int(adaptive_buffer)
            if adaptive_buffer is not None
            else (int(ab_env) if ab_env is not None else ADAPTIVE_BUFFER)
        )
        self._argsort_threshold: float = (
            float(argsort_threshold)
            if argsort_threshold is not None
            else (float(thr_env) if thr_env is not None else 0.2)
        )
        # Debug/testing hooks
        self._last_topk_strategy: Optional[str] = None
        self._last_k_eff: Optional[int] = None
        self._last_expansion_rounds: Optional[int] = None
        self._last_query_backend: Optional[str] = None

        # faiss index ---------------------------------------------------------
        # self._faiss = faiss.IndexFlatIP(self.dim) if _HAS_FAISS else None
        if _HAS_FAISS and not no_faiss:
            base = faiss.IndexHNSWFlat(
                self.dim, self._hnsw_m, faiss.METRIC_INNER_PRODUCT
            )
            base.hnsw.efConstruction = self._hnsw_efc
            self._faiss = faiss.IndexIDMap2(base)
            # optionally set FAISS threads (env/arg override, with macOS-safe default)
            try:
                # precedence: explicit arg -> env -> Darwin default(1) -> none
                env_thr = os.getenv("PICOVDB_FAISS_THREADS")
                thr: Optional[int]
                if faiss_threads is not None:
                    thr = int(faiss_threads)
                elif env_thr is not None:
                    thr = int(env_thr)
                else:
                    thr = None
                if thr is not None and hasattr(faiss, "omp_set_num_threads"):
                    faiss.omp_set_num_threads(thr)  # type: ignore[attr-defined]
            except Exception:
                pass
        else:
            self._faiss = None
        # dirty flag for lazy FAISS rebuilds
        self._dirty: bool = False
        # Track pending FAISS incremental updates
        self._faiss_pending_add: set[int] = set()
        self._faiss_pending_remove: set[int] = set()
        # Threshold for incremental vs full rebuild
        self._faiss_incr_threshold_ratio: float = float(
            faiss_incremental_threshold_ratio
        )
        # Debug/testing: record last rebuild mode ("incremental"|"full")
        self._last_faiss_rebuild_mode: Optional[str] = None
        # default efSearch for FAISS HNSW
        # prefer new kwarg if provided, otherwise fall back to legacy name
        if hnsw_ef_search_default is not None:
            self._faiss_ef_search = int(hnsw_ef_search_default)
        elif ef_search_default is not None:
            self._faiss_ef_search = int(ef_search_default)
        else:
            self._faiss_ef_search = HNSW_EFS

        self._load_or_init()

    # ---------------------------------------------------------------------
    # Persistence helpers
    # ---------------------------------------------------------------------

    @_timed("load")
    def _load_or_init(self) -> None:
        ids_file, vecs_file, meta_file = (
            _ids_path(self._path),
            _vecs_path(self._path),
            _meta_path(self._path),
        )
        if os.path.exists(ids_file) and os.path.exists(vecs_file):
            logger.info("Loading existing DB …")
            # ids ----------------------------------------------------------------
            with open(ids_file, "r", encoding="utf‑8") as f:
                self._ids = json.load(f)
            count = len(self._ids)
            self._vectors = _load_vectors_file(
                vecs_file, count, self.dim, self._use_memmap
            )
            # metadata (optional) ----------------------------------------------
            if os.path.exists(meta_file):
                with open(meta_file, "r", encoding="utf‑8") as f:
                    meta_json = json.load(f)
                self._docs = meta_json.get("data", [None] * count)
                self._additional = meta_json.get("additional_data", {})
            else:
                self._docs = [None] * count
            # build maps & free list ------------------------------------------
            for i, (_id, doc) in enumerate(zip(self._ids, self._docs)):
                if doc is None:
                    self._free.append(i)
                else:
                    if _id is not None:
                        self._id2idx[_id] = i
            heapq.heapify(self._free)
            # build active indices (non-deleted positions)
            if self._id2idx:
                self._active_indices = np.fromiter(
                    (idx for idx in self._id2idx.values()), dtype=np.int64
                )
            else:
                self._active_indices = np.empty(0, dtype=np.int64)
            self._rebuild_meta_indexes()
            if self._faiss is not None:
                faiss_path = vecs_file + ".faiss"
                if os.path.exists(faiss_path):
                    try:
                        idx = faiss.read_index(faiss_path)
                        # validate dimension; for IDMap2, d is available on the wrapper
                        d = getattr(idx, "d", None)
                        if d is None and hasattr(idx, "index"):
                            d = getattr(idx.index, "d", None)  # type: ignore[attr-defined]
                        if d != self.dim:
                            logger.warning(
                                "FAISS index dim %s != expected %s; rebuilding",
                                d,
                                self.dim,
                            )
                            self._rebuild_faiss()
                        else:
                            self._faiss = idx
                    except Exception:
                        logger.warning("Failed to read FAISS index; rebuilding")
                        self._rebuild_faiss()
                else:
                    self._rebuild_faiss()
                self._dirty = False
            logger.info("Loaded %d active / %d total vectors", len(self._id2idx), count)
        else:
            if self._use_memmap and self._capacity is not None:
                # Pre-allocate memmap file
                self._vectors = np.lib.format.open_memmap(
                    vecs_file,
                    mode="w+",
                    dtype=Float,
                    shape=(self._capacity, self.dim),
                )
                self._ids = [None] * self._capacity
                self._docs = [None] * self._capacity
                self._free = list(range(self._capacity))
            else:
                self._ids, self._docs = [], []
                self._vectors = np.empty((0, self.dim), dtype=Float)
            self._active_indices = np.empty(0, dtype=np.int64)
            logger.info("No persisted data – fresh DB")
            self._dirty = False

    def size(self) -> int:
        """
        Deprecated: returns total slots (including deleted placeholders).
        Use `count()` for active item count. A `capacity()` method will be provided later.
        """
        warnings.warn(
            "size() is deprecated: use count() for active items; capacity() will be added in a future release.",
            DeprecationWarning,
            stacklevel=2,
        )
        with self._rwlock.read_lock():
            return len(self._ids)

    def capacity(self) -> int:
        """
        Returns total slots (including deleted placeholders).
        Use `count()` for active item count.
        """
        with self._rwlock.read_lock():
            return len(self._ids)

    def count(self) -> int:
        """Return the number of active (non-deleted) items."""
        with self._rwlock.read_lock():
            return len(self._id2idx)

    @_timed("save")
    def save(self) -> None:
        """
        Persist the current state of the database atomically, overwriting existing files.
        Writes to temporary files and replaces them to avoid corruption.
        """
        with self._rwlock.write_lock():
            ids_file, vecs_file, meta_file = (
                _ids_path(self._path),
                _vecs_path(self._path),
                _meta_path(self._path),
            )
            # Use temporary files for atomic writes
            tmp_ids_file = f"{ids_file}.tmp"
            tmp_vecs_file_base = f"{self._path}.vecs.tmp"  # No .npy extension
            tmp_vecs_file = f"{tmp_vecs_file_base}.npy"
            tmp_meta_file = f"{meta_file}.tmp"
            faiss_file = f"{vecs_file}.faiss"
            tmp_faiss_file = f"{faiss_file}.tmp"

            try:
                # ids quick‑load file --------------------------------------------------
                with open(tmp_ids_file, "w", encoding="utf‑8") as f:
                    json.dump(self._ids, f, ensure_ascii=False)

                # vectors -------------------------------------------------------------
                np.save(tmp_vecs_file_base, self._vectors)  # np.save adds .npy
                if self._faiss:
                    if self._dirty:
                        # Ensure on-disk index reflects current vectors
                        self._rebuild_faiss()
                        self._dirty = False
                    faiss.write_index(self._faiss, tmp_faiss_file)

                # full metadata -------------------------------------------------------
                meta_json = {
                    "embedding_dim": self.dim,
                    "data": self._docs,
                    "additional_data": self._additional,
                }
                with open(tmp_meta_file, "w", encoding="utf‑8") as f:
                    json.dump(meta_json, f, ensure_ascii=False)

                # Atomically replace old files with new ones
                os.replace(tmp_ids_file, ids_file)
                os.replace(tmp_vecs_file, vecs_file)
                os.replace(tmp_meta_file, meta_file)
                if self._faiss and os.path.exists(tmp_faiss_file):
                    os.replace(tmp_faiss_file, faiss_file)

                logger.info("Saved %d vectors", len(self._ids))
            finally:
                # Clean up temporary files in case of an error
                for tmp_file in [
                    tmp_ids_file,
                    tmp_vecs_file,
                    tmp_meta_file,
                    tmp_faiss_file,
                ]:
                    if os.path.exists(tmp_file):
                        try:
                            os.remove(tmp_file)
                        except OSError:
                            pass

    def flush(self) -> None:
        """
        If using memmap, flushes changes to disk. No-op otherwise.
        """
        with self._rwlock.read_lock():
            if self._use_memmap and isinstance(self._vectors, np.memmap):
                self._vectors.flush()

    def upsert(self, items: list[dict[str, Any]]) -> dict[str, list[str]]:
        """---------------------------------------------------------------------
        # Mutators
        """
        with self._rwlock.write_lock():
            report: dict[str, list[str]] = {"update": [], "insert": []}
            new_vecs, new_ids, new_docs = [], [], []
            new_active: list[int] = []
            for item in items:
                # Coerce and validate vector shape
                vec_raw = np.ascontiguousarray(item[K_VECTOR], dtype=Float)
                if vec_raw.ndim != 1:
                    raise ValueError(
                        f"upsert vector must be 1D with length {self.dim}; got shape {tuple(vec_raw.shape)}"
                    )
                if vec_raw.shape[0] != self.dim:
                    raise ValueError(
                        f"upsert vector dim mismatch: expected {self.dim}, got {vec_raw.shape[0]}"
                    )
                vec = _normalize(vec_raw)
                meta = {k: v for k, v in item.items() if k != K_VECTOR}
                item_id = (
                    meta.get(K_ID) if meta.get(K_ID) is not None else _hash_vec(vec)
                )
                meta[K_ID] = item_id
                if item_id in self._id2idx:
                    idx = self._id2idx[item_id]
                    self._remove_doc_from_meta_indexes(idx, self._docs[idx])
                    self._vectors[idx] = vec
                    self._docs[idx] = meta
                    self._add_doc_to_meta_indexes(idx, meta)
                    report["update"].append(item_id)
                else:
                    if self._free:
                        idx = heapq.heappop(self._free)
                        self._vectors[idx] = vec
                        self._ids[idx] = item_id
                        self._docs[idx] = meta
                        self._add_doc_to_meta_indexes(idx, meta)
                        new_active.append(idx)
                    else:
                        if self._capacity is not None:
                            raise ValueError("Database capacity exceeded")
                        new_vecs.append(vec)
                        new_ids.append(item_id)
                        new_docs.append(meta)
                        idx = len(self._ids) + len(new_ids) - 1
                        self._add_doc_to_meta_indexes(idx, meta)
                        new_active.append(idx)
                    self._id2idx[item_id] = idx
                    report["insert"].append(item_id)
            # bulk append ---------------------------------------------------------
            if new_vecs:
                stacked = np.vstack(new_vecs)
                if not self._ids:
                    self._vectors = _to_c_f32(stacked)
                else:
                    if self._use_memmap and isinstance(self._vectors, np.memmap):
                        logger.warning(
                            "Appending to a memmapped file converts it to an in-memory numpy array, "
                            "doubling memory usage. For large datasets, consider pre-allocating "
                            "capacity or using a different growth strategy."
                        )
                    self._vectors = _to_c_f32(np.vstack([self._vectors, stacked]))
                self._ids.extend(new_ids)
                self._docs.extend(new_docs)
            # update active indices
            if new_active:
                if self._active_indices.size:
                    self._active_indices = np.sort(
                        np.append(
                            self._active_indices,
                            np.asarray(new_active, dtype=np.int64),
                        )
                    )
                else:
                    self._active_indices = np.sort(
                        np.asarray(new_active, dtype=np.int64)
                    )
            if self._faiss is not None:
                # Track incremental changes: updates and inserts
                for item in items:
                    item_id = item.get(K_ID)
                    if item_id is None:
                        continue
                    idx = self._id2idx.get(item_id)
                    if idx is None:
                        continue
                    # For existing id updates, ensure remove then add
                    # We cannot distinguish here between update vs insert easily; treat all as add
                    # and if the id existed before, also mark remove.
                    # A safe approach: if item_id was in report["update"], mark remove+add; else add only.
                
                for sid in report["update"]:
                    idx = self._id2idx.get(sid)
                    if idx is not None:
                        self._faiss_pending_remove.add(int(idx))
                        self._faiss_pending_add.add(int(idx))
                for sid in report["insert"]:
                    idx = self._id2idx.get(sid)
                    if idx is not None:
                        self._faiss_pending_add.add(int(idx))
                # Mark dirty so a lazy rebuild (incremental or full) occurs on next FAISS use
                self._mark_faiss_dirty()
            return report

    def store_additional_data(self, **kwargs) -> None:
        """Store additional data in the metadata file.

        This data is not used for vector search, but can be useful for storing
        other information related to the vectors.
        """
        with self._rwlock.write_lock():
            self._additional.update(kwargs)

    def get_additional_data(self) -> dict[str, Any]:
        """Get additional data stored in the metadata file."""
        with self._rwlock.read_lock():
            return self._additional

    def delete(self, ids: list[str]) -> list[str]:
        """Delete vectors by IDs, return deleted IDs."""
        with self._rwlock.write_lock():
            removed = []
            removed_idxs: list[int] = []
            for _id in ids:
                idx = self._id2idx.pop(_id, None)
                if idx is not None:
                    self._remove_doc_from_meta_indexes(idx, self._docs[idx])
                    self._docs[idx] = None
                    self._vectors[idx].fill(0)
                    heapq.heappush(self._free, idx)
                    removed_idxs.append(idx)
                    removed.append(_id)
            # update active indices by removing deleted rows
            if removed_idxs and self._active_indices.size:
                to_remove = np.asarray(removed_idxs, dtype=np.int64)
                mask = ~np.isin(self._active_indices, to_remove)
                self._active_indices = self._active_indices[mask]
            if removed and self._faiss is not None:
                # Track removed indices for incremental FAISS update
                for idx in removed_idxs:
                    self._faiss_pending_remove.add(int(idx))
                self._mark_faiss_dirty()
            return removed

    @_timed("query")
    def query(
        self,
        query_vecs: np.ndarray,
        top_k: int = 10,
        better_than: Optional[float] = None,
        where: Optional[Union[dict[str, Any], Callable[[dict[str, Any]], bool]]] = None,
        ids: Optional[list[str]] = None,
        # Back-compat: `ef_search`; new alias `hnsw_ef_search`
        ef_search: Optional[int] = None,
        hnsw_ef_search: Optional[int] = None,
        query_backend: Optional[Literal["auto", "numpy", "faiss"]] = None,
    ) -> Union[list[list[dict[str, Any]]], list[dict[str, Any]]]:
        """Query the database.

        For the NumPy path, snapshots read-only references under the read lock and releases
        the lock before heavy math to improve concurrency. For the FAISS path, keeps the
        read lock held to avoid concurrent mutation of the index during search.

        Performance note:
        - The `where` filter is evaluated in Python over candidate documents. On large datasets this
          can be a bottleneck. For best performance, pre-filter candidates using the `ids` parameter
          when possible. Simple dict patterns like `{key: value}` or `{key: {"$in": [...]}}` are
          recognized and prefiltered efficiently, but arbitrary callables still incur Python-loop cost.
        """
        # Prepare and validate input first (no lock needed)
        raw = np.ascontiguousarray(query_vecs, dtype=Float)
        if raw.ndim == 1:
            if raw.shape[0] != self.dim:
                raise ValueError(
                    f"query vector dim mismatch: expected {self.dim}, got {raw.shape[0]}"
                )
            is_single = True
        elif raw.ndim == 2:
            if raw.shape[1] != self.dim:
                raise ValueError(
                    f"query vectors dim mismatch: expected last dim {self.dim}, got {raw.shape[1]}"
                )
            is_single = False
        else:
            raise ValueError(
                f"query expects 1D or 2D array with last dim {self.dim}; got shape {tuple(raw.shape)}"
            )
        vecs = raw[None, :] if is_single else raw
        num_q = vecs.shape[0]
        # Normalize queries (no lock)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        zero_mask = norms.squeeze(-1) == 0
        if np.any(zero_mask):
            vecs = vecs.copy()
            vecs[zero_mask] = 0
            vecs[zero_mask, 0] = 1.0
            norms = np.where(zero_mask[:, None], 1.0, norms)
        vecs = (vecs / norms).astype(Float, copy=False)

        # Snapshot under read lock
        with self._rwlock.read_lock():
            if not self._id2idx:
                return [[] for _ in range(num_q)]
            use_faiss = self._faiss is not None
            dirty_at_snapshot = self._dirty
            # Views under lock (no copies yet)
            vectors_view = self._vectors
            active_idx_view = self._active_indices
            ids_view = self._ids
            docs_view = self._docs
            # Build candidate indices from filters
            candidate_idx: Optional[np.ndarray] = None
            if ids is not None:
                mapped = [self._id2idx.get(s) for s in ids]
                mapped = [m for m in mapped if m is not None]
                if mapped:
                    candidate_idx = np.asarray(sorted(set(mapped)), dtype=np.int64)
                else:
                    candidate_idx = np.empty(0, dtype=np.int64)
            if where is not None:
                # Pattern-aware prefilter: dict forms for eq / $in
                def _eval_where_simple(idx_arr: np.ndarray) -> np.ndarray:
                    # Return subset of idx_arr satisfying simple dict where; if unsupported, return sentinel -1
                    # Supported: {key: value} (equality), {key: {"$in": [..]}}
                    nonlocal where
                    indexed = self._candidate_indices_from_meta_index(where)
                    if indexed is not None:
                        if idx_arr.size == active_idx_view.size:
                            return indexed
                        return np.intersect1d(
                            idx_arr, indexed, assume_unique=False
                        ).astype(np.int64, copy=False)
                    if isinstance(where, dict) and len(where) == 1:
                        (k, v), = where.items()  # type: ignore[misc]
                        if isinstance(v, dict) and set(v.keys()) == {"$in"}:
                            values = set(v["$in"])  # type: ignore[index]
                            sel = [
                                i
                                for i in idx_arr
                                if (docs_view[i] is not None and docs_view[i].get(k) in values)
                            ]
                            return np.asarray(sel, dtype=np.int64)
                        else:
                            # treat as equality or truthy compare
                            sel = [
                                i
                                for i in idx_arr
                                if (docs_view[i] is not None and docs_view[i].get(k) == v)
                            ]
                            return np.asarray(sel, dtype=np.int64)
                    # unsupported -> use generic callable path if provided
                    return np.asarray([-1], dtype=np.int64)

                base_idx = candidate_idx if candidate_idx is not None else active_idx_view
                filtered = _eval_where_simple(base_idx)
                if filtered.size == 1 and filtered[0] == -1:
                    # Fallback to generic callable where
                    mask = [
                        where(docs_view[i]) if docs_view[i] is not None else False  # type: ignore[misc]
                        for i in active_idx_view
                    ]
                    filtered_full = active_idx_view[np.asarray(mask, dtype=bool)]
                    if candidate_idx is None:
                        candidate_idx = filtered_full
                    else:
                        candidate_idx = np.intersect1d(
                            candidate_idx, filtered_full, assume_unique=False
                        )
                else:
                    candidate_idx = filtered
            if candidate_idx is None:
                candidate_idx = active_idx_view

        backend = query_backend if query_backend is not None else self._query_backend
        if backend not in {"auto", "numpy", "faiss"}:
            raise ValueError("query_backend must be one of: auto, numpy, faiss")

        faiss_covers_candidates = use_faiss and candidate_idx.size == active_idx_view.size
        faiss_ok = self._choose_query_backend(
            backend=backend,
            use_faiss=use_faiss,
            faiss_dirty=dirty_at_snapshot,
            faiss_covers_candidates=faiss_covers_candidates,
            candidate_count=int(candidate_idx.size),
            batch_size=num_q,
            top_k=top_k,
        ) == "faiss"

        if faiss_ok and dirty_at_snapshot:
            if self._faiss_rebuild_policy == "manual":
                raise RuntimeError(
                    "FAISS index is dirty; call rebuild_index() or query with "
                    "query_backend='numpy' or query_backend='auto'"
                )
            # Upgrade to write lock to rebuild FAISS lazily.
            with self._rwlock.write_lock():
                if self._faiss is not None and self._dirty:
                    self._rebuild_faiss()
                    self._dirty = False

        if not faiss_ok:
            self._last_query_backend = "numpy"
            # Heavy math outside locks (NumPy path)
            if candidate_idx.size == 0:
                return [[] for _ in range(num_q)]
            # Snapshot arrays and lists before releasing lock
            with self._rwlock.read_lock():
                vectors_ref = vectors_view
                candidate_ref = candidate_idx.copy()
                ids_ref = list(ids_view)
                docs_ref = list(docs_view)
            # Pre-slice candidate vectors to avoid full-matrix matmul
            # Fast path: when no filters and candidates cover all active rows,
            # avoid building a large copy and use the original full-matrix GEMM.
            if (ids is None and where is None) and (
                candidate_ref.size == vectors_ref.shape[0]
            ):
                scores_act = vecs @ vectors_ref.T  # (num_q, N)
            else:
                vectors_cand = vectors_ref[candidate_ref]
                scores_act = vecs @ vectors_cand.T  # (num_q, |candidates|)
            # Filters and ID restrictions are applied before scoring, so the
            # candidate set is already exact and does not need a fixed buffer.
            k_eff = min(top_k, scores_act.shape[1])
            self._last_k_eff = int(k_eff)
            self._last_expansion_rounds = 0
            # Heuristic: prefer full argsort when k_eff is a large fraction of candidates
            frac = k_eff / scores_act.shape[1] if scores_act.shape[1] > 0 else 0.0
            if frac > self._argsort_threshold:
                order_full = np.argsort(-scores_act, axis=1)[:, :k_eff]
                idxs_batch_local = order_full
                scores_batch = np.take_along_axis(scores_act, idxs_batch_local, axis=1)
                self._last_topk_strategy = "argsort"
            else:
                idxs_part_local = np.argpartition(scores_act, -k_eff, axis=1)[
                    :, -k_eff:
                ]
                scores_part = np.take_along_axis(scores_act, idxs_part_local, axis=1)
                order = np.argsort(-scores_part, axis=1)
                idxs_batch_local = np.take_along_axis(idxs_part_local, order, axis=1)
                scores_batch = np.take_along_axis(scores_part, order, axis=1)
                self._last_topk_strategy = "argpartition"
            idxs_batch = candidate_ref[idxs_batch_local]

        if faiss_ok:
            self._last_query_backend = "faiss"
            # Perform FAISS search and build results under read lock
            with self._rwlock.read_lock():
                try:
                    # prefer per-call hnsw_ef_search, fall back to legacy `ef_search`, then default
                    if hnsw_ef_search is not None:
                        ef = int(hnsw_ef_search)
                    elif ef_search is not None:
                        ef = int(ef_search)
                    else:
                        ef = self._faiss_ef_search
                    self._faiss.index.hnsw.efSearch = ef  # type: ignore[attr-defined]
                except Exception:
                    pass
                scores_batch, idxs_batch = self._faiss.search(vecs, top_k)
                ids_ref = ids_view
                docs_ref = docs_view
                results_batch: list[list[dict[str, Any]]] = []
                for qi in range(num_q):
                    idxs = idxs_batch[qi]
                    scores = scores_batch[qi]
                    results: list[dict[str, Any]] = []
                    for idx, score in zip(idxs, scores):
                        if idx < 0 or idx >= len(ids_ref):
                            continue
                        # Since faiss_ok implies no filter beyond actives, no need to test where/ids here
                        doc = docs_ref[idx]
                        if doc is None:
                            continue
                        if better_than is not None and score < better_than:
                            continue
                        results.append({**doc, K_METRICS: float(score)})
                        if len(results) == top_k:
                            break
                    results_batch.append(results)
                return results_batch[0] if is_single else results_batch
        else:
            # Build results without lock using snapshots (NumPy path)
            results_batch: list[list[dict[str, Any]]] = []
            where_callable = callable(where)
            for qi in range(num_q):
                idxs = idxs_batch[qi]
                scores = scores_batch[qi]
                results: list[dict[str, Any]] = []
                for idx, score in zip(idxs, scores):
                    if idx < 0 or idx >= len(ids_ref):
                        continue
                    doc = docs_ref[idx]
                    if doc is None:
                        continue
                    if better_than is not None and score < better_than:
                        continue
                    meta = doc
                    if where_callable and not where(meta):  # type: ignore[misc]
                        continue
                    results.append({**meta, K_METRICS: float(score)})
                    if len(results) == top_k:
                        break
                results_batch.append(results)
            return results_batch[0] if is_single else results_batch

    def query_one(
        self,
        query_vec: np.ndarray,
        top_k: int = 10,
        better_than: Optional[float] = None,
        where: Optional[Callable[[dict[str, Any]], bool]] = None,
        ids: Optional[list[str]] = None,
        ef_search: Optional[int] = None,
        hnsw_ef_search: Optional[int] = None,
        query_backend: Optional[Literal["auto", "numpy", "faiss"]] = None,
    ) -> list[dict[str, Any]]:
        """Convenience method for single-vector queries."""
        return self.query(  # type: ignore[return-value]
            query_vec,
            top_k=top_k,
            better_than=better_than,
            where=where,
            ids=ids,
            ef_search=ef_search,
            hnsw_ef_search=hnsw_ef_search,
            query_backend=query_backend,
        )

    def stats(self) -> dict[str, Any]:
        """Return a dictionary with database statistics."""
        with self._rwlock.read_lock():
            active = self.count()
            total = self.capacity()
            deleted = total - active
            file_sizes = {}
            for path_fn in [_ids_path, _meta_path, _vecs_path]:
                p = path_fn(self._path)
                try:
                    if os.path.exists(p):
                        file_sizes[os.path.basename(p)] = os.path.getsize(p)
                except OSError:
                    pass
            faiss_path = _vecs_path(self._path) + ".faiss"
            if os.path.exists(faiss_path):
                try:
                    file_sizes[os.path.basename(faiss_path)] = os.path.getsize(
                        faiss_path
                    )
                except OSError:
                    pass

            return {
                "active": active,
                "deleted": deleted,
                "total": total,
                "dim": self.dim,
                "faiss": self._faiss is not None,
                "faiss_dirty": self._dirty,
                "faiss_rebuild_policy": self._faiss_rebuild_policy,
                "query_backend": self._query_backend,
                "memmap": self._use_memmap,
                "file_sizes": file_sizes,
            }

    def vacuum(self) -> None:
        """
        Compacts the database by removing deleted entries and rebuilding indices.
        """
        with self._rwlock.write_lock():
            if not self._free:
                return  # No deleted items to vacuum

            # Filter out deleted entries
            active_indices = sorted(self._id2idx.values())
            self._vectors = self._vectors[active_indices]
            self._ids = [self._ids[i] for i in active_indices]
            self._docs = [self._docs[i] for i in active_indices]

            # Rebuild mappings
            self._id2idx = {id: i for i, id in enumerate(self._ids)}
            self._active_indices = np.arange(len(self._ids), dtype=np.int64)
            self._free = []
            self._rebuild_meta_indexes()

            # Rebuild FAISS index if it exists
            if self._faiss is not None:
                self._rebuild_faiss()
                self._dirty = False

    def rebuild_index(self) -> None:
        """Rebuild the FAISS index immediately if present."""
        with self._rwlock.write_lock():
            if self._faiss is not None:
                self._rebuild_faiss()
                self._dirty = False

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    @_timed("rebuild_faiss")
    def _rebuild_faiss(self) -> None:
        if self._faiss is None:
            return
        # If possible, apply incremental updates instead of full reset
        try:
            ntotal = getattr(self._faiss, "ntotal", 0)
        except Exception:
            ntotal = 0

        # Configure construction parameter when we will add vectors
        def _ensure_hnsw_build_params():
            try:
                if hasattr(self._faiss, "index") and hasattr(self._faiss.index, "hnsw"):
                    self._faiss.index.hnsw.efConstruction = self._hnsw_efc
            except Exception:
                pass

        if ntotal > 0 and (self._faiss_pending_add or self._faiss_pending_remove):
            # Apply removals
            # Decide incremental vs full by change ratio
            changed_ids = set(self._faiss_pending_add) | set(self._faiss_pending_remove)
            change_ratio = (len(changed_ids) / float(ntotal)) if ntotal > 0 else 1.0
            if change_ratio <= max(0.0, self._faiss_incr_threshold_ratio):
                # Incremental path
                if self._faiss_pending_remove:
                    try:
                        rem = np.asarray(sorted(self._faiss_pending_remove), dtype=np.int64)
                        self._faiss.remove_ids(rem)
                    except Exception:
                        # Fallback to full rebuild if removal not supported
                        self._faiss.reset()
                        ntotal = 0
                if ntotal > 0 and self._faiss_pending_add:
                    _ensure_hnsw_build_params()
                    add_ids = np.asarray(sorted(self._faiss_pending_add), dtype=np.int64)
                    self._faiss.add_with_ids(self._vectors[add_ids], add_ids)
                self._faiss_pending_add.clear()
                self._faiss_pending_remove.clear()
                self._last_faiss_rebuild_mode = "incremental"
                return
            # else fall through to full rebuild

        # Full rebuild path
        self._faiss.reset()
        if self._vectors.size:
            active_idx = self._active_indices
            if active_idx.size:
                vecs = self._vectors[active_idx]
                ids = active_idx.astype(np.int64)
                _ensure_hnsw_build_params()
                self._faiss.add_with_ids(vecs, ids)
        # Clear pending sets since we've rebuilt fully
        self._faiss_pending_add.clear()
        self._faiss_pending_remove.clear()
        self._last_faiss_rebuild_mode = "full"

    def _mark_faiss_dirty(self) -> None:
        self._dirty = True
        if self._faiss_rebuild_policy == "eager" and self._faiss is not None:
            self._rebuild_faiss()
            self._dirty = False

    def _add_doc_to_meta_indexes(
        self, idx: int, doc: Optional[dict[str, Any]]
    ) -> None:
        if not self._meta_indexes or doc is None:
            return
        for field in self._indexed_fields:
            if field not in doc:
                continue
            value = doc[field]
            if not _is_hashable(value):
                continue
            self._meta_indexes[field].setdefault(value, set()).add(idx)

    def _remove_doc_from_meta_indexes(
        self, idx: int, doc: Optional[dict[str, Any]]
    ) -> None:
        if not self._meta_indexes or doc is None:
            return
        for field in self._indexed_fields:
            if field not in doc:
                continue
            value = doc[field]
            if not _is_hashable(value):
                continue
            bucket = self._meta_indexes[field].get(value)
            if bucket is None:
                continue
            bucket.discard(idx)
            if not bucket:
                del self._meta_indexes[field][value]

    def _rebuild_meta_indexes(self) -> None:
        self._meta_indexes = {field: {} for field in self._indexed_fields}
        for idx in self._active_indices.tolist():
            if 0 <= idx < len(self._docs):
                self._add_doc_to_meta_indexes(idx, self._docs[idx])

    def _candidate_indices_from_meta_index(
        self, where: Any
    ) -> Optional[np.ndarray]:
        if not isinstance(where, dict) or len(where) != 1:
            return None
        (field, value), = where.items()
        if field not in self._meta_indexes:
            return None
        index = self._meta_indexes[field]
        matches: set[int] = set()
        if isinstance(value, dict):
            if set(value.keys()) != {"$in"}:
                return None
            for v in value["$in"]:
                if _is_hashable(v):
                    matches.update(index.get(v, ()))
        elif _is_hashable(value):
            matches.update(index.get(value, ()))
        else:
            return None
        if not matches:
            return np.empty(0, dtype=np.int64)
        return np.asarray(sorted(matches), dtype=np.int64)

    def _choose_query_backend(
        self,
        *,
        backend: Literal["auto", "numpy", "faiss"],
        use_faiss: bool,
        faiss_dirty: bool,
        faiss_covers_candidates: bool,
        candidate_count: int,
        batch_size: int,
        top_k: int,
    ) -> Literal["numpy", "faiss"]:
        if backend == "numpy" or not use_faiss:
            return "numpy"
        if backend == "faiss":
            return "faiss" if faiss_covers_candidates else "numpy"
        if faiss_dirty:
            return "numpy"
        if not faiss_covers_candidates:
            return "numpy"
        if candidate_count < AUTO_FAISS_MIN_CANDIDATES:
            return "numpy"
        if batch_size > 1 and candidate_count >= max(top_k, 1) * 64:
            return "faiss"
        return "faiss"

    def __len__(self) -> int:
        with self._rwlock.read_lock():
            return len(self._id2idx)

    def get(
        self, ids: Union[str, list[str]], include_vector: bool = False
    ) -> Union[Optional[dict[str, Any]], list[dict[str, Any]]]:
        """
        Get records by ID or IDs.

        - If `ids` is a `str`, returns a single record dict or `None`.
        - If `ids` is a list of strings, returns a list of found records (missing IDs are skipped).
        - Returns metadata by default; when `include_vector=True`, also include `_vector_`.
        """
        with self._rwlock.read_lock():
            if isinstance(ids, str):
                idx = self._id2idx.get(ids)
                if idx is None:
                    return None
                meta = self._docs[idx] or {K_ID: ids}
                rec = dict(meta)
                if include_vector:
                    rec[K_VECTOR] = self._vectors[idx].copy()
                return rec
            else:
                out: list[dict[str, Any]] = []
                for _id in ids:
                    idx = self._id2idx.get(_id)
                    if idx is not None:
                        meta = self._docs[idx] or {K_ID: _id}
                        rec = dict(meta)
                        if include_vector:
                            rec[K_VECTOR] = self._vectors[idx].copy()
                        out.append(rec)
                return out

    def get_by_id(
        self, sid: str, include_vector: bool = False
    ) -> Optional[dict[str, Any]]:
        """
        Deprecated: use `get(sid)` instead.

        Returns metadata by default; when `include_vector=True`, also include `_vector_`.
        """
        warnings.warn(
            "get_by_id() is deprecated: use get(id) or get([ids])",
            DeprecationWarning,
            stacklevel=2,
        )
        # Delegate to unified getter
        res = self.get(sid, include_vector=include_vector)
        return res  # type: ignore[return-value]

    def get_all(
        self, include_vector: bool = False, include_deleted: bool = False
    ) -> list[dict[str, Any]]:
        """
        Get all records.

        Returns metadata by default; when `include_vector=True`, also include `_vector_` for active records.
        By default returns only active (non-deleted) records; set `include_deleted=True` to include deleted placeholders.
        """
        with self._rwlock.read_lock():
            docs = []
            if include_deleted:
                # include all slots, with placeholders for deleted
                for _id, doc in zip(self._ids, self._docs):
                    if doc is not None:
                        rec = dict(doc)
                        rec[K_ID] = _id
                        if include_vector:
                            idx = self._id2idx[_id]
                            rec[K_VECTOR] = self._vectors[idx].copy()
                        docs.append(rec)
                    else:
                        docs.append({K_ID: _id})
            else:
                # only active rows, using active indices order
                for idx in self._active_indices.tolist():
                    _id = self._ids[idx]
                    doc = self._docs[idx]
                    if _id is None or doc is None:
                        continue
                    rec = dict(doc)
                    rec[K_ID] = _id
                    if include_vector:
                        rec[K_VECTOR] = self._vectors[idx].copy()
                    docs.append(rec)
            return docs


# -----------------------------------------------------------------------------
# Concurrency
# -----------------------------------------------------------------------------


class _RWLock:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._readers = 0
        self._writer = False

    @contextmanager
    def read_lock(self):
        self.acquire_read()
        try:
            yield
        finally:
            self.release_read()

    @contextmanager
    def write_lock(self):
        self.acquire_write()
        try:
            yield
        finally:
            self.release_write()

    def acquire_read(self) -> None:
        with self._cond:
            while self._writer:
                self._cond.wait()
            self._readers += 1

    def release_read(self) -> None:
        with self._cond:
            self._readers -= 1
            if self._readers == 0:
                self._cond.notify_all()

    def acquire_write(self) -> None:
        with self._cond:
            while self._writer or self._readers > 0:
                self._cond.wait()
            self._writer = True

    def release_write(self) -> None:
        with self._cond:
            self._writer = False
            self._cond.notify_all()
