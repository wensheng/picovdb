"""
PicoVectorDB: a small, fast, local vector database.

Storage and search live in the Rust extension `picovdb._native`; this module
is the public Python interface to it.
"""

import functools
import logging
import os
import time
import warnings
from typing import Any, Callable, Literal, Optional, Union

import numpy as np

from . import _native
from ._native import Engine as _Engine

Float = np.float32
HNSW_M = 32  # number of connections each vertex will have
HNSW_EFC = 40  # depth of layers explored during index construction
HNSW_EFS = 32  # depth of layers explored during search
AUTO_FAISS_MIN_CANDIDATES = 4096
K_ID = "_id_"
K_VECTOR = "_vector_"
K_METRICS = "_metrics_"

ItemId = Union[str, int]
Where = Union[dict[str, Any], Callable[[dict[str, Any]], bool]]
Backend = Literal["auto", "numpy", "faiss"]

_BACKENDS = ("auto", "numpy", "faiss")
_POLICIES = ("lazy", "manual", "eager")

_HAS_FAISS: bool = _native.HAS_FAISS

logger = logging.getLogger("picovdb")


def _timed(name: str):
    """Decorator for DEBUG-level timing."""

    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            start = time.perf_counter()
            result = func(*args, **kwargs)
            logger.debug("%s took %.4f ms", name, (time.perf_counter() - start) * 1000)
            return result

        return wrapper

    return decorator


def _check_backend(backend: str) -> None:
    if backend not in _BACKENDS:
        raise ValueError(f"query_backend must be one of: {', '.join(_BACKENDS)}")


class PicoVectorDB:
    """Cosine-only vector DB with metadata persistence.

    * Saves IDs, metadata and vectors as `<storage_file>.ids.json`,
      `<storage_file>.meta.json` and `<storage_file>.vecs.npy`.
    * Searches exactly by default, using SIMD and all CPU cores.
    * Uses a FAISS HNSW index when the extension was built with FAISS.

    Instances may be shared between threads.
    """

    def __init__(
        self,
        embedding_dim: int = 1024,
        metric: Literal["cosine"] = "cosine",
        storage_file: str = "picovdb",
        use_memmap: bool = False,
        capacity: Optional[int] = None,
        no_faiss: bool = False,
        query_backend: Backend = "faiss",
        faiss_rebuild_policy: Literal["lazy", "manual", "eager"] = "lazy",
        indexed_fields: Optional[list[str]] = None,
        faiss_threads: Optional[int] = None,
        # FAISS HNSW tunables
        hnsw_m: Optional[int] = None,
        hnsw_ef_construction: Optional[int] = None,
        # Back-compat name kept; prefer `hnsw_ef_search_default` if both provided
        ef_search_default: Optional[int] = None,
        hnsw_ef_search_default: Optional[int] = None,
        # Largest share of new rows added to the index without a full rebuild
        faiss_incremental_threshold_ratio: float = 0.2,
        # Accepted for compatibility; they tuned the NumPy search and have no effect
        adaptive_buffer: Optional[int] = None,
        argsort_threshold: Optional[float] = None,
    ) -> None:
        _check_backend(query_backend)
        if faiss_rebuild_policy not in _POLICIES:
            raise ValueError(
                f"faiss_rebuild_policy must be one of: {', '.join(_POLICIES)}"
            )
        self.dim = embedding_dim
        self.metric = metric
        self._path = os.fspath(storage_file)
        self._use_memmap = use_memmap
        self._query_backend = query_backend
        self._faiss_rebuild_policy = faiss_rebuild_policy

        if hnsw_ef_search_default is None:
            hnsw_ef_search_default = ef_search_default
        self._ef_search = (
            HNSW_EFS if hnsw_ef_search_default is None else int(hnsw_ef_search_default)
        )
        if faiss_threads is None and "PICOVDB_FAISS_THREADS" in os.environ:
            try:
                faiss_threads = int(os.environ["PICOVDB_FAISS_THREADS"])
            except ValueError:
                logger.warning("Ignoring PICOVDB_FAISS_THREADS: not a number")
        hnsw = None
        if not no_faiss:
            hnsw = (
                HNSW_M if hnsw_m is None else int(hnsw_m),
                HNSW_EFC if hnsw_ef_construction is None else int(hnsw_ef_construction),
                float(faiss_incremental_threshold_ratio),
            )
        self._engine = self._open(capacity, indexed_fields, hnsw, faiss_threads)

    @_timed("load")
    def _open(self, capacity, indexed_fields, hnsw, faiss_threads) -> _Engine:
        return _Engine(
            self.dim,
            self._path,
            memmap=self._use_memmap,
            capacity=capacity,
            indexed_fields=list(indexed_fields or []),
            hnsw=hnsw,
            policy=self._faiss_rebuild_policy,
            faiss_threads=faiss_threads,
        )

    # ------------------------------------------------------------------
    # Size
    # ------------------------------------------------------------------

    def size(self) -> int:
        """
        Deprecated: returns total slots (including deleted placeholders).
        Use `count()` for active items or `capacity()` for total slots.
        """
        warnings.warn(
            "size() is deprecated: use count() for active items or capacity() for total slots.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self._engine.slots()

    def capacity(self) -> int:
        """
        Return total slots (including deleted placeholders).
        Use `count()` for active item count.
        """
        return self._engine.slots()

    def count(self) -> int:
        """Return the number of active (non-deleted) items."""
        return len(self._engine)

    def __len__(self) -> int:
        return len(self._engine)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    @_timed("save")
    def save(self) -> None:
        """
        Persist the current state of the database, overwriting existing files.
        Everything is written to temporary files first, then moved into place.
        """
        self._engine.save()

    def flush(self) -> None:
        """If using memmap, flush vector changes to disk. No-op otherwise."""
        self._engine.flush()

    # ------------------------------------------------------------------
    # Mutators
    # ------------------------------------------------------------------

    def upsert(self, items: list[dict[str, Any]]) -> dict[str, list[ItemId]]:
        """Insert items, or replace those whose `_id_` is already stored.

        Each item needs a `_vector_`; every other key is kept as metadata.
        Items without an `_id_` get one derived from their vector. If any item
        is invalid or the batch exceeds the capacity, nothing is stored.

        Returns the affected IDs as `{"update": [...], "insert": [...]}`.
        """
        return self._engine.upsert(items)

    def delete(self, ids: list[ItemId]) -> list[ItemId]:
        """Delete vectors by IDs, return deleted IDs."""
        return self._engine.delete(ids)

    def store_additional_data(self, **kwargs: Any) -> None:
        """Store additional data in the metadata file.

        This data is not used for vector search, but can be useful for storing
        other information related to the vectors.
        """
        self._engine.update_additional(kwargs)

    def get_additional_data(self) -> dict[str, Any]:
        """Get additional data stored in the metadata file."""
        return self._engine.additional()

    def vacuum(self) -> None:
        """Compact the database by removing deleted entries and rebuilding indices."""
        self._engine.vacuum()

    def rebuild_index(self) -> None:
        """Rebuild the FAISS index immediately if present."""
        self._engine.rebuild_index()

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    @_timed("query")
    def query(
        self,
        query_vecs: np.ndarray,
        top_k: int = 10,
        better_than: Optional[float] = None,
        where: Optional[Where] = None,
        ids: Optional[list[ItemId]] = None,
        # Back-compat: `ef_search`; new alias `hnsw_ef_search`
        ef_search: Optional[int] = None,
        hnsw_ef_search: Optional[int] = None,
        query_backend: Optional[Backend] = None,
    ) -> Union[list[list[dict[str, Any]]], list[dict[str, Any]]]:
        """Find the `top_k` items most similar to one vector or a batch of them.

        - `better_than` drops results scoring below it.
        - `where` keeps matching items only: `{field: value}`,
          `{field: {"$in": [...]}}`, or a callable taking the metadata dict.
          The dict forms are fast for fields listed in `indexed_fields`;
          otherwise the filter is evaluated in Python for each candidate.
        - `ids` restricts the search to those IDs.
        - `query_backend` overrides the instance setting. `"numpy"` is the
          exact search, a name kept from when NumPy performed it.

        A 1D input returns one list of results and a 2D input a list of lists.
        If no stored item is eligible at all, the result is one empty list per
        query, wrapped in a list even for a 1D input.
        """
        vecs = np.ascontiguousarray(query_vecs, dtype=Float)
        if vecs.ndim not in (1, 2):
            raise ValueError(
                f"query expects 1D or 2D array with last dim {self.dim}; got shape {vecs.shape}"
            )
        single = vecs.ndim == 1
        if vecs.shape[-1] != self.dim:
            what = (
                "query vector dim mismatch: expected"
                if single
                else "query vectors dim mismatch: expected last dim"
            )
            raise ValueError(f"{what} {self.dim}, got {vecs.shape[-1]}")
        if top_k < 0:
            raise ValueError(f"top_k must not be negative, got {top_k}")
        backend = self._query_backend if query_backend is None else query_backend
        _check_backend(backend)
        if hnsw_ef_search is None:
            hnsw_ef_search = self._ef_search if ef_search is None else ef_search

        batch = vecs[None, :] if single else vecs
        results = self._engine.query(
            batch,
            top_k,
            better_than=better_than,
            filter=where,
            ids=ids,
            ef_search=int(hnsw_ef_search),
            backend=backend,
            auto_min=AUTO_FAISS_MIN_CANDIDATES,
        )
        if results is None:
            nothing: list[list[dict[str, Any]]] = [[] for _ in range(len(batch))]
            return nothing
        return results[0] if single else results

    def query_one(
        self,
        query_vec: np.ndarray,
        top_k: int = 10,
        better_than: Optional[float] = None,
        where: Optional[Where] = None,
        ids: Optional[list[ItemId]] = None,
        ef_search: Optional[int] = None,
        hnsw_ef_search: Optional[int] = None,
        query_backend: Optional[Backend] = None,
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

    # ------------------------------------------------------------------
    # Lookups
    # ------------------------------------------------------------------

    def get(
        self, ids: Union[ItemId, list[ItemId]], include_vector: bool = False
    ) -> Union[Optional[dict[str, Any]], list[dict[str, Any]]]:
        """
        Get records by ID or IDs.

        - If `ids` is a single string or integer, returns a record dict or `None`.
        - If `ids` is a list, returns a list of found records (missing IDs are skipped).
        - Returns metadata by default; when `include_vector=True`, also include `_vector_`.
        """
        if isinstance(ids, (str, int)):
            return self._engine.get_one(ids, include_vector)
        return self._engine.get_many(ids, include_vector)

    def get_by_id(
        self, sid: ItemId, include_vector: bool = False
    ) -> Optional[dict[str, Any]]:
        """Deprecated: use `get(sid)` instead."""
        warnings.warn(
            "get_by_id() is deprecated: use get(id) or get([ids])",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.get(sid, include_vector=include_vector)  # type: ignore[return-value]

    def get_all(
        self, include_vector: bool = False, include_deleted: bool = False
    ) -> list[dict[str, Any]]:
        """
        Get all records.

        Returns metadata by default; when `include_vector=True`, also include `_vector_` for active records.
        By default returns only active (non-deleted) records; set `include_deleted=True` to include deleted placeholders.
        """
        return self._engine.get_all(include_vector, include_deleted)

    def stats(self) -> dict[str, Any]:
        """Return a dictionary with database statistics."""
        state = self._engine.state()
        file_sizes = {}
        for suffix in (".ids.json", ".meta.json", ".vecs.npy", ".vecs.npy.faiss"):
            path = self._path + suffix
            try:
                file_sizes[os.path.basename(path)] = os.path.getsize(path)
            except OSError:
                pass
        return {
            "active": state["active"],
            "deleted": state["total"] - state["active"],
            "total": state["total"],
            "dim": self.dim,
            "faiss": state["faiss"],
            "faiss_dirty": state["faiss_dirty"],
            "faiss_rebuild_policy": self._faiss_rebuild_policy,
            "query_backend": self._query_backend,
            "memmap": self._use_memmap,
            "file_sizes": file_sizes,
        }
