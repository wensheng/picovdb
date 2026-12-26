//! `picovdb._native`: the engine behind the Python class in `picovdb.pico_vdb`.

mod filter;
mod key;

use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray2, PyUntypedArrayMethods};
use parking_lot::{RwLock, RwLockReadGuard, RwLockWriteGuard};
use picovdb_core::kernel::{normalize, scale_to_unit};
use picovdb_core::{AnnConfig, Error, Hit, Paths, RebuildMode, Store, StoreOptions};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList, PyString};

use filter::{FieldIndexes, Filter};
use key::PyKey;

fn to_py(e: Error) -> PyErr {
    match e {
        Error::Invalid(m) => PyValueError::new_err(m),
        // Keeps errno, so Python raises FileNotFoundError and friends.
        Error::Io(e) => PyErr::from(e),
        e @ Error::Faiss(_) => PyRuntimeError::new_err(e.to_string()),
    }
}

fn log(py: Python<'_>, level: &str, message: &str) -> PyResult<()> {
    py.import(intern!(py, "logging"))?
        .call_method1(intern!(py, "getLogger"), ("picovdb",))?
        .call_method1(level, ("%s", message))?;
    Ok(())
}

fn log_rebuild(py: Python<'_>, took: Option<Duration>) -> PyResult<()> {
    match took {
        Some(t) => log(
            py,
            "debug",
            &format!("rebuild_faiss took {:.4} ms", t.as_secs_f64() * 1e3),
        ),
        None => Ok(()),
    }
}

fn read_json<'py>(py: Python<'py>, path: &Path, what: &str) -> PyResult<Bound<'py, PyAny>> {
    let raw = fs::read(path)?;
    py.import(intern!(py, "json"))?
        .call_method1(intern!(py, "loads"), (PyBytes::new(py, &raw),))
        .map_err(|e| PyValueError::new_err(format!("invalid {what} file {}: {e}", path.display())))
}

fn to_json(value: &Bound<'_, PyAny>) -> PyResult<Vec<u8>> {
    let py = value.py();
    let options = PyDict::new(py);
    options.set_item(intern!(py, "ensure_ascii"), false)?;
    let text = py
        .import(intern!(py, "json"))?
        .call_method(intern!(py, "dumps"), (value,), Some(&options))?
        .cast_into::<PyString>()?;
    Ok(text.to_cow()?.into_owned().into_bytes())
}

type Docs = Vec<Option<Py<PyDict>>>;

struct Saved {
    ids: Vec<Option<PyKey>>,
    docs: Docs,
    additional: Py<PyDict>,
}

fn read_saved(py: Python<'_>, paths: &Paths, dim: usize) -> PyResult<Saved> {
    let bad = |path: &Path, why: &str| {
        PyValueError::new_err(format!("invalid store file {}: {why}", path.display()))
    };
    let ids = read_json(py, &paths.ids, "ids")?
        .cast_into::<PyList>()
        .map_err(|_| bad(&paths.ids, "expected a JSON list"))?
        .iter()
        .map(|id| match id.is_none() {
            true => Ok(None),
            false => PyKey::new(&id)
                .map(Some)
                .map_err(|_| bad(&paths.ids, "ids must be strings or numbers")),
        })
        .collect::<PyResult<Vec<_>>>()?;
    let empty = |ids: &Vec<Option<PyKey>>| ids.iter().map(|_| None).collect();

    if !paths.meta.exists() {
        if !ids.is_empty() {
            let why = format!(
                "{} is missing; its rows cannot be recovered and are treated as deleted",
                paths.meta.display()
            );
            log(py, "warning", &why)?;
        }
        let docs = empty(&ids);
        return Ok(Saved {
            ids,
            docs,
            additional: PyDict::new(py).unbind(),
        });
    }
    let meta = read_json(py, &paths.meta, "metadata")?
        .cast_into::<PyDict>()
        .map_err(|_| bad(&paths.meta, "expected a JSON object"))?;
    if let Some(stored) = meta.get_item("embedding_dim")? {
        if !stored.eq(dim)? {
            return Err(PyValueError::new_err(format!(
                "embedding dimension mismatch: store has {stored}, expected {dim}"
            )));
        }
    }
    let docs = match meta.get_item("data")? {
        None => empty(&ids),
        Some(data) => data
            .cast_into::<PyList>()
            .map_err(|_| bad(&paths.meta, "\"data\" must be a list"))?
            .iter()
            .map(|doc| match doc.is_none() {
                true => Ok(None),
                false => doc
                    .cast_into::<PyDict>()
                    .map(|d| Some(d.unbind()))
                    .map_err(|_| bad(&paths.meta, "\"data\" entries must be objects or null")),
            })
            .collect::<PyResult<_>>()?,
    };
    let additional = match meta.get_item("additional_data")? {
        None => PyDict::new(py),
        Some(d) => d
            .cast_into::<PyDict>()
            .map_err(|_| bad(&paths.meta, "\"additional_data\" must be an object"))?,
    };
    Ok(Saved {
        ids,
        docs,
        additional: additional.unbind(),
    })
}

/// An item's vector, checked for shape and dtype.
enum Source<'py> {
    /// Still to be normalized. Not borrowed yet: the borrow checker of the
    /// numpy crate compares each new borrow with all open ones on the same
    /// base array, which is quadratic for a batch of slices of one matrix.
    Array(Bound<'py, PyArray1<f32>>),
    /// Already unit length.
    Unit(Vec<f32>),
}

fn as_vector<'py>(value: &Bound<'py, PyAny>, dim: usize) -> PyResult<Bound<'py, PyArray1<f32>>> {
    let py = value.py();
    let array = match value.cast::<PyArray1<f32>>() {
        Ok(a) if a.is_c_contiguous() => a.clone(),
        _ => {
            let options = PyDict::new(py);
            options.set_item(intern!(py, "dtype"), intern!(py, "float32"))?;
            let converted = py.import(intern!(py, "numpy"))?.call_method(
                intern!(py, "ascontiguousarray"),
                (value,),
                Some(&options),
            )?;
            match converted.cast_into::<PyArray1<f32>>() {
                Ok(a) => a,
                Err(e) => {
                    let shape = e.into_inner().getattr(intern!(py, "shape"))?;
                    return Err(PyValueError::new_err(format!(
                        "upsert vector must be 1D with length {dim}; got shape {shape}"
                    )));
                }
            }
        }
    };
    if array.len() != dim {
        return Err(PyValueError::new_err(format!(
            "upsert vector dim mismatch: expected {dim}, got {}",
            array.len()
        )));
    }
    Ok(array)
}

/// Normalize a vector that has no ID and derive one from its bytes. The norm
/// comes from NumPy so that IDs match those written by picovdb 0.2, whose
/// rounding depended on it.
fn unit_and_hash<'py>(
    py: Python<'py>,
    array: &Bound<'py, PyArray1<f32>>,
) -> PyResult<(Vec<f32>, Bound<'py, PyAny>)> {
    let norm: f32 = py
        .import(intern!(py, "numpy"))?
        .getattr(intern!(py, "linalg"))?
        .call_method1(intern!(py, "norm"), (array,))?
        .extract()?;
    let mut unit = array.readonly().as_slice()?.to_vec();
    scale_to_unit(&mut unit, norm);
    let bytes: Vec<u8> = unit.iter().flat_map(|v| v.to_ne_bytes()).collect();
    let id = py
        .import(intern!(py, "hashlib"))?
        .call_method1(intern!(py, "md5"), (PyBytes::new(py, &bytes),))?
        .call_method0(intern!(py, "hexdigest"))?;
    Ok((unit, id))
}

#[derive(Clone, Copy, PartialEq)]
enum Policy {
    Lazy,
    Manual,
    Eager,
}

struct Inner {
    store: Store<PyKey, Py<PyDict>>,
    additional: Py<PyDict>,
    indexes: FieldIndexes,
}

impl Inner {
    fn reindex(&mut self, py: Python<'_>) -> PyResult<()> {
        self.indexes.clear();
        for &row in self.store.active() {
            if let Some(doc) = self.store.doc(row) {
                self.indexes.add(py, row, doc)?;
            }
        }
        Ok(())
    }

    /// Bring the HNSW index up to date with the GIL released.
    fn rebuild(&mut self, py: Python<'_>) -> PyResult<Option<Duration>> {
        let store = &mut self.store;
        py.detach(|| store.rebuild_ann()).map_err(to_py)
    }

    fn after_change(&mut self, py: Python<'_>, policy: Policy) -> PyResult<Option<Duration>> {
        if policy == Policy::Eager && self.store.ann_dirty() {
            self.rebuild(py)
        } else {
            Ok(None)
        }
    }

    fn record<'py>(
        &self,
        py: Python<'py>,
        row: usize,
        with_vector: bool,
    ) -> PyResult<Option<Bound<'py, PyDict>>> {
        let Some(doc) = self.store.doc(row) else {
            return Ok(None);
        };
        let rec = doc.bind(py).copy()?;
        if with_vector {
            let vector = PyArray1::from_slice(py, self.store.vector(row));
            rec.set_item(intern!(py, "_vector_"), vector)?;
        }
        Ok(Some(rec))
    }

    fn results<'py>(
        &self,
        py: Python<'py>,
        hits: Vec<Vec<Hit>>,
        better_than: Option<f32>,
    ) -> PyResult<Vec<Vec<Bound<'py, PyDict>>>> {
        let too_low = |h: &Hit| better_than.is_some_and(|min| h.score < min);
        hits.into_iter()
            .map(|line| {
                line.into_iter()
                    .filter(|h| !too_low(h))
                    .filter_map(|h| Some((h.score, self.store.doc(h.row)?)))
                    .map(|(score, doc)| {
                        let rec = doc.bind(py).copy()?;
                        rec.set_item(intern!(py, "_metrics_"), score as f64)?;
                        Ok(rec)
                    })
                    .collect()
            })
            .collect()
    }
}

/// Every wait for `inner` happens with the GIL released, and no user-supplied
/// filter runs while it is held, so the lock and the GIL cannot deadlock.
#[pyclass(frozen, module = "picovdb._native")]
struct Engine {
    inner: RwLock<Inner>,
    dim: usize,
    policy: Policy,
    last_used_faiss: AtomicBool,
}

impl Engine {
    fn read(&self, py: Python<'_>) -> RwLockReadGuard<'_, Inner> {
        match self.inner.try_read() {
            Some(guard) => guard,
            None => py.detach(|| self.inner.read()),
        }
    }

    fn write(&self, py: Python<'_>) -> RwLockWriteGuard<'_, Inner> {
        match self.inner.try_write() {
            Some(guard) => guard,
            None => py.detach(|| self.inner.write()),
        }
    }

    /// Lock for reading with the HNSW index up to date.
    fn read_indexed(&self, py: Python<'_>) -> PyResult<RwLockReadGuard<'_, Inner>> {
        let guard = self.read(py);
        if !guard.store.ann_dirty() {
            return Ok(guard);
        }
        drop(guard);
        if self.policy == Policy::Manual {
            return Err(PyRuntimeError::new_err(
                "FAISS index is dirty; call rebuild_index() or query with \
                 query_backend='numpy' or query_backend='auto'",
            ));
        }
        let mut guard = self.write(py);
        let took = match guard.store.ann_dirty() {
            true => guard.rebuild(py)?,
            false => None,
        };
        let guard = RwLockWriteGuard::downgrade(guard);
        log_rebuild(py, took)?;
        Ok(guard)
    }
}

#[pymethods]
impl Engine {
    #[new]
    #[pyo3(signature = (dim, path, *, memmap, capacity, indexed_fields, hnsw, policy, faiss_threads))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        dim: usize,
        path: &str,
        memmap: bool,
        capacity: Option<usize>,
        indexed_fields: Vec<Py<PyAny>>,
        hnsw: Option<(usize, usize, f64)>,
        policy: &str,
        faiss_threads: Option<i32>,
    ) -> PyResult<Self> {
        let policy = match policy {
            "lazy" => Policy::Lazy,
            "manual" => Policy::Manual,
            "eager" => Policy::Eager,
            other => return Err(PyValueError::new_err(format!("unknown policy {other}"))),
        };
        let options = StoreOptions {
            dim,
            memmap,
            capacity,
            ann: hnsw.filter(|_| picovdb_core::HAS_FAISS).map(
                |(m, ef_construction, incremental_ratio)| AnnConfig {
                    m,
                    ef_construction,
                    incremental_ratio,
                },
            ),
        };
        if let (Some(n), true) = (faiss_threads, options.ann.is_some()) {
            if !picovdb_core::set_faiss_threads(n) {
                log(py, "warning", "Could not set the FAISS thread count")?;
            }
        }
        let paths = Paths::new(path);
        let (store, additional) = if paths.exists() {
            log(py, "info", "Loading existing DB …")?;
            let saved = read_saved(py, &paths, dim)?;
            let (store, note) =
                Store::open(paths, options, saved.ids, saved.docs).map_err(to_py)?;
            if let Some(note) = note {
                log(py, "warning", note)?;
            }
            let summary = format!(
                "Loaded {} active / {} total vectors",
                store.len(),
                store.slots()
            );
            log(py, "info", &summary)?;
            (store, saved.additional)
        } else {
            let store = Store::create(paths, options).map_err(to_py)?;
            log(py, "info", "No persisted data – fresh DB")?;
            (store, PyDict::new(py).unbind())
        };
        let mut inner = Inner {
            store,
            additional,
            indexes: FieldIndexes::new(indexed_fields),
        };
        inner.reindex(py)?;
        Ok(Engine {
            inner: RwLock::new(inner),
            dim,
            policy,
            last_used_faiss: AtomicBool::new(false),
        })
    }

    fn __len__(&self, py: Python<'_>) -> usize {
        self.read(py).store.len()
    }

    fn slots(&self, py: Python<'_>) -> usize {
        self.read(py).store.slots()
    }

    fn upsert<'py>(
        &self,
        py: Python<'py>,
        items: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyDict>> {
        // Check the whole batch before touching the store.
        let mut entries = Vec::new();
        let mut sources = Vec::new();
        for item in items.try_iter()? {
            let item = item?;
            let vector = as_vector(&item.get_item(intern!(py, "_vector_"))?, self.dim)?;
            let doc = match item.cast::<PyDict>() {
                Ok(d) => d.copy()?,
                Err(_) => py.get_type::<PyDict>().call1((&item,))?.cast_into()?,
            };
            doc.del_item(intern!(py, "_vector_"))?;
            let id = doc
                .get_item(intern!(py, "_id_"))?
                .filter(|id| !id.is_none());
            let id = match id {
                Some(id) => {
                    sources.push(Source::Array(vector));
                    id
                }
                None => {
                    let (unit, id) = unit_and_hash(py, &vector)?;
                    sources.push(Source::Unit(unit));
                    doc.set_item(intern!(py, "_id_"), &id)?;
                    id
                }
            };
            entries.push((PyKey::new(&id)?, doc.unbind()));
        }

        let updated = PyList::empty(py);
        let inserted = PyList::empty(py);
        let mut guard = self.write(py);
        let inner = &mut *guard;
        let will_append = inner.store.is_mapped();
        let done = inner
            .store
            .upsert(entries, |i, row| match &sources[i] {
                Source::Array(a) => {
                    // `as_vector` only lets contiguous arrays through.
                    let a = a.readonly();
                    row.copy_from_slice(a.as_slice().expect("contiguous vector"));
                    normalize(row);
                }
                Source::Unit(v) => row.copy_from_slice(v),
            })
            .map_err(to_py)?;
        let unmapped = will_append && !inner.store.is_mapped();
        for change in &done {
            if let Some(id) = inner.store.id(change.row) {
                let list = match change.replaced {
                    Some(_) => &updated,
                    None => &inserted,
                };
                list.append(id.get(py))?;
            }
            if let Some(old) = &change.replaced {
                inner.indexes.remove(py, change.row, old)?;
            }
        }
        // Only now: a repeated ID replaces its own earlier entry above.
        for change in &done {
            if let Some(doc) = inner.store.doc(change.row) {
                inner.indexes.add(py, change.row, doc)?;
            }
        }
        let took = inner.after_change(py, self.policy)?;
        drop(guard);

        if unmapped {
            log(
                py,
                "warning",
                "Appending to a memmapped file converts it to an in-memory array, \
                 doubling memory usage. For large datasets, consider pre-allocating \
                 capacity or using a different growth strategy.",
            )?;
        }
        log_rebuild(py, took)?;
        let report = PyDict::new(py);
        report.set_item(intern!(py, "update"), updated)?;
        report.set_item(intern!(py, "insert"), inserted)?;
        Ok(report)
    }

    fn delete<'py>(
        &self,
        py: Python<'py>,
        ids: &Bound<'py, PyAny>,
    ) -> PyResult<Vec<Bound<'py, PyAny>>> {
        let keys = ids
            .try_iter()?
            .map(|id| PyKey::new(&id?))
            .collect::<PyResult<Vec<_>>>()?;
        let mut removed = Vec::new();
        let mut guard = self.write(py);
        let inner = &mut *guard;
        for key in &keys {
            if let Some((row, doc)) = inner.store.delete(key) {
                inner.indexes.remove(py, row, &doc)?;
                removed.push(key.get(py));
            }
        }
        inner.store.finish_deletes();
        let took = inner.after_change(py, self.policy)?;
        drop(guard);
        log_rebuild(py, took)?;
        Ok(removed)
    }

    /// Search with a batch of queries. Returns `None` when no stored item is
    /// eligible, which callers report differently from "nothing matched".
    #[pyo3(signature = (queries, top_k, *, better_than, filter, ids, ef_search, backend, auto_min))]
    #[allow(clippy::too_many_arguments)]
    fn query<'py>(
        &self,
        py: Python<'py>,
        queries: PyReadonlyArray2<'py, f32>,
        top_k: usize,
        better_than: Option<f64>,
        filter: Option<Bound<'py, PyAny>>,
        ids: Option<Bound<'py, PyAny>>,
        ef_search: usize,
        backend: &str,
        auto_min: usize,
    ) -> PyResult<Option<Vec<Vec<Bound<'py, PyDict>>>>> {
        let better_than = better_than.map(|v| v as f32);
        let mut queries = queries.as_slice()?.to_vec();
        if self.dim > 0 {
            queries.chunks_mut(self.dim).for_each(normalize);
        }
        let keys = match ids {
            Some(ids) => Some(
                ids.try_iter()?
                    .map(|id| PyKey::new(&id?))
                    .collect::<PyResult<Vec<_>>>()?,
            ),
            None => None,
        };
        let filter = filter.map(Filter::parse).transpose()?;

        let mut guard = self.read(py);
        if guard.store.is_empty() {
            return Ok(None);
        }

        let use_faiss = keys.is_none()
            && filter.is_none()
            && guard.store.has_ann()
            && match backend {
                "faiss" => true,
                "auto" => !guard.store.ann_dirty() && guard.store.len() >= auto_min,
                _ => false,
            };
        self.last_used_faiss.store(use_faiss, Ordering::Relaxed);
        if use_faiss {
            drop(guard);
            let guard = self.read_indexed(py)?;
            let store = &guard.store;
            let hits = py
                .detach(|| store.search_ann(&queries, top_k, ef_search))
                .map_err(to_py)?;
            return guard.results(py, hits, better_than).map(Some);
        }

        let mut rows: Option<Vec<usize>> = keys.map(|keys| {
            let mut rows: Vec<usize> = keys.iter().filter_map(|k| guard.store.row_of(k)).collect();
            rows.sort_unstable();
            rows.dedup();
            rows
        });
        if let Some(filter) = &filter {
            if let Some(found) = guard.indexes.lookup(py, filter)? {
                rows = Some(match rows {
                    Some(rows) => rows
                        .into_iter()
                        .filter(|r| found.binary_search(r).is_ok())
                        .collect(),
                    None => found,
                });
            } else {
                let docs = rows
                    .as_deref()
                    .unwrap_or(guard.store.active())
                    .iter()
                    .filter_map(|&r| Some((r, guard.store.doc(r)?.clone_ref(py))))
                    .collect();
                // The filter runs arbitrary Python code, which may call back
                // into this store, so let go of the lock meanwhile.
                drop(guard);
                let kept = filter.scan(py, docs)?;
                guard = self.read(py);
                // Skip rows that were replaced or deleted in the meantime.
                let same =
                    |r: usize, d: &Py<PyDict>| guard.store.doc(r).is_some_and(|now| now.is(d));
                rows = Some(
                    kept.iter()
                        .filter(|(r, d)| same(*r, d))
                        .map(|(r, _)| *r)
                        .collect(),
                );
            }
        }
        if rows.as_ref().is_some_and(Vec::is_empty) {
            return Ok(None);
        }
        let store = &guard.store;
        let hits = py.detach(|| store.search(&queries, top_k, rows.as_deref()));
        guard.results(py, hits, better_than).map(Some)
    }

    fn get_one<'py>(
        &self,
        py: Python<'py>,
        id: &Bound<'py, PyAny>,
        include_vector: bool,
    ) -> PyResult<Option<Bound<'py, PyDict>>> {
        let key = PyKey::new(id)?;
        let guard = self.read(py);
        match guard.store.row_of(&key) {
            Some(row) => guard.record(py, row, include_vector),
            None => Ok(None),
        }
    }

    fn get_many<'py>(
        &self,
        py: Python<'py>,
        ids: &Bound<'py, PyAny>,
        include_vector: bool,
    ) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let keys = ids
            .try_iter()?
            .map(|id| PyKey::new(&id?))
            .collect::<PyResult<Vec<_>>>()?;
        let guard = self.read(py);
        keys.iter()
            .filter_map(|k| guard.store.row_of(k))
            .filter_map(|row| guard.record(py, row, include_vector).transpose())
            .collect()
    }

    fn get_all<'py>(
        &self,
        py: Python<'py>,
        include_vector: bool,
        include_deleted: bool,
    ) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let guard = self.read(py);
        let store = &guard.store;
        let rows = match include_deleted {
            true => (0..store.slots()).collect(),
            false => store.active().to_vec(),
        };
        rows.into_iter()
            .map(|row| {
                let rec = guard
                    .record(py, row, include_vector)?
                    .unwrap_or_else(|| PyDict::new(py));
                rec.set_item(intern!(py, "_id_"), store.id(row).map(|id| id.get(py)))?;
                Ok(rec)
            })
            .collect()
    }

    fn update_additional(&self, py: Python<'_>, values: &Bound<'_, PyDict>) -> PyResult<()> {
        self.write(py)
            .additional
            .bind(py)
            .update(values.as_mapping())
    }

    fn additional(&self, py: Python<'_>) -> Py<PyDict> {
        self.read(py).additional.clone_ref(py)
    }

    fn save(&self, py: Python<'_>) -> PyResult<()> {
        let mut guard = self.write(py);
        let store = &guard.store;
        let ids = PyList::new(
            py,
            (0..store.slots()).map(|r| store.id(r).map(|id| id.get(py))),
        )?;
        let docs = PyList::new(py, (0..store.slots()).map(|r| store.doc(r)))?;
        let meta = PyDict::new(py);
        meta.set_item("embedding_dim", self.dim)?;
        meta.set_item("data", docs)?;
        meta.set_item("additional_data", &guard.additional)?;
        // Encoding fails before any file is touched if a value is not JSON.
        let (ids, meta) = (to_json(&ids)?, to_json(&meta)?);
        let took = match store.ann_dirty() {
            true => guard.rebuild(py)?,
            false => None,
        };
        let store = &mut guard.store;
        py.detach(|| store.save(&ids, &meta)).map_err(to_py)?;
        let total = store.slots();
        drop(guard);
        log_rebuild(py, took)?;
        log(py, "info", &format!("Saved {total} vectors"))
    }

    fn flush(&self, py: Python<'_>) -> PyResult<()> {
        let guard = self.read(py);
        let store = &guard.store;
        py.detach(|| store.flush()).map_err(to_py)
    }

    fn vacuum(&self, py: Python<'_>) -> PyResult<()> {
        let mut guard = self.write(py);
        if !guard.store.vacuum().map_err(to_py)? {
            return Ok(());
        }
        guard.reindex(py)?;
        let took = guard.rebuild(py)?;
        drop(guard);
        log_rebuild(py, took)
    }

    fn rebuild_index(&self, py: Python<'_>) -> PyResult<()> {
        let took = self.write(py).rebuild(py)?;
        log_rebuild(py, took)
    }

    /// Counters for `stats()`, tests and benchmarks.
    fn state<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let guard = self.read(py);
        let store = &guard.store;
        let d = PyDict::new(py);
        d.set_item("active", store.len())?;
        d.set_item("total", store.slots())?;
        d.set_item("mapped", store.is_mapped())?;
        d.set_item("faiss", store.has_ann())?;
        d.set_item("faiss_dirty", store.ann_dirty())?;
        d.set_item("faiss_ntotal", store.ann_len())?;
        d.set_item("faiss_rebuilds", store.ann_rebuilds())?;
        let mode = store.ann_last_mode().map(|m| match m {
            RebuildMode::Incremental => "incremental",
            RebuildMode::Full => "full",
        });
        d.set_item("faiss_rebuild_mode", mode)?;
        let backend = match self.last_used_faiss.load(Ordering::Relaxed) {
            true => "faiss",
            false => "numpy",
        };
        d.set_item("last_query_backend", backend)?;
        Ok(d)
    }
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("HAS_FAISS", picovdb_core::HAS_FAISS)?;
    m.add_class::<Engine>()
}
