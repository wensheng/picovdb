//! `where` filters and the optional per-field indexes that speed them up.

use std::collections::{BTreeSet, HashMap};

use pyo3::prelude::*;
use pyo3::types::{PyDict, PySet};

use crate::key::PyKey;

pub enum Filter<'py> {
    /// `{field: value}`
    Equals(Bound<'py, PyAny>, Bound<'py, PyAny>),
    /// `{field: {"$in": values}}`
    In(Bound<'py, PyAny>, Bound<'py, PyAny>),
    Callable(Bound<'py, PyAny>),
}

impl<'py> Filter<'py> {
    pub fn parse(spec: Bound<'py, PyAny>) -> PyResult<Self> {
        if let Ok(dict) = spec.cast::<PyDict>() {
            if dict.len() == 1 {
                if let Some((field, value)) = dict.iter().next() {
                    if let Ok(op) = value.cast::<PyDict>() {
                        if op.len() == 1 {
                            if let Some(values) = op.get_item("$in")? {
                                return Ok(Filter::In(field, values));
                            }
                        }
                    }
                    return Ok(Filter::Equals(field, value));
                }
            }
        }
        // Anything else has to be callable; calling it reports if it is not.
        Ok(Filter::Callable(spec))
    }

    /// Keep the documents that match, evaluating Python code for each one.
    pub fn scan(
        &self,
        py: Python<'py>,
        docs: Vec<(usize, Py<PyDict>)>,
    ) -> PyResult<Vec<(usize, Py<PyDict>)>> {
        let none = py.None().into_bound(py);
        let field = |doc: &Py<PyDict>, key: &Bound<'py, PyAny>| -> PyResult<Bound<'py, PyAny>> {
            Ok(doc.bind(py).get_item(key)?.unwrap_or_else(|| none.clone()))
        };
        let accepted: Option<Bound<'py, PySet>> = match self {
            Filter::In(_, values) => {
                let set = PySet::empty(py)?;
                for v in values.try_iter()? {
                    set.add(v?)?;
                }
                Some(set)
            }
            _ => None,
        };
        let mut kept = Vec::new();
        for (row, doc) in docs {
            let keep = match self {
                Filter::Equals(key, want) => field(&doc, key)?
                    .rich_compare(want, pyo3::basic::CompareOp::Eq)?
                    .is_truthy()?,
                Filter::In(key, _) => match &accepted {
                    Some(set) => set.contains(field(&doc, key)?)?,
                    None => false,
                },
                Filter::Callable(f) => f.call1((doc.bind(py),))?.is_truthy()?,
            };
            if keep {
                kept.push((row, doc));
            }
        }
        Ok(kept)
    }
}

type RowsByValue = HashMap<PyKey, BTreeSet<usize>>;

/// Rows by field value, for the fields named in `indexed_fields`.
pub struct FieldIndexes {
    fields: Vec<(Py<PyAny>, RowsByValue)>,
}

impl FieldIndexes {
    pub fn new(fields: Vec<Py<PyAny>>) -> Self {
        FieldIndexes {
            fields: fields.into_iter().map(|f| (f, HashMap::new())).collect(),
        }
    }

    /// The value to index a document under. A missing field counts as `None`,
    /// as it does when scanning; unhashable values are not indexed.
    fn key(py: Python<'_>, field: &Py<PyAny>, doc: &Py<PyDict>) -> PyResult<Option<PyKey>> {
        let value = doc
            .bind(py)
            .get_item(field)?
            .unwrap_or_else(|| py.None().into_bound(py));
        Ok(PyKey::new(&value).ok())
    }

    pub fn add(&mut self, py: Python<'_>, row: usize, doc: &Py<PyDict>) -> PyResult<()> {
        for (field, rows) in &mut self.fields {
            if let Some(key) = Self::key(py, field, doc)? {
                rows.entry(key).or_default().insert(row);
            }
        }
        Ok(())
    }

    pub fn remove(&mut self, py: Python<'_>, row: usize, doc: &Py<PyDict>) -> PyResult<()> {
        for (field, rows) in &mut self.fields {
            let Some(key) = Self::key(py, field, doc)? else {
                continue;
            };
            if let Some(bucket) = rows.get_mut(&key) {
                bucket.remove(&row);
                if bucket.is_empty() {
                    rows.remove(&key);
                }
            }
        }
        Ok(())
    }

    pub fn clear(&mut self) {
        self.fields.iter_mut().for_each(|(_, rows)| rows.clear());
    }

    /// Matching rows in ascending order, or `None` if no index can answer.
    pub fn lookup(&self, py: Python<'_>, filter: &Filter<'_>) -> PyResult<Option<Vec<usize>>> {
        let (field, values) = match filter {
            Filter::Equals(field, value) => match PyKey::new(value) {
                Ok(key) => (field, vec![key]),
                Err(_) => return Ok(None),
            },
            Filter::In(field, values) => {
                if self.index_of(py, field)?.is_none() {
                    // Leave a one-shot iterator untouched for the scan.
                    return Ok(None);
                }
                let mut keys = Vec::new();
                for v in values.try_iter()? {
                    keys.extend(PyKey::new(&v?).ok());
                }
                (field, keys)
            }
            Filter::Callable(_) => return Ok(None),
        };
        let Some(rows) = self.index_of(py, field)? else {
            return Ok(None);
        };
        let found: BTreeSet<usize> = values
            .iter()
            .filter_map(|v| rows.get(v))
            .flatten()
            .copied()
            .collect();
        Ok(Some(found.into_iter().collect()))
    }

    fn index_of(&self, py: Python<'_>, field: &Bound<'_, PyAny>) -> PyResult<Option<&RowsByValue>> {
        for (name, rows) in &self.fields {
            if name.bind(py).eq(field)? {
                return Ok(Some(rows));
            }
        }
        Ok(None)
    }
}
