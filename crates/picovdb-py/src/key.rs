use std::hash::{Hash, Hasher};

use pyo3::prelude::*;

/// A hashable Python object usable as a map key, with Python's own equality.
/// IDs are normally strings or integers, but any hashable value works.
pub struct PyKey {
    hash: isize,
    obj: Py<PyAny>,
}

impl PyKey {
    /// Fails with `TypeError` if the object is not hashable.
    pub fn new(obj: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(PyKey {
            hash: obj.hash()?,
            obj: obj.clone().unbind(),
        })
    }

    pub fn get<'py>(&self, py: Python<'py>) -> Bound<'py, PyAny> {
        self.obj.bind(py).clone()
    }
}

impl Clone for PyKey {
    fn clone(&self) -> Self {
        Python::attach(|py| PyKey {
            hash: self.hash,
            obj: self.obj.clone_ref(py),
        })
    }
}

impl PartialEq for PyKey {
    fn eq(&self, other: &Self) -> bool {
        self.hash == other.hash
            && (self.obj.as_ptr() == other.obj.as_ptr()
                || Python::attach(|py| self.obj.bind(py).eq(other.obj.bind(py)).unwrap_or(false)))
    }
}

impl Eq for PyKey {}

impl Hash for PyKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        state.write_isize(self.hash);
    }
}
