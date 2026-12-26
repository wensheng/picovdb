//! HNSW index over row numbers. Backed by FAISS with the `faiss` feature;
//! otherwise an uninhabited stand-in, so callers need no conditional code.

#[cfg(feature = "faiss")]
pub use with_faiss::{set_threads, HnswIndex, AVAILABLE};
#[cfg(not(feature = "faiss"))]
pub use without_faiss::{set_threads, HnswIndex, AVAILABLE};

#[cfg(feature = "faiss")]
mod with_faiss {
    use std::path::Path;

    use faiss_next::{index_factory, read_index, write_index};
    use faiss_next::{Idx, Index, IndexIDMap2, MetricType, ParameterSpace};
    use faiss_next_sys::FaissIndex;

    use crate::error::{Error, Result};
    use crate::kernel::Hit;

    pub const AVAILABLE: bool = true;

    fn err(e: impl std::fmt::Display) -> Error {
        Error::Faiss(e.to_string())
    }

    fn utf8(path: &Path) -> Result<&str> {
        path.to_str()
            .ok_or_else(|| Error::invalid("FAISS needs a UTF-8 storage path"))
    }

    /// The HNSW index inside the ID map, borrowed to set its parameters.
    struct Inner(*mut FaissIndex);

    impl Index for Inner {
        fn inner_ptr(&self) -> *mut FaissIndex {
            self.0
        }
    }

    pub struct HnswIndex(IndexIDMap2);

    impl HnswIndex {
        pub fn new(dim: usize, m: usize, ef_construction: usize) -> Result<Self> {
            let spec = format!("IDMap2,HNSW{m}");
            let base = index_factory(dim as u32, &spec, MetricType::InnerProduct).map_err(err)?;
            let index = HnswIndex(IndexIDMap2::from_index(base).map_err(err)?);
            index.set("efConstruction", ef_construction)?;
            Ok(index)
        }

        fn set(&self, name: &str, value: usize) -> Result<()> {
            let mut inner = Inner(self.0.sub_index());
            ParameterSpace::new()
                .and_then(|p| p.set_index_parameter(&mut inner, name, value as f64))
                .map_err(err)
        }

        pub fn len(&self) -> usize {
            self.0.ntotal() as usize
        }

        pub fn dim(&self) -> usize {
            self.0.d() as usize
        }

        pub fn add(&mut self, vectors: &[f32], rows: &[usize]) -> Result<()> {
            let ids: Vec<Idx> = rows.iter().map(|&r| Idx::new(r as u64)).collect();
            self.0.add_with_ids(vectors, &ids).map_err(err)
        }

        pub fn search(&mut self, queries: &[f32], k: usize, ef: usize) -> Result<Vec<Vec<Hit>>> {
            self.set("efSearch", ef)?;
            let found = self.0.search(queries, k).map_err(err)?;
            Ok(found
                .labels
                .chunks(k)
                .zip(found.distances.chunks(k))
                .map(|(rows, scores)| {
                    rows.iter()
                        .zip(scores)
                        .filter_map(|(r, &score)| {
                            r.get().map(|r| Hit {
                                row: r as usize,
                                score,
                            })
                        })
                        .collect()
                })
                .collect())
        }

        /// The stored vector for a row, or `None` if the row is not indexed.
        pub fn vector(&self, row: usize) -> Option<Vec<f32>> {
            self.0.reconstruct(Idx::new(row as u64)).ok()
        }

        pub fn write(&self, path: &Path) -> Result<()> {
            write_index(&self.0, utf8(path)?).map_err(err)
        }

        pub fn read(path: &Path) -> Result<Self> {
            let index = read_index(utf8(path)?).map_err(err)?;
            Ok(HnswIndex(IndexIDMap2::from_index(index).map_err(err)?))
        }
    }

    /// Set the OpenMP thread count FAISS uses. The C API has no call for this,
    /// so look the runtime's own function up among the loaded libraries.
    pub fn set_threads(n: i32) -> bool {
        #[cfg(unix)]
        {
            let name = c"omp_set_num_threads";
            #[cfg(target_vendor = "apple")]
            let scope = libc::RTLD_SELF;
            #[cfg(not(target_vendor = "apple"))]
            let scope = libc::RTLD_DEFAULT;
            // SAFETY: the symbol, when present, has this signature by the
            // OpenMP specification.
            unsafe {
                let f = libc::dlsym(scope, name.as_ptr());
                if f.is_null() {
                    return false;
                }
                let f: extern "C" fn(i32) = std::mem::transmute(f);
                f(n);
            }
            true
        }
        #[cfg(not(unix))]
        {
            let _ = n;
            false
        }
    }
}

#[cfg(not(feature = "faiss"))]
mod without_faiss {
    use std::path::Path;

    use crate::error::{Error, Result};
    use crate::kernel::Hit;

    pub const AVAILABLE: bool = false;

    pub enum HnswIndex {}

    impl HnswIndex {
        pub fn new(_dim: usize, _m: usize, _ef_construction: usize) -> Result<Self> {
            Err(Error::Faiss("built without FAISS support".into()))
        }

        pub fn read(_path: &Path) -> Result<Self> {
            Err(Error::Faiss("built without FAISS support".into()))
        }

        pub fn len(&self) -> usize {
            match *self {}
        }

        pub fn dim(&self) -> usize {
            match *self {}
        }

        pub fn add(&mut self, _vectors: &[f32], _rows: &[usize]) -> Result<()> {
            match *self {}
        }

        pub fn search(&mut self, _q: &[f32], _k: usize, _ef: usize) -> Result<Vec<Vec<Hit>>> {
            match *self {}
        }

        pub fn vector(&self, _row: usize) -> Option<Vec<f32>> {
            match *self {}
        }

        pub fn write(&self, _path: &Path) -> Result<()> {
            match *self {}
        }
    }

    pub fn set_threads(_n: i32) -> bool {
        false
    }
}
