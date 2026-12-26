use std::fs::OpenOptions;
use std::path::Path;

use memmap2::{MmapMut, MmapOptions};

use crate::error::Result;
use crate::npy;

/// Row-major `f32` matrix, either on the heap or mapped from a `.npy` file.
#[derive(Debug)]
pub enum Matrix {
    Owned(Vec<f32>),
    Mapped {
        map: MmapMut,
        offset: usize,
        len: usize,
    },
}

impl Matrix {
    pub fn empty() -> Self {
        Matrix::Owned(Vec::new())
    }

    pub fn load(path: &Path, rows: usize, dim: usize, mapped: bool) -> Result<Self> {
        if mapped {
            Self::map(path, rows, dim)
        } else {
            Ok(Matrix::Owned(npy::read_matrix(path, rows, dim)?))
        }
    }

    pub fn create_mapped(path: &Path, rows: usize, dim: usize) -> Result<Self> {
        npy::create_zeroed(path, rows, dim)?;
        Self::map(path, rows, dim)
    }

    fn map(path: &Path, rows: usize, dim: usize) -> Result<Self> {
        let offset = npy::check_mappable(path, rows, dim)?;
        let file = OpenOptions::new().read(true).write(true).open(path)?;
        // SAFETY: the usual mmap caveat applies: another process truncating
        // the file would fault. NumPy's memmap mode has the same contract.
        let map = unsafe { MmapOptions::new().map_mut(&file)? };
        Ok(Matrix::Mapped {
            map,
            offset,
            len: rows * dim,
        })
    }

    pub fn as_slice(&self) -> &[f32] {
        match self {
            Matrix::Owned(v) => v,
            // `check_mappable` verified the offset, so the cast is aligned.
            Matrix::Mapped {
                map, offset, len, ..
            } => bytemuck::cast_slice(&map[*offset..*offset + *len * 4]),
        }
    }

    pub fn row_mut(&mut self, row: usize, dim: usize) -> &mut [f32] {
        let range = row * dim..(row + 1) * dim;
        match self {
            Matrix::Owned(v) => &mut v[range],
            Matrix::Mapped {
                map, offset, len, ..
            } => {
                let all: &mut [f32] =
                    bytemuck::cast_slice_mut(&mut map[*offset..*offset + *len * 4]);
                &mut all[range]
            }
        }
    }

    pub fn is_mapped(&self) -> bool {
        matches!(self, Matrix::Mapped { .. })
    }

    /// Append zeroed values, moving a mapped matrix onto the heap first.
    pub fn grow(&mut self, extra: usize) {
        if self.is_mapped() {
            *self = Matrix::Owned(self.as_slice().to_vec());
        }
        if let Matrix::Owned(v) = self {
            v.resize(v.len() + extra, 0.0);
        }
    }

    pub fn flush(&self) -> Result<()> {
        if let Matrix::Mapped { map, .. } = self {
            map.flush()?;
        }
        Ok(())
    }
}
