//! Minimal reader/writer for the `.npy` files picovdb stores vectors in:
//! two-dimensional, C-ordered, little-endian float matrices.

use std::fs::File;
use std::io::{BufReader, Read, Write};
use std::path::Path;

use crate::error::{Error, Result};

const MAGIC: &[u8; 6] = b"\x93NUMPY";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Header {
    pub descr: String,
    pub fortran: bool,
    pub shape: Vec<usize>,
    /// Byte offset of the first element.
    pub offset: usize,
}

fn bad(path: &Path, why: impl std::fmt::Display) -> Error {
    Error::invalid(format!("invalid vector file {}: {why}", path.display()))
}

/// Return the text following `'key':` in a header dict.
fn field<'a>(dict: &'a str, key: &str) -> Option<&'a str> {
    let at = dict.find(&format!("'{key}'"))? + key.len() + 2;
    dict[at..]
        .trim_start()
        .strip_prefix(':')
        .map(str::trim_start)
}

pub fn read_header(r: &mut impl Read, path: &Path) -> Result<Header> {
    let mut pre = [0u8; 8];
    r.read_exact(&mut pre)
        .map_err(|_| bad(path, "file is too short"))?;
    if &pre[..6] != MAGIC {
        return Err(bad(path, "not a .npy file"));
    }
    let (len, prefix) = if pre[6] == 1 {
        let mut b = [0u8; 2];
        r.read_exact(&mut b)
            .map_err(|_| bad(path, "truncated header"))?;
        (u16::from_le_bytes(b) as usize, 10)
    } else {
        let mut b = [0u8; 4];
        r.read_exact(&mut b)
            .map_err(|_| bad(path, "truncated header"))?;
        (u32::from_le_bytes(b) as usize, 12)
    };
    // NumPy itself refuses headers above 10,000 bytes.
    if len > 10_000 {
        return Err(bad(path, "header is implausibly large"));
    }
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf)
        .map_err(|_| bad(path, "truncated header"))?;
    let dict = std::str::from_utf8(&buf).map_err(|_| bad(path, "header is not text"))?;

    let descr = field(dict, "descr")
        .and_then(|s| s.strip_prefix('\''))
        .and_then(|s| s.split('\'').next())
        .ok_or_else(|| bad(path, "missing dtype"))?
        .to_string();
    let fortran = field(dict, "fortran_order")
        .ok_or_else(|| bad(path, "missing memory order"))?
        .starts_with("True");
    let shape = field(dict, "shape")
        .and_then(|s| s.strip_prefix('('))
        .and_then(|s| s.split(')').next())
        .ok_or_else(|| bad(path, "missing shape"))?
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.parse::<usize>())
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(|_| bad(path, "malformed shape"))?;
    Ok(Header {
        descr,
        fortran,
        shape,
        offset: prefix + len,
    })
}

/// Encode the header NumPy would write for a C-ordered `<f4` matrix.
pub fn encode_header(rows: usize, dim: usize) -> Vec<u8> {
    let dict = format!("{{'descr': '<f4', 'fortran_order': False, 'shape': ({rows}, {dim}), }}");
    // Pad so the data starts on a 64-byte boundary, ending in a newline.
    let total = (10 + dict.len() + 1).div_ceil(64) * 64;
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&[1, 0]);
    out.extend_from_slice(&((total - 10) as u16).to_le_bytes());
    out.extend_from_slice(dict.as_bytes());
    out.resize(total - 1, b' ');
    out.push(b'\n');
    out
}

fn check_shape(h: &Header, rows: usize, dim: usize) -> Result<()> {
    if h.shape != [rows, dim] {
        let got: Vec<String> = h.shape.iter().map(usize::to_string).collect();
        let comma = if got.len() == 1 { "," } else { "" };
        return Err(Error::invalid(format!(
            "vector file shape mismatch: expected ({rows}, {dim}), got ({}{comma})",
            got.join(", ")
        )));
    }
    Ok(())
}

/// Validate a file that is about to be memory-mapped and return its data offset.
pub fn check_mappable(path: &Path, rows: usize, dim: usize) -> Result<usize> {
    let mut f = File::open(path)?;
    let h = read_header(&mut f, path)?;
    if h.descr != "<f4" {
        return Err(Error::invalid(format!(
            "vector file dtype mismatch: expected float32, got {}",
            h.descr
        )));
    }
    if h.fortran {
        return Err(bad(path, "Fortran-ordered data cannot be memory-mapped"));
    }
    check_shape(&h, rows, dim)?;
    if h.offset % 4 != 0 {
        return Err(bad(path, "data is not aligned for memory mapping"));
    }
    if f.metadata()?.len() < (h.offset + rows * dim * 4) as u64 {
        return Err(bad(path, "file is truncated"));
    }
    Ok(h.offset)
}

/// Read a whole matrix into memory, converting other float types to `f32`.
pub fn read_matrix(path: &Path, rows: usize, dim: usize) -> Result<Vec<f32>> {
    let mut r = BufReader::with_capacity(1 << 20, File::open(path)?);
    let h = read_header(&mut r, path)?;
    check_shape(&h, rows, dim)?;
    let n = rows * dim;
    let width = match h.descr.as_str() {
        "<f4" => 4,
        "<f8" => 8,
        other => {
            return Err(Error::invalid(format!(
                "vector file dtype mismatch: expected float32, got {other}"
            )))
        }
    };
    let have = r.get_ref().metadata()?.len();
    if have < (h.offset + n * width) as u64 {
        return Err(bad(path, "file is truncated"));
    }
    let mut out = Vec::with_capacity(n);
    let mut buf = vec![0u8; (1 << 20).min((n * width).max(1))];
    let mut left = n * width;
    while left > 0 {
        let take = left.min(buf.len());
        r.read_exact(&mut buf[..take])?;
        if width == 4 {
            out.extend(
                buf[..take]
                    .as_chunks()
                    .0
                    .iter()
                    .map(|b| f32::from_le_bytes(*b)),
            );
        } else {
            out.extend(
                buf[..take]
                    .as_chunks()
                    .0
                    .iter()
                    .map(|b| f64::from_le_bytes(*b) as f32),
            );
        }
        left -= take;
    }
    if h.fortran {
        let col = out;
        out = vec![0.0; n];
        for i in 0..rows {
            for j in 0..dim {
                out[i * dim + j] = col[j * rows + i];
            }
        }
    }
    Ok(out)
}

pub fn write_matrix(path: &Path, data: &[f32], dim: usize) -> Result<()> {
    let rows = data.len().checked_div(dim).unwrap_or(0);
    let mut f = File::create(path)?;
    f.write_all(&encode_header(rows, dim))?;
    #[cfg(target_endian = "little")]
    f.write_all(bytemuck::cast_slice(data))?;
    #[cfg(target_endian = "big")]
    for v in data {
        f.write_all(&v.to_le_bytes())?;
    }
    f.flush()?;
    Ok(())
}

/// Create a zero-filled matrix file (sparse where the filesystem allows it).
pub fn create_zeroed(path: &Path, rows: usize, dim: usize) -> Result<()> {
    let mut f = File::create(path)?;
    let header = encode_header(rows, dim);
    f.write_all(&header)?;
    f.set_len((header.len() + rows * dim * 4) as u64)?;
    Ok(())
}
