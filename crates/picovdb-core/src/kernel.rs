//! Exact inner-product scoring and top-k selection.

use std::cmp::Ordering;
use std::sync::{Arc, Mutex};

use rayon::prelude::*;
use rayon::{ThreadPool, ThreadPoolBuilder};

/// Rows scored per task with plain dot products.
const DOT_BLOCK: usize = 1024;
/// Rows scored per task with a matrix multiply, and the smallest batch for
/// which that beats dot products. Both measured at 100,000 x 1024.
#[cfg(target_os = "macos")]
const GEMM: (usize, usize) = (4096, 8);
#[cfg(not(target_os = "macos"))]
const GEMM: (usize, usize) = (2048, 12);
/// Below this many multiply-adds, starting threads costs more than it saves.
const PARALLEL_MIN_WORK: usize = 1 << 20;

/// The search threads of this process. A forked child (Python's
/// `multiprocessing`) inherits the pool but not its threads, so waiting on it
/// would hang; the child gets a new pool instead.
fn pool() -> Option<Arc<ThreadPool>> {
    static POOL: Mutex<Option<(u32, Arc<ThreadPool>)>> = Mutex::new(None);
    let mut slot = POOL.lock().unwrap_or_else(|e| e.into_inner());
    let pid = std::process::id();
    if let Some((owner, pool)) = slot.as_ref() {
        if *owner == pid {
            return Some(pool.clone());
        }
    }
    // Dropping the parent's pool would try to join threads that do not exist.
    std::mem::forget(slot.take());
    let pool = Arc::new(
        ThreadPoolBuilder::new()
            .thread_name(|i| format!("picovdb-{i}"))
            .build()
            .ok()?,
    );
    *slot = Some((pid, pool.clone()));
    Some(pool)
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Hit {
    pub row: usize,
    pub score: f32,
}

/// Best first: higher score, then lower row. NaN scores sort last.
fn rank(a: &Hit, b: &Hit) -> Ordering {
    a.score
        .is_nan()
        .cmp(&b.score.is_nan())
        .then_with(|| b.score.partial_cmp(&a.score).unwrap_or(Ordering::Equal))
        .then_with(|| a.row.cmp(&b.row))
}

#[inline(always)]
fn dot_lanes(a: &[f32], b: &[f32], fma: impl Fn(f32, f32, f32) -> f32) -> f32 {
    const LANES: usize = 32;
    let mut acc = [0f32; LANES];
    let ((ca, ra), (cb, rb)) = (a.as_chunks::<LANES>(), b.as_chunks::<LANES>());
    let tail: f32 = ra.iter().zip(rb).map(|(x, y)| x * y).sum();
    for (x, y) in ca.iter().zip(cb) {
        for i in 0..LANES {
            acc[i] = fma(x[i], y[i], acc[i]);
        }
    }
    acc.iter().sum::<f32>() + tail
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_avx2(a: &[f32], b: &[f32]) -> f32 {
    dot_lanes(a, b, f32::mul_add)
}

pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            // SAFETY: the required CPU features were just detected.
            return unsafe { dot_avx2(a, b) };
        }
        dot_lanes(a, b, |x, y, z| x * y + z)
    }
    #[cfg(target_arch = "aarch64")]
    {
        dot_lanes(a, b, f32::mul_add)
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        dot_lanes(a, b, |x, y, z| x * y + z)
    }
}

/// Scale to unit length in place; a zero vector becomes the first basis vector.
pub fn normalize(v: &mut [f32]) {
    let norm = dot(v, v).sqrt();
    scale_to_unit(v, norm);
}

/// As [`normalize`], with the norm already known.
pub fn scale_to_unit(v: &mut [f32], norm: f32) {
    if norm == 0.0 {
        v.fill(0.0);
        if let Some(first) = v.first_mut() {
            *first = 1.0;
        }
    } else {
        v.iter_mut().for_each(|x| *x /= norm);
    }
}

#[cfg(target_os = "macos")]
mod blas {
    #[link(name = "Accelerate", kind = "framework")]
    extern "C" {
        #[allow(clippy::too_many_arguments)]
        fn cblas_sgemm(
            order: i32,
            trans_a: i32,
            trans_b: i32,
            m: i32,
            n: i32,
            k: i32,
            alpha: f32,
            a: *const f32,
            lda: i32,
            b: *const f32,
            ldb: i32,
            beta: f32,
            c: *mut f32,
            ldc: i32,
        );
    }

    /// `out[q][r] = queries[q] . rows[r]`
    pub fn score_block(queries: &[f32], rows: &[f32], dim: usize, out: &mut [f32]) {
        let (nq, nr) = (queries.len() / dim, rows.len() / dim);
        assert_eq!(out.len(), nq * nr);
        // SAFETY: the slice lengths match the dimensions passed, checked above.
        unsafe {
            cblas_sgemm(
                101, // row major
                111, // queries as is
                112, // rows transposed
                nq as i32,
                nr as i32,
                dim as i32,
                1.0,
                queries.as_ptr(),
                dim as i32,
                rows.as_ptr(),
                dim as i32,
                0.0,
                out.as_mut_ptr(),
                nr as i32,
            );
        }
    }
}

#[cfg(not(target_os = "macos"))]
mod blas {
    /// `out[q][r] = queries[q] . rows[r]`
    pub fn score_block(queries: &[f32], rows: &[f32], dim: usize, out: &mut [f32]) {
        let (nq, nr) = (queries.len() / dim, rows.len() / dim);
        assert_eq!(out.len(), nq * nr);
        // SAFETY: strides and sizes describe exactly the three slices above.
        unsafe {
            gemm::gemm(
                nq,
                nr,
                dim,
                out.as_mut_ptr(),
                1,
                nr as isize,
                false,
                queries.as_ptr(),
                1,
                dim as isize,
                rows.as_ptr(),
                dim as isize,
                1,
                0.0,
                1.0,
                false,
                false,
                false,
                gemm::Parallelism::None,
            );
        }
    }
}

/// The rows a query may return.
#[derive(Debug, Clone, Copy)]
pub enum Candidates<'a> {
    /// Rows `0..n`.
    All(usize),
    /// Specific rows, ascending.
    Rows(&'a [usize]),
}

impl Candidates<'_> {
    pub fn len(&self) -> usize {
        match self {
            Candidates::All(n) => *n,
            Candidates::Rows(r) => r.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn row(&self, i: usize) -> usize {
        match self {
            Candidates::All(_) => i,
            Candidates::Rows(r) => r[i],
        }
    }
}

/// Keeps the best `k` hits, compacting only when the buffer fills up.
struct TopK {
    k: usize,
    hits: Vec<Hit>,
    /// Scores below this can no longer make the cut.
    floor: f32,
}

impl TopK {
    fn new(k: usize) -> Self {
        TopK {
            k,
            hits: Vec::new(),
            floor: f32::NEG_INFINITY,
        }
    }

    #[inline]
    fn push(&mut self, row: usize, score: f32) {
        if score < self.floor {
            return;
        }
        self.hits.push(Hit { row, score });
        if self.hits.len() >= self.k.saturating_mul(2).max(64) {
            self.compact();
        }
    }

    fn compact(&mut self) {
        if self.hits.len() > self.k {
            self.hits.select_nth_unstable_by(self.k - 1, rank);
            self.hits.truncate(self.k);
            let worst = self.hits[self.k - 1].score;
            if !worst.is_nan() {
                self.floor = worst;
            }
        }
    }

    fn merge(mut self, other: TopK) -> TopK {
        self.hits.extend(other.hits);
        self.compact();
        self
    }

    fn finish(mut self) -> Vec<Hit> {
        self.compact();
        self.hits.sort_unstable_by(rank);
        self.hits
    }
}

/// Best `k` candidates for each query, best first. `queries` holds whole rows
/// of length `dim`; both sides are expected to be normalized already.
pub fn search(
    vectors: &[f32],
    dim: usize,
    cand: Candidates<'_>,
    queries: &[f32],
    k: usize,
) -> Vec<Vec<Hit>> {
    let nq = queries.len().checked_div(dim).unwrap_or(0);
    let n = cand.len();
    let k = k.min(n);
    if k == 0 || nq == 0 {
        return vec![Vec::new(); nq];
    }

    let (gemm_block, gemm_min_queries) = GEMM;
    let use_gemm = nq >= gemm_min_queries;
    let block = if use_gemm { gemm_block } else { DOT_BLOCK };
    let score_range = |start: usize, end: usize| -> Vec<TopK> {
        let mut tops: Vec<TopK> = (0..nq).map(|_| TopK::new(k)).collect();
        if !use_gemm {
            for i in start..end {
                let row = cand.row(i);
                let v = &vectors[row * dim..(row + 1) * dim];
                for (top, q) in tops.iter_mut().zip(queries.chunks_exact(dim)) {
                    top.push(row, dot(v, q));
                }
            }
            return tops;
        }
        let count = end - start;
        let gathered: Vec<f32>;
        let rows = match cand {
            Candidates::All(_) => &vectors[start * dim..end * dim],
            Candidates::Rows(r) => {
                let mut buf = Vec::with_capacity(count * dim);
                for &row in &r[start..end] {
                    buf.extend_from_slice(&vectors[row * dim..(row + 1) * dim]);
                }
                gathered = buf;
                &gathered
            }
        };
        let mut scores = vec![0f32; nq * count];
        blas::score_block(queries, rows, dim, &mut scores);
        for (top, line) in tops.iter_mut().zip(scores.chunks_exact(count)) {
            for (i, &s) in line.iter().enumerate() {
                top.push(cand.row(start + i), s);
            }
        }
        tops
    };

    let blocks = n.div_ceil(block);
    let range = |b: usize| (b * block, ((b + 1) * block).min(n));
    let merge = |a: Vec<TopK>, b: Vec<TopK>| -> Vec<TopK> {
        a.into_iter().zip(b).map(|(x, y)| x.merge(y)).collect()
    };
    let work = n.saturating_mul(dim).saturating_mul(nq);
    let score = |b: usize| score_range(range(b).0, range(b).1);
    let threads = if blocks == 1 || work < PARALLEL_MIN_WORK {
        None
    } else {
        pool()
    };
    let tops = match threads {
        Some(pool) => pool.install(|| (0..blocks).into_par_iter().map(score).reduce_with(merge)),
        None => (0..blocks).map(score).reduce(merge),
    };
    tops.unwrap_or_default()
        .into_iter()
        .map(TopK::finish)
        .collect()
}
