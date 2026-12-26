use picovdb_core::kernel::{dot, normalize, search, Candidates, Hit};

fn random(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s % 20_001) as f32 / 10_000.0 - 1.0
        })
        .collect()
}

fn unit_rows(n: usize, dim: usize, seed: u64) -> Vec<f32> {
    let mut v = random(n * dim, seed);
    v.chunks_mut(dim).for_each(normalize);
    v
}

fn naive(vectors: &[f32], dim: usize, rows: &[usize], q: &[f32], k: usize) -> Vec<(usize, f64)> {
    let mut all: Vec<(usize, f64)> = rows
        .iter()
        .map(|&r| {
            let v = &vectors[r * dim..(r + 1) * dim];
            (r, v.iter().zip(q).map(|(a, b)| *a as f64 * *b as f64).sum())
        })
        .collect();
    all.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    all.truncate(k);
    all
}

fn assert_matches(got: &[Hit], want: &[(usize, f64)]) {
    assert_eq!(got.len(), want.len());
    for (g, w) in got.iter().zip(want) {
        // Compare scores: rounding may swap rows whose scores are equal.
        assert!((g.score as f64 - w.1).abs() < 1e-5, "{g:?} vs {w:?}");
    }
}

#[test]
fn dot_handles_every_tail_length() {
    for n in 0..100 {
        let (a, b) = (random(n, 3), random(n, 7));
        let want: f64 = a.iter().zip(&b).map(|(x, y)| *x as f64 * *y as f64).sum();
        assert!((dot(&a, &b) as f64 - want).abs() < 1e-4, "n={n}");
    }
}

#[test]
fn zero_vector_becomes_first_axis() {
    let mut v = vec![0.0; 5];
    normalize(&mut v);
    assert_eq!(v, [1.0, 0.0, 0.0, 0.0, 0.0]);
}

#[test]
fn matches_brute_force_for_single_batch_and_subset() {
    let dim = 37;
    // Spans several blocks, so both the threaded and serial paths run.
    for n in [1, 50, 1024, 1025, 9000] {
        let vectors = unit_rows(n, dim, 11);
        let all: Vec<usize> = (0..n).collect();
        let odd: Vec<usize> = (0..n).filter(|r| r % 3 == 1).collect();
        for nq in [1, 7, 8, 12, 33] {
            let queries = unit_rows(nq, dim, 5);
            for k in [1, 10, 100, n + 5] {
                let got = search(&vectors, dim, Candidates::All(n), &queries, k);
                let sub = search(&vectors, dim, Candidates::Rows(&odd), &queries, k);
                assert_eq!(got.len(), nq);
                for (i, q) in queries.chunks(dim).enumerate() {
                    assert_matches(&got[i], &naive(&vectors, dim, &all, q, k));
                    assert_matches(&sub[i], &naive(&vectors, dim, &odd, q, k));
                    assert!(sub[i].iter().all(|h| h.row % 3 == 1));
                }
            }
        }
    }
}

#[test]
fn equal_scores_come_back_in_row_order() {
    let n = 5000;
    let vectors: Vec<f32> = [1.0, 0.0].repeat(n);
    for nq in [1, 16] {
        let queries = [1.0, 0.0].repeat(nq);
        for hits in search(&vectors, 2, Candidates::All(n), &queries, 7) {
            let rows: Vec<usize> = hits.iter().map(|h| h.row).collect();
            assert_eq!(rows, [0, 1, 2, 3, 4, 5, 6]);
        }
    }
}

#[test]
fn nan_scores_sort_last() {
    let vectors = [f32::NAN, 0.0, 0.5, 0.5, 1.0, 0.0];
    let hits = &search(&vectors, 2, Candidates::All(3), &[1.0, 0.0], 3)[0];
    let rows: Vec<usize> = hits.iter().map(|h| h.row).collect();
    assert_eq!(rows, [2, 1, 0]);
}

#[test]
fn nothing_to_return() {
    let none = search(&[], 2, Candidates::All(0), &[1.0, 0.0], 3);
    assert_eq!(none, vec![vec![]]);
    let zero_k = search(&[1.0, 0.0], 2, Candidates::All(1), &[1.0, 0.0], 0);
    assert_eq!(zero_k, vec![vec![]]);
}
