use std::fs;

use picovdb_core::kernel::normalize;
use picovdb_core::{npy, AnnConfig, Paths, Store, StoreOptions};
use tempfile::TempDir;

type TestStore = Store<String, u32>;

fn options(dim: usize) -> StoreOptions {
    StoreOptions {
        dim,
        memmap: false,
        capacity: None,
        ann: None,
    }
}

fn paths(dir: &TempDir) -> Paths {
    Paths::new(dir.path().join("db").to_str().unwrap())
}

fn put(store: &mut TestStore, items: &[(&str, u32, &[f32])]) -> picovdb_core::Result<Vec<usize>> {
    let keys = items.iter().map(|(k, p, _)| (k.to_string(), *p)).collect();
    let done = store.upsert(keys, |i, row| {
        row.copy_from_slice(items[i].2);
        normalize(row);
    })?;
    Ok(done.iter().map(|u| u.row).collect())
}

fn remove(store: &mut TestStore, ids: &[&str]) {
    for id in ids {
        store.delete(&id.to_string());
    }
    store.finish_deletes();
}

/// Save with a stand-in encoding and return what a loader would decode.
type Decoded = (Vec<Option<String>>, Vec<Option<u32>>);
fn save(store: &mut TestStore) -> Decoded {
    store.save(b"[]", b"{}").unwrap();
    let rows = 0..store.slots();
    (
        rows.clone().map(|r| store.id(r).cloned()).collect(),
        rows.map(|r| store.doc(r).copied()).collect(),
    )
}

#[test]
fn reuses_lowest_free_slots_then_appends() {
    let dir = TempDir::new().unwrap();
    let mut s = TestStore::create(paths(&dir), options(2)).unwrap();
    let v: &[f32] = &[1.0, 1.0];
    put(
        &mut s,
        &[("a", 0, v), ("b", 1, v), ("c", 2, v), ("d", 3, v)],
    )
    .unwrap();
    remove(&mut s, &["c", "a"]);
    assert_eq!(s.active(), [1, 3]);
    let rows = put(&mut s, &[("e", 4, v), ("f", 5, v), ("g", 6, v)]).unwrap();
    assert_eq!(rows, [0, 2, 4]);
    assert_eq!(s.active(), [0, 1, 2, 3, 4]);
}

#[test]
fn repeated_id_in_one_batch_keeps_the_last() {
    let dir = TempDir::new().unwrap();
    let mut s = TestStore::create(paths(&dir), options(2)).unwrap();
    put(&mut s, &[("x", 9, &[1.0, 1.0])]).unwrap();
    let rows = put(&mut s, &[("a", 1, &[1.0, 0.0]), ("a", 2, &[0.0, 1.0])]).unwrap();
    assert_eq!(rows, [1, 1]);
    assert_eq!((s.len(), s.doc(1)), (2, Some(&2)));
    assert_eq!(s.vector(1), [0.0, 1.0]);
}

#[test]
fn over_capacity_batch_changes_nothing() {
    let dir = TempDir::new().unwrap();
    let opts = StoreOptions {
        capacity: Some(2),
        ..options(2)
    };
    let mut s = TestStore::create(paths(&dir), opts).unwrap();
    let v: &[f32] = &[1.0, 0.0];
    put(&mut s, &[("a", 0, v)]).unwrap();
    let err = put(&mut s, &[("b", 0, v), ("c", 0, v)]).unwrap_err();
    assert_eq!(err.to_string(), "Database capacity exceeded");
    assert_eq!((s.len(), s.slots()), (1, 1));
}

#[test]
fn saved_store_reopens_identically() {
    for memmap in [false, true] {
        let dir = TempDir::new().unwrap();
        let mut s = TestStore::create(paths(&dir), options(2)).unwrap();
        put(&mut s, &[("a", 1, &[3.0, 4.0]), ("b", 2, &[1.0, 0.0])]).unwrap();
        remove(&mut s, &["b"]);
        let (ids, docs) = save(&mut s);
        let opts = StoreOptions {
            memmap,
            ..options(2)
        };
        let (r, _) = TestStore::open(paths(&dir), opts, ids, docs).unwrap();
        assert_eq!(r.active(), [0]);
        assert_eq!(r.vector(0), s.vector(0));
        assert_eq!(r.is_mapped(), memmap);
        let left: Vec<_> = fs::read_dir(dir.path())
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .filter(|n| n.contains("tmp"))
            .collect();
        assert!(left.is_empty(), "{left:?}");
    }
}

#[test]
fn mapped_store_keeps_writing_to_the_saved_file() {
    let dir = TempDir::new().unwrap();
    let opts = StoreOptions {
        memmap: true,
        capacity: Some(3),
        ..options(2)
    };
    let mut s = TestStore::create(paths(&dir), opts).unwrap();
    put(&mut s, &[("a", 1, &[1.0, 0.0])]).unwrap();
    save(&mut s);
    // An update after saving must land in the new file, not the replaced one.
    put(&mut s, &[("a", 1, &[0.0, 1.0])]).unwrap();
    s.flush().unwrap();
    let on_disk = npy::read_matrix(&paths(&dir).vectors, 3, 2).unwrap();
    assert_eq!(on_disk[..2], [0.0, 1.0]);
}

#[test]
fn failed_save_leaves_the_old_files() {
    let dir = TempDir::new().unwrap();
    let mut s = TestStore::create(paths(&dir), options(2)).unwrap();
    put(&mut s, &[("a", 1, &[1.0, 0.0])]).unwrap();
    save(&mut s);
    let before = fs::read(paths(&dir).vectors).unwrap();
    put(&mut s, &[("b", 2, &[0.0, 1.0])]).unwrap();
    // A directory in the way makes writing the last temporary file fail.
    fs::create_dir(dir.path().join("db.meta.json.tmp")).unwrap();
    assert!(s.save(b"new", b"new").is_err());
    assert_eq!(fs::read(paths(&dir).vectors).unwrap(), before);
    assert_eq!(fs::read(paths(&dir).ids).unwrap(), b"[]");
    assert!(!dir.path().join("db.ids.json.tmp").exists());
}

#[test]
fn rejects_inconsistent_files() {
    let dir = TempDir::new().unwrap();
    let mut s = TestStore::create(paths(&dir), options(2)).unwrap();
    put(&mut s, &[("a", 1, &[1.0, 0.0]), ("b", 2, &[0.0, 1.0])]).unwrap();
    let (ids, docs) = save(&mut s);
    let open = |dim, memmap, ids: &[Option<String>], docs: &[Option<u32>]| {
        let opts = StoreOptions {
            memmap,
            ..options(dim)
        };
        match TestStore::open(paths(&dir), opts, ids.to_vec(), docs.to_vec()) {
            Ok(_) => panic!("inconsistent store was accepted"),
            Err(e) => e.to_string(),
        }
    };
    for memmap in [false, true] {
        assert_eq!(
            open(3, memmap, &ids, &docs),
            "vector file shape mismatch: expected (2, 3), got (2, 2)"
        );
    }
    assert!(open(2, false, &ids, &docs[..1]).contains("metadata length mismatch"));
    let twice = vec![ids[0].clone(), ids[0].clone()];
    assert!(open(2, false, &twice, &docs).contains("duplicate id"));
    assert!(open(2, false, &[None, ids[1].clone()], &docs).contains("no id"));

    let file = paths(&dir).vectors;
    let good = fs::read(&file).unwrap();
    fs::write(&file, &good[..good.len() - 4]).unwrap();
    assert!(open(2, false, &ids, &docs).contains("truncated"));
    assert!(open(2, true, &ids, &docs).contains("truncated"));
    fs::write(&file, b"garbage, not an array").unwrap();
    assert!(open(2, false, &ids, &docs).contains("not a .npy file"));
}

#[test]
fn vacuum_renumbers_rows() {
    let dir = TempDir::new().unwrap();
    let mut s = TestStore::create(paths(&dir), options(2)).unwrap();
    put(
        &mut s,
        &[
            ("a", 1, &[1.0, 0.0]),
            ("b", 2, &[1.0, 1.0]),
            ("c", 3, &[0.0, 1.0]),
        ],
    )
    .unwrap();
    assert!(!s.vacuum().unwrap());
    remove(&mut s, &["a"]);
    assert!(s.vacuum().unwrap());
    assert_eq!((s.slots(), s.row_of(&"c".to_string())), (2, Some(1)));
    assert_eq!(s.vector(1), [0.0, 1.0]);
}

#[test]
fn saving_without_faiss_drops_a_stale_index() {
    let dir = TempDir::new().unwrap();
    fs::write(paths(&dir).faiss, b"old index").unwrap();
    let mut s = TestStore::create(paths(&dir), options(2)).unwrap();
    put(&mut s, &[("a", 1, &[1.0, 0.0])]).unwrap();
    save(&mut s);
    assert!(!paths(&dir).faiss.exists());
}

#[test]
fn faiss_absent_is_an_error_not_a_crash() {
    if picovdb_core::HAS_FAISS {
        return;
    }
    let dir = TempDir::new().unwrap();
    let opts = StoreOptions {
        ann: Some(ann(0.2)),
        ..options(2)
    };
    assert!(TestStore::create(paths(&dir), opts).is_err());
}

fn ann(incremental_ratio: f64) -> AnnConfig {
    AnnConfig {
        m: 16,
        ef_construction: 80,
        incremental_ratio,
    }
}

#[cfg(feature = "faiss")]
mod faiss {
    use super::*;
    use picovdb_core::RebuildMode;

    fn vector(i: usize) -> Vec<f32> {
        (0..8)
            .map(|d| ((i * 31 + d * 17) % 97) as f32 - 48.0)
            .collect()
    }

    fn filled(dir: &TempDir, n: usize) -> TestStore {
        let opts = StoreOptions {
            ann: Some(ann(0.2)),
            ..options(8)
        };
        let mut s = TestStore::create(paths(dir), opts).unwrap();
        add(&mut s, 0..n);
        s.rebuild_ann().unwrap();
        s
    }

    fn add(s: &mut TestStore, range: std::ops::Range<usize>) {
        let keys = range
            .clone()
            .map(|i| (format!("id{i}"), i as u32))
            .collect();
        s.upsert(keys, |i, row| {
            row.copy_from_slice(&vector(range.start + i));
            normalize(row);
        })
        .unwrap();
    }

    fn nearest(s: &TestStore, i: usize) -> Vec<usize> {
        let mut q = vector(i);
        normalize(&mut q);
        let hits = s.search_ann(&q, 5, 64).unwrap();
        hits[0].iter().map(|h| h.row).collect()
    }

    #[test]
    fn deleting_one_row_keeps_the_rest_searchable() {
        // The Python version emptied its index here and returned nothing.
        let dir = TempDir::new().unwrap();
        let mut s = filled(&dir, 90);
        remove(&mut s, &["id1"]);
        assert!(s.ann_dirty());
        s.rebuild_ann().unwrap();
        assert_eq!(s.ann_len(), Some(89));
        assert_eq!(s.ann_last_mode(), Some(RebuildMode::Full));
        assert_eq!(nearest(&s, 5)[0], 5);
        assert!(!nearest(&s, 1).contains(&1));
    }

    #[test]
    fn updating_one_row_replaces_its_vector() {
        let dir = TempDir::new().unwrap();
        let mut s = filled(&dir, 90);
        s.upsert(vec![("id3".into(), 3)], |_, row| {
            row.copy_from_slice(&vector(95));
            normalize(row);
        })
        .unwrap();
        s.rebuild_ann().unwrap();
        assert_eq!(s.ann_len(), Some(90));
        assert_eq!(nearest(&s, 95)[0], 3);
    }

    #[test]
    fn small_additions_are_incremental_and_large_ones_are_not() {
        let dir = TempDir::new().unwrap();
        let mut s = filled(&dir, 50);
        add(&mut s, 50..55);
        s.rebuild_ann().unwrap();
        assert_eq!(s.ann_last_mode(), Some(RebuildMode::Incremental));
        assert_eq!((s.ann_len(), nearest(&s, 52)[0]), (Some(55), 52));
        add(&mut s, 55..90);
        s.rebuild_ann().unwrap();
        assert_eq!(s.ann_last_mode(), Some(RebuildMode::Full));
        assert_eq!(s.ann_len(), Some(90));
    }

    #[test]
    fn saved_index_is_reused_only_when_it_matches() {
        let dir = TempDir::new().unwrap();
        let mut s = filled(&dir, 30);
        let (ids, docs) = save(&mut s);
        let opts = StoreOptions {
            ann: Some(ann(0.2)),
            ..options(8)
        };
        let open =
            || TestStore::open(paths(&dir), opts.clone(), ids.clone(), docs.clone()).unwrap();
        let (r, note) = open();
        assert_eq!((r.ann_rebuilds(), note), (0, None));

        // Same shape and count, different vectors.
        let other = TempDir::new().unwrap();
        let mut o = filled(&other, 0);
        add(&mut o, 40..70);
        save(&mut o);
        fs::copy(paths(&other).faiss, paths(&dir).faiss).unwrap();
        let (r, note) = open();
        assert_eq!(r.ann_rebuilds(), 1);
        assert!(note.unwrap().contains("does not match"));
        assert_eq!(nearest(&r, 7)[0], 7);

        fs::write(paths(&dir).faiss, b"junk").unwrap();
        let (r, note) = open();
        assert_eq!(r.ann_rebuilds(), 1);
        assert!(note.unwrap().contains("Failed to read"));
    }
}
