//! Slot-based vector store: a matrix of normalized rows, the IDs and payloads
//! attached to them, a free list for deleted rows, and an optional HNSW index.

use std::cmp::Reverse;
use std::collections::{BTreeSet, BinaryHeap, HashMap};
use std::fs;
use std::hash::Hash;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use crate::ann::HnswIndex;
use crate::error::{Error, Result};
use crate::kernel::{self, Candidates, Hit};
use crate::matrix::Matrix;

/// Where a store named `base` keeps its files.
#[derive(Debug, Clone)]
pub struct Paths {
    pub ids: PathBuf,
    pub meta: PathBuf,
    pub vectors: PathBuf,
    pub faiss: PathBuf,
    base: String,
}

impl Paths {
    pub fn new(base: &str) -> Self {
        Paths {
            ids: format!("{base}.ids.json").into(),
            meta: format!("{base}.meta.json").into(),
            vectors: format!("{base}.vecs.npy").into(),
            faiss: format!("{base}.vecs.npy.faiss").into(),
            base: base.to_string(),
        }
    }

    /// A store exists once both its IDs and its vectors do.
    pub fn exists(&self) -> bool {
        self.ids.exists() && self.vectors.exists()
    }
}

#[derive(Debug, Clone)]
pub struct AnnConfig {
    pub m: usize,
    pub ef_construction: usize,
    /// Largest share of new rows, relative to the index size, that is added to
    /// the existing index instead of triggering a full rebuild.
    pub incremental_ratio: f64,
}

#[derive(Debug, Clone)]
pub struct StoreOptions {
    pub dim: usize,
    pub memmap: bool,
    pub capacity: Option<usize>,
    /// `None` disables the HNSW index.
    pub ann: Option<AnnConfig>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RebuildMode {
    Incremental,
    Full,
}

/// Outcome for one upserted item.
#[derive(Debug)]
pub struct Upserted<P> {
    pub row: usize,
    /// The payload that was replaced, or `None` for a new item.
    pub replaced: Option<P>,
}

struct Ann {
    config: AnnConfig,
    // Searching adjusts `efSearch` on the index, so even readers take turns.
    index: Mutex<HnswIndex>,
    dirty: bool,
    /// Rows added since the last build.
    added: BTreeSet<usize>,
    /// An indexed row changed or went away. HNSW cannot remove entries, so
    /// only a full rebuild fixes this.
    stale: bool,
    last_mode: Option<RebuildMode>,
    rebuilds: usize,
}

impl Ann {
    fn new(dim: usize, config: AnnConfig) -> Result<Self> {
        let index = Mutex::new(HnswIndex::new(dim, config.m, config.ef_construction)?);
        Ok(Ann {
            config,
            index,
            dirty: false,
            added: BTreeSet::new(),
            stale: false,
            last_mode: None,
            rebuilds: 0,
        })
    }

    fn index_mut(&mut self) -> &mut HnswIndex {
        self.index.get_mut().unwrap_or_else(|e| e.into_inner())
    }

    fn len(&self) -> usize {
        self.index.lock().unwrap_or_else(|e| e.into_inner()).len()
    }

    fn row_added(&mut self, row: usize) {
        self.dirty = true;
        self.added.insert(row);
    }

    fn row_changed(&mut self, row: usize) {
        self.dirty = true;
        if !self.added.contains(&row) {
            self.stale = true;
        }
    }

    fn row_removed(&mut self, row: usize) {
        self.dirty = true;
        if !self.added.remove(&row) {
            self.stale = true;
        }
    }

    fn rebuild(&mut self, vectors: &[f32], dim: usize, active: &[usize]) -> Result<()> {
        let indexed = self.index_mut().len();
        let small = self.added.len() as f64 <= indexed as f64 * self.config.incremental_ratio;
        let incremental = !self.stale && indexed > 0 && !self.added.is_empty() && small;
        let result = if incremental {
            let rows: Vec<usize> = self.added.iter().copied().collect();
            add_rows(self.index_mut(), vectors, dim, &rows)
        } else {
            HnswIndex::new(dim, self.config.m, self.config.ef_construction).and_then(|mut fresh| {
                add_rows(&mut fresh, vectors, dim, active)?;
                *self.index_mut() = fresh;
                Ok(())
            })
        };
        if let Err(e) = result {
            // A partial add leaves unknown contents: start over next time.
            self.dirty = true;
            self.stale = true;
            return Err(e);
        }
        self.added.clear();
        self.stale = false;
        self.dirty = false;
        self.rebuilds += 1;
        self.last_mode = Some(if incremental {
            RebuildMode::Incremental
        } else {
            RebuildMode::Full
        });
        Ok(())
    }
}

fn add_rows(index: &mut HnswIndex, vectors: &[f32], dim: usize, rows: &[usize]) -> Result<()> {
    if rows.is_empty() {
        return Ok(());
    }
    let last = rows.len() - 1;
    if rows[last] - rows[0] == last {
        // Rows are ascending, so this range is exactly those rows.
        return index.add(&vectors[rows[0] * dim..(rows[last] + 1) * dim], rows);
    }
    let mut data = Vec::with_capacity(rows.len() * dim);
    for &r in rows {
        data.extend_from_slice(&vectors[r * dim..(r + 1) * dim]);
    }
    index.add(&data, rows)
}

/// Whether a persisted index holds exactly the active rows and their vectors.
fn index_matches(index: &HnswIndex, vectors: &[f32], dim: usize, active: &[usize]) -> bool {
    index.dim() == dim
        && index.len() == active.len()
        && active
            .iter()
            .all(|&r| index.vector(r).as_deref() == Some(&vectors[r * dim..(r + 1) * dim]))
}

pub struct Store<K, P> {
    options: StoreOptions,
    paths: Paths,
    vectors: Matrix,
    ids: Vec<Option<K>>,
    docs: Vec<Option<P>>,
    row_of: HashMap<K, usize>,
    free: BinaryHeap<Reverse<usize>>,
    /// Rows in use, ascending.
    active: Vec<usize>,
    ann: Option<Ann>,
}

impl<K: Hash + Eq + Clone, P> Store<K, P> {
    /// Start an empty store. A memory-mapped store with a capacity creates its
    /// vector file right away; anything else touches no files until `save`.
    pub fn create(paths: Paths, options: StoreOptions) -> Result<Self> {
        let rows = match options.capacity {
            Some(n) if options.memmap => n,
            _ => 0,
        };
        let vectors = if options.memmap && options.capacity.is_some() {
            Matrix::create_mapped(&paths.vectors, rows, options.dim)?
        } else {
            Matrix::empty()
        };
        let ids = (0..rows).map(|_| None).collect();
        let docs = (0..rows).map(|_| None).collect();
        Self::assemble(paths, options, vectors, ids, docs)
    }

    /// Load a saved store whose IDs and payloads were already decoded.
    /// The second value says why a saved HNSW index was rebuilt, if it was.
    pub fn open(
        paths: Paths,
        options: StoreOptions,
        ids: Vec<Option<K>>,
        docs: Vec<Option<P>>,
    ) -> Result<(Self, Option<&'static str>)> {
        if docs.len() != ids.len() {
            return Err(Error::invalid(format!(
                "metadata length mismatch: {} ids but {} metadata entries",
                ids.len(),
                docs.len()
            )));
        }
        let vectors = Matrix::load(&paths.vectors, ids.len(), options.dim, options.memmap)?;
        let mut store = Self::assemble(paths, options, vectors, ids, docs)?;
        let note = store.load_ann()?;
        Ok((store, note))
    }

    fn assemble(
        paths: Paths,
        options: StoreOptions,
        vectors: Matrix,
        ids: Vec<Option<K>>,
        docs: Vec<Option<P>>,
    ) -> Result<Self> {
        let mut row_of = HashMap::new();
        let mut free = Vec::new();
        let mut active = Vec::new();
        for (row, (id, doc)) in ids.iter().zip(&docs).enumerate() {
            if doc.is_none() {
                free.push(Reverse(row));
                continue;
            }
            let Some(id) = id else {
                return Err(Error::invalid(format!("row {row} has metadata but no id")));
            };
            if let Some(first) = row_of.insert(id.clone(), row) {
                return Err(Error::invalid(format!(
                    "duplicate id in ids file: rows {first} and {row}"
                )));
            }
            active.push(row);
        }
        let ann = match &options.ann {
            Some(config) => Some(Ann::new(options.dim, config.clone())?),
            None => None,
        };
        Ok(Store {
            options,
            paths,
            vectors,
            ids,
            docs,
            row_of,
            free: free.into(),
            active,
            ann,
        })
    }

    fn load_ann(&mut self) -> Result<Option<&'static str>> {
        let dim = self.options.dim;
        let Some(ann) = &mut self.ann else {
            return Ok(None);
        };
        let vectors = self.vectors.as_slice();
        let note = if self.paths.faiss.exists() {
            match HnswIndex::read(&self.paths.faiss) {
                Ok(index) if index_matches(&index, vectors, dim, &self.active) => {
                    ann.index = Mutex::new(index);
                    return Ok(None);
                }
                Ok(_) => Some("FAISS index does not match the stored vectors; rebuilding"),
                Err(_) => Some("Failed to read FAISS index; rebuilding"),
            }
        } else {
            None
        };
        ann.rebuild(vectors, dim, &self.active)?;
        Ok(note)
    }

    // -- inspection --------------------------------------------------------

    pub fn paths(&self) -> &Paths {
        &self.paths
    }

    pub fn dim(&self) -> usize {
        self.options.dim
    }

    /// Number of live items.
    pub fn len(&self) -> usize {
        self.active.len()
    }

    pub fn is_empty(&self) -> bool {
        self.active.is_empty()
    }

    /// Number of slots, including deleted ones.
    pub fn slots(&self) -> usize {
        self.ids.len()
    }

    /// Live rows, ascending.
    pub fn active(&self) -> &[usize] {
        &self.active
    }

    pub fn row_of(&self, id: &K) -> Option<usize> {
        self.row_of.get(id).copied()
    }

    pub fn id(&self, row: usize) -> Option<&K> {
        self.ids.get(row)?.as_ref()
    }

    pub fn doc(&self, row: usize) -> Option<&P> {
        self.docs.get(row)?.as_ref()
    }

    pub fn vector(&self, row: usize) -> &[f32] {
        let d = self.options.dim;
        &self.vectors.as_slice()[row * d..(row + 1) * d]
    }

    pub fn is_mapped(&self) -> bool {
        self.vectors.is_mapped()
    }

    pub fn has_ann(&self) -> bool {
        self.ann.is_some()
    }

    pub fn ann_dirty(&self) -> bool {
        self.ann.as_ref().is_some_and(|a| a.dirty)
    }

    pub fn ann_len(&self) -> Option<usize> {
        self.ann.as_ref().map(Ann::len)
    }

    pub fn ann_last_mode(&self) -> Option<RebuildMode> {
        self.ann.as_ref().and_then(|a| a.last_mode)
    }

    pub fn ann_rebuilds(&self) -> usize {
        self.ann.as_ref().map_or(0, |a| a.rebuilds)
    }

    // -- mutation ----------------------------------------------------------

    /// Insert or replace items. `fill(i, row)` must write the unit-length
    /// vector of item `i`. Nothing changes if the batch does not fit.
    pub fn upsert(
        &mut self,
        items: Vec<(K, P)>,
        mut fill: impl FnMut(usize, &mut [f32]),
    ) -> Result<Vec<Upserted<P>>> {
        let mut fresh = std::collections::HashSet::new();
        for (id, _) in &items {
            if !self.row_of.contains_key(id) {
                fresh.insert(id);
            }
        }
        let appended = fresh.len().saturating_sub(self.free.len());
        drop(fresh);
        if let Some(cap) = self.options.capacity {
            if appended > 0 && self.ids.len() + appended > cap {
                return Err(Error::invalid("Database capacity exceeded"));
            }
        }
        if appended > 0 {
            self.vectors.grow(appended * self.options.dim);
            self.ids.reserve(appended);
            self.docs.reserve(appended);
        }

        let known = self.active.len();
        let mut out = Vec::with_capacity(items.len());
        for (i, (id, doc)) in items.into_iter().enumerate() {
            let (row, replaced) = match self.row_of.get(&id) {
                Some(&row) => {
                    if let Some(ann) = &mut self.ann {
                        ann.row_changed(row);
                    }
                    (row, self.docs[row].replace(doc))
                }
                None => {
                    let row = match self.free.pop() {
                        Some(Reverse(row)) => {
                            self.ids[row] = Some(id.clone());
                            self.docs[row] = Some(doc);
                            row
                        }
                        None => {
                            self.ids.push(Some(id.clone()));
                            self.docs.push(Some(doc));
                            self.ids.len() - 1
                        }
                    };
                    self.row_of.insert(id, row);
                    self.active.push(row);
                    if let Some(ann) = &mut self.ann {
                        ann.row_added(row);
                    }
                    (row, None)
                }
            };
            fill(i, self.vectors.row_mut(row, self.options.dim));
            out.push(Upserted { row, replaced });
        }
        if self.active.len() > known {
            // Stable sort: already-sorted runs make this close to a merge.
            self.active.sort();
        }
        Ok(out)
    }

    /// Delete one item, returning its row and payload. Call
    /// [`Store::finish_deletes`] once after a series of these.
    pub fn delete(&mut self, id: &K) -> Option<(usize, P)> {
        let row = self.row_of.remove(id)?;
        let doc = self.docs[row].take()?;
        self.vectors.row_mut(row, self.options.dim).fill(0.0);
        self.free.push(Reverse(row));
        if let Some(ann) = &mut self.ann {
            ann.row_removed(row);
        }
        Some((row, doc))
    }

    pub fn finish_deletes(&mut self) {
        let docs = &self.docs;
        self.active.retain(|&r| docs[r].is_some());
    }

    /// Drop deleted slots, renumbering rows. Returns whether anything moved.
    pub fn vacuum(&mut self) -> Result<bool> {
        if self.free.is_empty() {
            return Ok(false);
        }
        let dim = self.options.dim;
        let old = self.vectors.as_slice();
        let mut data = Vec::with_capacity(self.active.len() * dim);
        for &r in &self.active {
            data.extend_from_slice(&old[r * dim..(r + 1) * dim]);
        }
        self.vectors = Matrix::Owned(data);
        self.ids = self.active.iter().map(|&r| self.ids[r].take()).collect();
        self.docs = self.active.iter().map(|&r| self.docs[r].take()).collect();
        self.row_of = self
            .ids
            .iter()
            .enumerate()
            .filter_map(|(r, id)| Some((id.clone()?, r)))
            .collect();
        self.active = (0..self.ids.len()).collect();
        self.free.clear();
        if let Some(ann) = &mut self.ann {
            ann.dirty = true;
            ann.stale = true;
        }
        Ok(true)
    }

    /// Bring the HNSW index up to date; returns how long that took.
    pub fn rebuild_ann(&mut self) -> Result<Option<Duration>> {
        let Some(ann) = &mut self.ann else {
            return Ok(None);
        };
        let start = Instant::now();
        ann.rebuild(self.vectors.as_slice(), self.options.dim, &self.active)?;
        Ok(Some(start.elapsed()))
    }

    // -- search ------------------------------------------------------------

    /// Exact search over `rows` (ascending), or over every live row.
    pub fn search(&self, queries: &[f32], k: usize, rows: Option<&[usize]>) -> Vec<Vec<Hit>> {
        let rows = rows.unwrap_or(&self.active);
        let cand = if rows.len() == self.ids.len() {
            Candidates::All(rows.len())
        } else {
            Candidates::Rows(rows)
        };
        kernel::search(self.vectors.as_slice(), self.options.dim, cand, queries, k)
    }

    /// Approximate search over every live row through the HNSW index.
    pub fn search_ann(&self, queries: &[f32], k: usize, ef: usize) -> Result<Vec<Vec<Hit>>> {
        let ann = self
            .ann
            .as_ref()
            .ok_or_else(|| Error::Faiss("this store has no FAISS index".into()))?;
        // FAISS allocates k results per query whatever the index holds.
        let k = k.min(self.active.len());
        if k == 0 {
            let queries = queries.len().checked_div(self.options.dim).unwrap_or(0);
            return Ok(vec![Vec::new(); queries]);
        }
        let mut index = ann.index.lock().unwrap_or_else(|e| e.into_inner());
        index.search(queries, k, ef)
    }

    // -- persistence -------------------------------------------------------

    /// Write every file under a temporary name, then move them into place.
    /// The caller encodes `ids` and the metadata, whose format it owns.
    pub fn save(&mut self, ids: &[u8], meta: &[u8]) -> Result<()> {
        let p = self.paths.clone();
        let tmp_ids = PathBuf::from(format!("{}.ids.json.tmp", p.base));
        let tmp_meta = PathBuf::from(format!("{}.meta.json.tmp", p.base));
        let tmp_vecs = PathBuf::from(format!("{}.vecs.tmp.npy", p.base));
        let tmp_faiss = PathBuf::from(format!("{}.vecs.npy.faiss.tmp", p.base));

        let result = (|| {
            if self.ann_dirty() {
                self.rebuild_ann()?;
            }
            fs::write(&tmp_ids, ids)?;
            crate::npy::write_matrix(&tmp_vecs, self.vectors.as_slice(), self.options.dim)?;
            fs::write(&tmp_meta, meta)?;
            if let Some(ann) = &mut self.ann {
                ann.index_mut().write(&tmp_faiss)?;
            }

            fs::rename(&tmp_ids, &p.ids)?;
            self.replace_vectors(&tmp_vecs)?;
            fs::rename(&tmp_meta, &p.meta)?;
            if self.ann.is_some() {
                fs::rename(&tmp_faiss, &p.faiss)?;
            } else if p.faiss.exists() {
                // Left by a FAISS-enabled build; it no longer matches.
                fs::remove_file(&p.faiss)?;
            }
            Ok(())
        })();
        for tmp in [&tmp_ids, &tmp_vecs, &tmp_meta, &tmp_faiss] {
            // Only still there if something failed above.
            let _ = fs::remove_file(tmp);
        }
        result
    }

    /// Move a newly written vector file into place. A mapped matrix is
    /// unmapped first (Windows refuses to replace a mapped file) and mapped
    /// again after, so later in-place updates reach the new file.
    fn replace_vectors(&mut self, tmp: &Path) -> Result<()> {
        let target = self.paths.vectors.clone();
        if !self.vectors.is_mapped() {
            fs::rename(tmp, target)?;
            return Ok(());
        }
        let (rows, dim) = (self.ids.len(), self.options.dim);
        self.vectors = Matrix::empty();
        let renamed = fs::rename(tmp, &target);
        self.vectors = Matrix::load(&target, rows, dim, true)?;
        renamed?;
        Ok(())
    }

    pub fn flush(&self) -> Result<()> {
        self.vectors.flush()
    }
}
