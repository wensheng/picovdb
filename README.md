# picovdb
-----

An extremely fast, ultra-lightweight local vector database for Python, written in Rust.

**"extremely fast"**: exact search over 100,000 vectors of 1024 dimensions in under 4 ms, or about 0.2 ms per query in batches

**"ultra-lightweight"**: a wheel under 1 MB whose only dependency is NumPy

## Install

```shell
pip install picovdb
```

Wheels cover Python 3.10+ on Linux, macOS and Windows. Elsewhere pip builds from source, which needs a [Rust toolchain](https://rustup.rs).

## Usage

**Create a db:**

(Use SentenceTransformer embedding as example)
```python
from picovdb import PicoVectorDB
from sentence_transformers import SentenceTransformer

CHUNK_SIZE = 256
model = SentenceTransformer('all-MiniLM-L6-v2')
dim = model.get_sentence_embedding_dimension()

with open('A_Christmas_Carol.txt', encoding='UTF8') as f:
    content = f.read()
    num_chunks = len(content) // CHUNK_SIZE + 1
    chunks = [content[i * CHUNK_SIZE: (i + 1) * CHUNK_SIZE] for i in range(num_chunks)]
    embeddings = model.encode(chunks)
    data = [
        {
            "_vector_": embeddings[i],
            "_id_": i,
            "content": chunks[i],
        }
        for i in range(num_chunks)
    ]
    db = PicoVectorDB(embedding_dim=dim, storage_file='_acc')
    db.upsert(data)
    db.save()
```

**Query**
```python
from picovdb import PicoVectorDB
from sentence_transformers import SentenceTransformer

model = SentenceTransformer('all-MiniLM-L6-v2')
dim = model.get_sentence_embedding_dimension()

db = PicoVectorDB(embedding_dim=dim, storage_file='_acc')
txt = "Are there no prisons? Are there no workhouses?"
emb = model.encode(txt)
q = db.query(emb, top_k=3)
print('query results:', q)
```

**Filter, update, delete**
```python
db = PicoVectorDB(embedding_dim=dim, storage_file='_acc', indexed_fields=['author'])
db.query(emb, where={"author": "Dickens"})             # fast: `author` is indexed
db.query(emb, where={"year": {"$in": [1843, 1844]}})
db.query(emb, where=lambda item: item["year"] < 1850)  # any Python function
db.query(emb, ids=[1, 2, 3], better_than=0.5)
db.get(1)
db.delete([1, 2])
```

IDs can be strings or integers. An item without an `_id_` gets one derived from its vector. Metadata has to be JSON-serializable for `save()` to work.

## Benchmark

100,000 vectors, 1024 dimensions, top 10, exact search, Apple Silicon Mac with 10 cores:

| | 0.2.2 (NumPy) | 0.3.0 (Rust) |
|---|---|---|
| Insert 100,000 at once | 290 ms | 74 ms |
| Insert one more | 79 ms | 0.03 ms |
| Single query | 7.1 ms | 3.7 ms |
| Single query after a delete | 22 ms | 3.7 ms |
| Batch of 50 queries | 38 ms | 10 ms |
| Batch of 400 queries | 246 ms | 56 ms |
| Query with a `where` function | 19 ms | 5.9 ms |

Search uses all cores; set `RAYON_NUM_THREADS` before the first query to limit it.

## Upgrading from 0.2

The Python API and the files on disk are unchanged, and either version can open the other's stores. What differs:

- **FAISS is no longer picked up from `faiss-cpu`.** See below for building with it. Without it, searches are exact, and `query_backend="faiss"` falls back to exact search as before.
- Saving without FAISS removes an existing `.vecs.npy.faiss` file, since it would no longer match the vectors.
- `upsert` stores all of a batch or, if any item is invalid or it exceeds the capacity, none of it.
- Inconsistent or damaged files raise `ValueError` on load.
- `adaptive_buffer` and `argsort_threshold` are accepted but have no effect.
- Fixed: with FAISS, deleting or updating a few items emptied the index, so queries returned nothing.

## Building with FAISS

FAISS adds an approximate HNSW index, which pays off for much larger collections. It is slow to build, and deleting or updating an item means rebuilding it. It is not in the published wheels, so build from source with [FAISS](https://github.com/facebookresearch/faiss) and its C API installed:

```shell
FAISS_DIR=/path/to/faiss pip install picovdb --no-binary picovdb \
    --config-settings=build-args="--features faiss"
```

- `FAISS_DIR` must contain `include` and `lib`. Build FAISS with `-DFAISS_ENABLE_C_API=ON -DBUILD_SHARED_LIBS=ON`.
- Tested with FAISS 1.14.3. Bindings exist for Apple Silicon, Linux x86_64 and Windows x86_64 only.
- The FAISS libraries must also be found at run time, for example through `LD_LIBRARY_PATH`.
- A compiler cache may reuse an earlier build that did not find FAISS. If linking fails with `library 'faiss' not found`, retry with `RUSTC_WRAPPER=` set.
- On macOS, FAISS can crash next to other libraries that use OpenMP, such as PyTorch. Import `picovdb` first, or pass `faiss_threads=1`.

## Development

```shell
pip install maturin pytest
maturin develop --release   # build into the current virtualenv
pytest
cargo test
```

`crates/picovdb-core` holds storage and search, `crates/picovdb-py` the bindings, and `python/picovdb` the Python class.
