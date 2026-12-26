# Picovdb Performance Test Bench

Install picovdb first: `pip install picovdb`, or `maturin develop --release` for a local build.

## Files

1. upserts.py
   * `python upserts.py`
   * a 100k vector database will be created
   * This takes a second or two, or minutes when built with FAISS.
2. queries.py
   * `python queries`
   * will do 100 single queries.
3. batch_queries.py
   * `python batch_queries`
   * will do 20 batch (size 50) queries.
3. st_embedding.py
   * `python st_embedding.py`
   * use Huggingface embedding with sentence-transformer
   * Store and query text from 'A Christmas Carol'
4. numpy_query_profiler.py
   * `python bench/numpy_query_profiler.py --db_sizes "10000,100000,250000"`
   * profile query speed across query shapes, filters, backend choices, and batch sizes
   * query scenarios include exact baseline, dict equality filters, dict `$in` filters, callable filters at roughly 50%, 10%, and 1% selectivity, ID-restricted queries, `better_than`, and batch queries
   * backend modes include exact search (`numpy`) and, when built with FAISS, FAISS clean/auto/dirty index scenarios
   * optional flags:
     - `--memmap` includes a saved and reloaded memmap-backed store
     - `--delete_heavy` deletes 20% of rows before measuring queries
     - `--csv out_summary.csv --json out_summary.json` exports detailed rows with selected backend, candidate count, result count, and latency percentiles
   * examples:
     - `python bench/numpy_query_profiler.py --db_sizes 10000,30000 --num_queries 5 --dim 256 --batch_sizes 1,8,32 --top_k 10 --csv out_summary.csv --json out_summary.json`
     - `python bench/numpy_query_profiler.py --db_sizes 50000 --dim 384 --num_queries 20 --memmap --delete_heavy`
