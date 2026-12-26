import pytest

from picovdb.pico_vdb import _HAS_FAISS

from .test_task16_faiss_tunables import build, data, recall  # noqa: F401

pytestmark = pytest.mark.skipif(not _HAS_FAISS, reason="FAISS not available")


def test_hnsw_build_params_affect_index_quality(tmp_path, data):  # noqa: F811
    vecs, queries = data
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    (tmp_path / "c").mkdir()
    base = {"hnsw_m": 8, "hnsw_ef_construction": 8, "hnsw_ef_search_default": 40}
    poor = recall(build(tmp_path / "a", vecs, **base), queries)
    more_links = recall(build(tmp_path / "b", vecs, **{**base, "hnsw_m": 48}), queries)
    more_effort = recall(
        build(tmp_path / "c", vecs, **{**base, "hnsw_ef_construction": 300}), queries
    )
    assert more_links > poor + 0.05
    assert more_effort > poor + 0.05
