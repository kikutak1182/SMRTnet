"""Exact retrieval contracts on synthetic embeddings."""
import json

import numpy as np
import pytest

from retrieval import dual_index as di


@pytest.fixture(params=["numpy", "faiss"])
def backend(request):
    if request.param == "faiss" and di.faiss is None:
        pytest.skip("FAISS not installed")
    return request.param


def test_index_round_trip_external_ids_and_boundary_ties(backend, tmp_path):
    # The two smallest IDs among the four identical top scores come last.
    embeddings = np.array([[2, 3], [2, -2], [1, 5], [2, 1], [2, 0]], dtype=float)
    index = di.IPIndex(embeddings, [90, 80, 2, 30, 10], backend)
    index.save(tmp_path)
    restored = di.IPIndex.load(tmp_path)
    q = np.array([[3, 0], [0, 1], [0, 0]], dtype=float)
    for obj in (index, restored):
        scores, ids = obj.search(q, 2)
        np.testing.assert_array_equal(ids, [[10, 30], [2, 90], [2, 10]])
        np.testing.assert_array_equal(scores, [[6, 6], [5, 3], [0, 0]])
        assert obj.verify(q, 2)["cutoff_ties"] == 2
        assert obj.verify(q, len(embeddings))["identical_order"]
    if backend == "faiss":
        raw = di.faiss.read_index(str(tmp_path / "index.faiss"))
        assert raw.metric_type == di.faiss.METRIC_INNER_PRODUCT
    np.save(tmp_path / "ids.npy", np.arange(5))
    with pytest.raises(ValueError, match="checksum"):
        di.IPIndex.load(tmp_path)


def test_index_report_against_dense_dots(backend, tmp_path):
    rng = np.random.default_rng(51)
    vectors = rng.standard_normal((256, 32)).astype(np.float32)
    queries = rng.standard_normal((23, 32)).astype(np.float32)
    report = di.index_report(vectors, queries, 10, tmp_path, backend=backend, repeats=2)
    json.dumps(report, allow_nan=False)
    assert report["backend"] == backend
    assert report["identical_topk"] and report["overlap_at_k"] == 1
    assert report["max_abs_score_error"] < 1e-5
    assert report["single_query_ms"] > 0 and report["batch_queries_per_second"] > 0
    scores, ids = di.IPIndex.load(tmp_path).search(queries, 10)
    reference = queries @ vectors.T
    np.testing.assert_array_equal(ids, np.argsort(-reference, axis=1)[:, :10])
    np.testing.assert_allclose(scores, np.take_along_axis(reference, ids, 1), atol=1e-5)


def test_invalid_index_or_queries(backend):
    for ids in ([2, 2], [-1, 2], [1, 2.5], [[1], [2]], [1]):
        with pytest.raises(ValueError, match="ID"):
            di.IPIndex(np.eye(2), ids, backend)
    with pytest.raises(ValueError, match="finite"):
        di.IPIndex([[np.inf, np.nan]], backend=backend)
    index = di.IPIndex(np.eye(2), backend=backend)
    for q in ([[1.0]], [1.0], [], [[1, np.nan]]):
        with pytest.raises(ValueError):
            index.search(q, 1)
    for k in (0, True, 3, 1.5):
        with pytest.raises(ValueError, match="k must"):
            index.search(np.eye(2), k)


def test_without_faiss(monkeypatch):
    monkeypatch.setattr(di, "faiss", None)
    assert di.IPIndex(np.eye(3)).backend == "numpy"
    with pytest.raises(ImportError):
        di.IPIndex(np.eye(3), backend="faiss")
