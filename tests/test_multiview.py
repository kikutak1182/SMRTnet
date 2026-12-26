"""Synthetic tests for leakage boundaries, neighborhood statistics and inference."""

import numpy as np
import pytest

pytest.importorskip("sklearn")
from scipy import sparse
from threadpoolctl import threadpool_limits

from retrieval import multiview as mv


def test_inner_splits_hold_out_every_group_exactly_once():
    groups = np.array(list("ababcaedefbghh"))
    folds = list(mv.inner_splits(groups, seed=31))
    repeated = list(mv.inner_splits(groups, seed=31))
    assert len(folds) == 5
    for (ref, query), (ref2, query2) in zip(folds, repeated):
        assert set(groups[ref]).isdisjoint(groups[query])
        np.testing.assert_array_equal(np.sort(np.r_[ref, query]), np.arange(len(groups)))
        np.testing.assert_array_equal(ref, ref2)
        np.testing.assert_array_equal(query, query2)
    np.testing.assert_array_equal(np.sort(np.concatenate([q for _, q in folds])), np.arange(len(groups)))
    with pytest.raises(ValueError, match="groups"):
        list(mv.inner_splits(["a", "a", "b"], seed=31))


def test_graph_excludes_self_across_blocks_and_breaks_ties_by_id():
    # More than one block for both sparse multiplication and nearest-neighbor search.
    x = np.tile([[1., 0.], [0., 1.]], (257, 1))
    k = mv.cosine_views({"id": sparse.csr_matrix(x)})["id"]
    np.testing.assert_array_equal(k, x @ x.T)
    graph = mv.neighbors(k, k=2)
    assert not graph.diagonal().any()
    np.testing.assert_array_equal(graph[0].indices, [2, 4])
    np.testing.assert_array_equal(graph[513].indices, [1, 3])
    np.testing.assert_array_equal(k, x @ x.T)
    small = mv.neighbors(np.array([[1., .5], [.5, 1.]]))
    np.testing.assert_array_equal(small.toarray(), [[0., 1/16], [1/16, 0.]])


def test_votes_discounts_and_graph_transfer_with_missing_evidence():
    # Reference 0 has two labels, reference 2 has one. Candidate 3 has no positives.
    positive = np.array([[1, 0, 1, 0], [0, 1, 1, 0], [1, 0, 0, 0]], bool)
    views = {"a": np.array([[.75, 1, 0], [0, 0, 0]], np.float32),
             "b": np.array([[.25, 1, .5], [0, 0, 0]], np.float32)}
    graph = mv.neighbors(np.array([[1, 0, 0, .5], [0, 1, 1, 0],
                                   [0, 1, 1, 0], [.5, 0, 0, 1.]]), k=1)
    columns, scores = mv.neighborhood_features(views, {"g": graph}, positive)
    assert all(np.isfinite(v).all() for v in [*columns.values(), *scores.values()])
    np.testing.assert_array_equal(columns["frequency"], [2, 1, 2, 0])
    np.testing.assert_allclose(columns["discount"], [1.5, .5, 1, 0])
    np.testing.assert_allclose(columns["mean_max"][0], [.5, 1, 1, 0])
    # Raise the mean similarity to the fourth power before aggregating neighbors.
    votes = np.array([.5**4 + .25**4, 1, 1 + .5**4, 0])
    np.testing.assert_allclose(columns["mean_vote"][0], votes)
    np.testing.assert_allclose(columns["mean_share"][0], votes / votes.sum())
    np.testing.assert_allclose(columns["weighted1"][0], [.5, .5, .75, 0])
    np.testing.assert_allclose(columns["fraction1"][0], np.array([.75, 1, 1.5, 0]) / 1.75)
    np.testing.assert_allclose(columns["nearest_rank"][0], [.5, 1, 1, 0])
    np.testing.assert_allclose(columns["graph_g_mean_max"][0], [0, 1, 1, .5/16])
    np.testing.assert_allclose(columns["graph_g_average"][0], [0, 1, 1, .5])
    for key in ("mean_share", "mean_relative", "nearest_rank", "graph_g_average"):
        assert not columns[key][1].any()
    assert scores["mean"][1, 0] > scores["mean"][1, 1] > scores["mean"][1, 3]


def test_cross_fit_and_prediction_are_reproducible_and_block_independent(monkeypatch):
    rng = np.random.default_rng(33)
    groups = np.repeat(np.arange(36), 2)
    x = rng.random((36, 8), dtype=np.float32)[groups]
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    kernels = {"x": x @ x.T}
    ref = rng.permutation(64)
    query = np.arange(71, 63, -1)
    positive = np.eye(16, dtype=bool)[groups[ref] % 16]
    graphs = {"ring": mv.neighbors(np.full((16, 16), .5), k=3)}

    # Variants in a group have identical vectors. Such edges must never enter
    # the cross-fitted feature matrix or the reference-to-query matrix.
    original = mv.neighborhood_features

    def check_boundary(views, graphs, positive):
        assert views["x"].max() < .99999
        return original(views, graphs, positive)

    monkeypatch.setattr(mv, "neighborhood_features", check_boundary)
    with threadpool_limits(limits=1):
        predictions = []
        for block in (1, 5):
            fitted = [mv.fit_ranker(kernels, graphs, ref, positive, groups[ref], seed=17)]
            predictions.append(mv.predict(kernels, graphs, ref, query, positive, fitted, block))
    assert "boost" in predictions[0]
    for name, scores in predictions[0].items():
        assert scores.shape == (len(query), positive.shape[1])
        assert np.isfinite(scores).all()
        np.testing.assert_allclose(scores, predictions[1][name], atol=1e-6)
    with pytest.raises(ValueError, match="overlap"):
        mv.predict(kernels, graphs, ref, np.r_[query, ref[0]], positive, fitted)
    with pytest.raises(ValueError, match="feature order"):
        mv.predict(kernels, graphs, ref, query, positive, [(fitted[0][0], ())])
    with pytest.raises(ValueError, match="in-range"):
        mv.predict(kernels, graphs, ref, [-1], positive, fitted)
