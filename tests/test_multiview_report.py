import numpy as np
import pytest

pytest.importorskip("rdkit")
pytest.importorskip("sklearn")

from retrieval.multiview_report import candidates, public_hits, read_scores, strata
from retrieval.multiview_search import ranked_ids


def test_fixed_scores_and_directional_transforms():
    x = np.arange(12).reshape(3, 4)
    y = x[::-1].copy()
    combined = candidates(dict(boost=x, extended=y, c200=x, concat=x, w75=y))
    np.testing.assert_array_equal(combined["multiview"], (x+y)/2)
    np.testing.assert_allclose(combined["hybrid_forward"].mean(axis=1), 0, atol=1e-12)
    np.testing.assert_allclose(combined["hybrid_reverse"].mean(axis=0), 0, atol=1e-12)
    assert all(np.isfinite(s).all() for s in combined.values())


def test_input_order_and_global_id_tie_break(tmp_path):
    path = tmp_path / "scores.npz"
    s = np.array([[1., 2., 2.], [2., 1., 1.]])
    np.savez(path, test_ids=[5, 7], test_boost=s, validation_boost=-s)
    got = read_scores(path, "test", [5, 7], s.shape)
    assert list(got) == ["boost"]
    assert ranked_ids(got["boost"], [5, 7], [19, 32, 4], 5, 2) == [(1, 4, 2.), (2, 32, 2.)]
    with pytest.raises(AssertionError):
        read_scores(path, "test", [7, 5], s.shape)
    with pytest.raises(ValueError):
        ranked_ids(s, [5, 7], [19, 32, 4], 1, 2)


def test_exposure_and_strata_keep_original_candidates():
    truth = np.zeros((2, 101), bool)
    truth[0, [0, 1]] = True
    truth[1, 0] = True
    scores = np.tile(np.arange(101), (2, 1))
    seen = np.arange(101) > 0
    rows = list(public_hits(scores, truth, seen))
    assert [(r["positives"], r["hits"]) for r in rows] == [(1, 1), (2, 0)]
    assert strata("public", np.array([True, False]), scores, truth) == {"queries": 1, "recall": .5}
