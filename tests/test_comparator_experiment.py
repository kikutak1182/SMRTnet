import numpy as np
import pytest

from retrieval.comparator_experiment import metrics, job_required


def test_fixed_ties_and_metric_denominators():
    # All scores tie. Ascending catalogue IDs must place the 0th positive in
    # top 10 and the 10th positive outside it, without treating unlabelled as TN.
    data = dict(rnas=list(range(600)), positive={7: {0, 10}})
    result, rows = metrics(np.zeros((1, 600)), [7], data)
    assert result["recall10"] == 0.5
    assert result["precision10"] == 0.1
    assert result["hit10"] == 1
    assert result["recall100"] == 1
    assert result["precision100"] == 0.02
    assert result["mrr500"] == 1
    assert result["ef100"] == 6
    assert rows[0]["positives"] == 2


def test_macro_and_micro_are_distinct():
    scores = np.tile(-np.arange(600, dtype=float), (2, 1))
    data = dict(rnas=list(range(600)), positive={0: {0}, 1: {0, *range(100, 109)}})
    result, _ = metrics(scores, [0, 1], data)
    assert result["recall100"] == pytest.approx(0.55)
    assert result["micro_recall100"] == pytest.approx(2 / 11)


def test_reject_nonfinite_and_incomplete_candidates():
    data = dict(rnas=list(range(600)), positive={0: {1}})
    with pytest.raises(ValueError):
        metrics(np.full((1, 600), np.nan), [0], data)
    with pytest.raises(ValueError):
        metrics(np.zeros((1, 599)), [0], data)


def test_reject_model_work_on_login_node(monkeypatch):
    monkeypatch.delenv("JOB_ID", raising=False)
    with pytest.raises(RuntimeError, match="qsub"):
        job_required()
