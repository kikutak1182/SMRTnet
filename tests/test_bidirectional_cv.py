"""Check split boundaries, loss direction and metrics without any model assets."""
import numpy as np
import pytest
import torch

from retrieval.bidirectional_cv import cold_splits, objective, split_indices, validation_score
from retrieval.bidirectional_report import rank_metrics, summarize
from retrieval.losses import masked_per_positive_info_nce
from retrieval.reverse_retrieval import evaluate


def test_group_split_keeps_structure_variants_together():
    rnas = [(f"seq{i}", struct) for i in range(30) for struct in ("...", "(.)")]
    folds = cold_splits(rnas)
    assert folds == cold_splits(rnas)
    assert sorted(rid for f in folds.values() for rid in f["test"]) == list(range(60))
    matrix = np.zeros((9, len(rnas)), bool)
    for split in folds.values():
        train, valid, test = [{rnas[r][0] for r in part} for part in split.values()]
        assert train and valid and test
        assert not (train & test or valid & test or train & valid)
        cids, rids = split_indices("cold_rna", split, "train", matrix)
        assert cids.tolist() == list(range(9))
        assert rids.tolist() == split["train"]
    cids, rids = split_indices("public", {"test": [1, 3]}, "test", matrix)
    assert cids.tolist() == [1, 3]
    assert len(rids) == len(rnas)


def test_loss_directions_exclude_other_positives_and_empty_rows():
    s = torch.tensor([[1., 2., 3., -1.], [2., 0., 1., 3.], [1., 1., 1., 1.]], requires_grad=True)
    pos = torch.tensor([[1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 0, 0]], dtype=torch.bool)
    f = masked_per_positive_info_nce(s, pos, ~pos)
    r = masked_per_positive_info_nce(s.T, pos.T, ~pos.T)
    assert not torch.allclose(f, r)
    torch.testing.assert_close(objective(s, pos, 0), f)
    torch.testing.assert_close(objective(s, pos, 1), r)
    total = objective(s, pos, .25)
    torch.testing.assert_close(total, .75 * f + .25 * r)
    total.backward()
    assert torch.isfinite(s.grad).all()
    assert s.grad[2, 3] == 0
    assert s.grad[1, 1] < 0
    with pytest.raises(ValueError):
        objective(s, pos, 2)


def test_reverse_metrics_match_existing_evaluator_ties_and_empty_columns():
    scores = np.array([[1., i, 0.] for i in range(21)])
    relevant = {0: {0, 4, 6}, 1: {10, 20}}
    truth = np.array([[i in relevant.get(j, set()) for j in range(3)] for i in range(21)])
    ref = evaluate(scores, list(range(21)), relevant)
    got = rank_metrics(scores.T, truth.T, (1, 5, 10, 20))
    for key in ref[0]:
        if key.startswith(("precision", "recall", "hit", "mrr", "ef")):
            assert got[key] == pytest.approx(np.mean([row[key] for row in ref]))
    assert float(validation_score(torch.tensor(scores), torch.tensor(truth))) == pytest.approx(got["recall5"])
    assert got["map"] == pytest.approx(((1+2/5+3/7)/3 + (1+2/11)/2)/2)
    assert got["micro_recall5"] == pytest.approx(3/5)


def test_summary_uses_sample_sd_and_does_not_ignore_missing_folds():
    rows = [dict(protocol="cold_rna", method="w50", fold=f, rna_recall5=f/10) for f in range(1, 6)]
    row = summarize(rows)[0]
    assert row["mean"] == pytest.approx(.3)
    assert row["fold_sd"] == pytest.approx(np.sqrt(.025))
    with pytest.raises(ValueError):
        summarize(rows[:-1])


def test_exact_reassignment_equals_brute_force_permutations():
    import itertools
    from retrieval.bidirectional_diagnostics import permutation_control
    s = np.array([[3, 2, 1], [0, 3, 1], [2, 4, 5]])
    truth = np.array([[1, 0, 1], [0, 1, 0], [0, 1, 0]], bool)
    result = permutation_control(s, truth, ks=(2,))
    values = [rank_metrics(s[list(p)], truth, (2,))["recall2"]
              for p in itertools.permutations(range(3))]
    assert result["permuted_recall2"] == pytest.approx(np.mean(values))
