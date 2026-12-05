"""Independent hand-calculated checks of reverse ranking and library mixing."""
import numpy as np
import pytest

from retrieval.reverse_retrieval import evaluate
from retrieval.rnamigos_native import normalize_library


def test_reverse_uses_rna_columns_and_heldout_compound_ids():
    # Two RNA queries, twelve held-out compounds; positive IDs are global IDs.
    ids = list(range(20, 32))
    values = np.column_stack((-np.arange(12), np.arange(12)))
    rows = evaluate(values, ids, {0: {20, 25, 999}, 1: {31}, 2: {999}})
    assert [r['rna_id'] for r in rows] == [0, 1]
    first, second = rows
    assert first['positive_compounds'] == 2
    assert first['recall5'] == .5
    assert first['recall10'] == 1
    assert first['precision5'] == .2
    assert first['ef5'] == pytest.approx(1.2)
    assert first['mrr'] == second['mrr'] == 1
    assert second['recall1'] == 1
    assert 'recall20' not in first
    assert 'recall100' not in first


def test_ties_follow_sorted_global_compound_ids():
    rows = evaluate(np.zeros((12, 1)), list(range(20, 32)), {0: {25}})
    assert rows[0]['recall5'] == 0
    assert rows[0]['recall10'] == 1
    assert rows[0]['mrr'] == pytest.approx(1 / 6)
    with pytest.raises(ValueError, match='sorted distinct'):
        evaluate(np.zeros((2, 1)), [31, 20], {0: {20}})


def test_reject_invalid_or_empty_reverse_scores():
    with pytest.raises(ValueError, match='orientation'):
        evaluate(np.zeros((2, 12)), list(range(12)), {0: {1}})
    with pytest.raises(ValueError, match='orientation'):
        evaluate(np.full((2, 1), np.nan), [0, 1], {0: {1}})
    with pytest.raises(ValueError, match='No RNA queries'):
        evaluate(np.zeros((2, 1)), [0, 1], {0: {5}})


def test_native_mixture_normalizes_each_rna_over_ligand_library():
    values = np.array([[2., 30.], [4., 10.], [3., 20.]])
    np.testing.assert_array_equal(normalize_library(values), [[0, 1], [1, 0], [.5, .5]])
    np.testing.assert_array_equal(normalize_library(values[[0, 2]]), [[0, 1], [1, 0]])
    with pytest.raises(ValueError, match='Constant/nonfinite'):
        normalize_library(np.ones((4, 2)))
