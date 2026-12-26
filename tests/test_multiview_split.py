import numpy as np
import pytest
pytest.importorskip("scipy")

from retrieval.multiview_split import grouped_splits


def _windows(n):
    rng = np.random.default_rng(13)
    return [("".join(row), "." * 31) for row in rng.choice(list("AUCG"), (n, 31))]


def _words(seq):
    return {seq[i:i + 20] for i in range(len(seq) - 19)}


def test_shared_shifted_and_transitive_sequences_stay_together():
    source = "CCAGAUUGGCAUCUUUACGAAGCCUAUCUAUAAGGGAUUCGCUCGUACUAUCG"
    rows = [(source[i:i + 31], "." * 31) for i in (0, 11, 22)]
    assert not _words(rows[0][0]) & _words(rows[2][0])
    rows += [(rows[0][0], "(" * 31)] + _windows(96)
    folds = grouped_splits(rows)
    assert folds == grouped_splits([(seq, ")" * 31) for seq, _ in rows])
    assert sorted(folds) == [1, 2, 3, 4, 5]
    assert sorted(i for split in folds.values() for i in split["test"]) == list(range(100))
    for split in folds.values():
        assert sorted(i for ids in split.values() for i in ids) == list(range(100))
        assert {k: len(ids) for k, ids in split.items()} == {"train": 70, "validation": 10, "test": 20}
        seen = set()
        for ids in split.values():
            assert ids == sorted(ids)
            assert len(set(range(4)) & set(ids)) in (0, 4)
            words = set().union(*(_words(rows[i][0]) for i in ids))
            assert seen.isdisjoint(words)
            seen.update(words)


def test_oversized_component_is_indivisible():
    rows = [("A" * 31, "." * 31)] * 30 + _windows(8)
    for split in grouped_splits(rows).values():
        assert all(split.values())
        assert any(set(range(30)) <= set(ids) for ids in split.values())


def test_insufficient_components():
    with pytest.raises(ValueError, match="five"):
        grouped_splits([("A" * 31, "." * 31)] * 20)
    with pytest.raises(ValueError, match="20"):
        grouped_splits([("A" * 19, "." * 19)])
