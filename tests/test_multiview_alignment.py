"""Independent checks of shifted sequence and structure comparisons."""
import numpy as np
import pytest
pytest.importorskip("scipy")

from retrieval.multiview_alignment import alignment_kernels


def _direct_overlap(left, right):
    sizes = [k for k in range(1, 32) if left[-k:] == right[:k] or right[-k:] == left[:k]]
    return max(sizes, default=0) / 31


def _direct_shift(a, b):
    left, right = ([seq[i:i + 5] for i in range(27)] for seq in (a, b))
    scores = []
    for x, y in ((left, right), (right, left)):
        for offset in range(27):
            score = 0.
            for j, word in enumerate(x[offset:]):
                if y[j] == word:
                    score += 1
                elif word in y[max(0, j - 1):j + 2]:
                    score += .5
            scores.append(score / 27)
    return max(scores)


def test_against_direct_alignment_with_cropping_mismatches_and_repeats():
    seq = "CCAGAUUGGCAUCUUUACGAAGCCUAUCUAU"
    rows = [(seq, "." * 31), (seq[3:] + "AGC", "." * 31),
            (seq, ")" * 31), (seq[:18] + "U" + seq[18:-1], "." * 31),
            ("A" * 31, "(" * 31), ("A" * 30 + "G", "(" * 31)]
    matrices = alignment_kernels(rows)
    for x in matrices.values():
        assert x.shape == (6, 6) and x.dtype == np.float32
        np.testing.assert_array_equal(x, x.T)
        np.testing.assert_array_equal(x.diagonal(), 1)
        assert np.all((0 <= x) & (x <= 1))
    for i, (a, s) in enumerate(rows):
        for j, (b, t) in enumerate(rows):
            assert matrices["seq_overlap"][i, j] == pytest.approx(_direct_overlap(a, b))
            assert matrices["joint_overlap"][i, j] == pytest.approx(
                _direct_overlap(list(zip(a, s)), list(zip(b, t))))
            assert matrices["shift_match"][i, j] == pytest.approx(_direct_shift(a, b))
    assert matrices["seq_overlap"][0, 1] == pytest.approx(28 / 31)
    assert matrices["joint_overlap"][0, 2] == 0
    assert matrices["shift_match"][0, 3] > .6


@pytest.mark.parametrize("rows", [
    [], [("A" * 30, "." * 31)], [("A" * 31, "." * 32)],
    [("N" * 31, "." * 31)], [("A" * 31, "[" * 31)],
])
def test_invalid_inputs(rows):
    with pytest.raises(ValueError):
        alignment_kernels(rows)
