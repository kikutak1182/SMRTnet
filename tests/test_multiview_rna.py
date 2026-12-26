"""Sparse feature tests on synthetic windows, independent of the catalogue."""

import numpy as np
import pytest
pytest.importorskip("scipy")
from scipy import sparse

from retrieval.multiview_rna import rna_features


def test_fixed_vocabulary_independent_of_batch_and_order():
    rows = [("A" * 31, "." * 31), ("CAG" * 10 + "G", ")" * 15 + "." + "(" * 15)]
    batch = rna_features(rows)
    single = rna_features(rows[1:])
    assert set(batch) == {"seq_pos", "seq_kmer", "struct_kmer", "joint_pos", "joint_kmer", "center"}
    for name, view in batch.items():
        assert sparse.isspmatrix_csr(view) and view.has_canonical_format
        assert view.dtype == np.float32 and (view.data >= 0).all()
        assert (single[name] != view[1]).nnz == 0
        np.testing.assert_allclose(view.multiply(view).sum(axis=1), 1, atol=1e-6)


def test_directional_structure_and_shift_invariance():
    seq = "AUCG" * 7 + "AUC"
    rows = [(seq, "(" * 31), (seq, ")" * 31), (seq[1:] + "G", "(" * 31)]
    scores = {k: (x[0] @ x.T).toarray()[0] for k, x in rna_features(rows).items()}
    assert scores["seq_pos"][1] == pytest.approx(1)
    assert scores["struct_kmer"][2] == pytest.approx(1)
    for name in ("struct_kmer", "joint_kmer", "joint_pos", "center"):
        assert scores[name][1] == 0
    for prefix in ("seq", "joint"):
        assert scores[prefix + "_kmer"][2] > .99
        assert scores[prefix + "_pos"][2] == 0


def test_center_emphasizes_local_changes():
    rows = [("A" * 31, "." * 31), ("G" + "A" * 30, "." * 31),
            ("A" * 15 + "G" + "A" * 15, "." * 31)]
    center = rna_features(rows)["center"]
    scores = (center[0] @ center.T).toarray()[0]
    assert scores[1] > scores[2]


@pytest.mark.parametrize("rows", [
    [], [("A" * 30, "." * 31)], [("A" * 31, "." * 32)],
    [("N" * 31, "." * 31)], [("A" * 31, "[" * 31)],
])
def test_invalid_input(rows):
    with pytest.raises(ValueError):
        rna_features(rows)
