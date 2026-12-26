"""Raw-input landmark transforms agree with the independent training bases."""
import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("rdkit")
pytest.importorskip("scipy")

from retrieval import dual_fast
from retrieval.dual_landmarks import compound_basis, rna_basis


def test_compound_basis_singletons_ties_chirality_and_empty_paths(monkeypatch):
    centres = ["[Na+]", "CCO", "[K+]", "N[C@H](C)O", "CCO", "C.C", "c1ccccc1"]
    queries = ["[Na+]", "C.C", "N[C@@H](C)O", "CCN", "CCO", "CCN"]
    expected = compound_basis(queries, centres)
    encode = dual_fast.FastCompoundBasis(iter(centres))
    original = dual_fast.Chem.MolFromSmiles
    calls = []

    def counted(s):
        calls.append(s)
        return original(s)

    monkeypatch.setattr(dual_fast.Chem, "MolFromSmiles", counted)
    actual = encode(iter(queries))
    assert calls == queries
    assert actual.dtype == np.float32 and actual.shape == (len(queries), len(centres), 5)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(actual[:, 1], actual[:, 4])
    np.testing.assert_array_equal(actual[0, 0], np.ones(5))
    for i, q in enumerate(queries):
        np.testing.assert_array_equal(encode([q]), expected[i:i + 1])


def test_rna_basis_singletons_ties_bag_multiplicity_and_blocks(monkeypatch):
    a = ("A" * 31, "." * 31)
    b = ("A" * 31, "(" * 15 + "." + ")" * 15)
    c = ("AUCG" * 7 + "AUC", "))" + "." * 28 + "(")
    d = ("UCG" * 10 + "A", "." * 31)
    bags = [[b, a, b], [c], [c], [a, b]]
    queries = [b, d, a, c, d]
    expected = rna_basis(queries, bags)
    encode = dual_fast.FastRNABasis(bags)
    original = dual_fast.rna_features
    blocks = []

    def counted(rows):
        blocks.append(len(rows))
        return original(rows)

    monkeypatch.setattr(dual_fast, "rna_features", counted)
    actual = encode(iter(queries), block_size=2)
    assert blocks == [2, 2, 1]
    assert actual.dtype == np.float32 and actual.shape == (len(queries), len(bags), 12)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(actual[:, 1], actual[:, 2])
    assert actual[0, 0, 6] > actual[0, 3, 6]
    for i, q in enumerate(queries):
        np.testing.assert_array_equal(encode([q]), expected[i:i + 1])


def test_reject_invalid_inputs():
    pair = ("A" * 31, "." * 31)
    with pytest.raises(ValueError, match="Empty"):
        dual_fast.FastCompoundBasis([])
    with pytest.raises(ValueError, match="SMILES"):
        dual_fast.FastCompoundBasis([""])
    chem = dual_fast.FastCompoundBasis(["CCN"])
    with pytest.raises(ValueError, match="SMILES"):
        chem([""])
    with pytest.raises(ValueError, match="Empty"):
        chem([])
    for bags in ([], [[]], [[pair], []]):
        with pytest.raises(ValueError, match="Empty"):
            dual_fast.FastRNABasis(bags)
    rna = dual_fast.FastRNABasis([[pair]])
    with pytest.raises(ValueError, match="block"):
        rna([pair], block_size=0)
    with pytest.raises(ValueError, match="Empty"):
        rna([])
    with pytest.raises(ValueError, match="31 nt"):
        rna([("A", ".")])
