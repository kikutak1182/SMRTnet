import numpy as np
import pytest

pytest.importorskip("rdkit")
from retrieval.multiview_compound import compound_kernels


def test_compound_views_preserve_ids_and_are_independent_of_catalogue():
    smiles = ["CCO", "OCC", "CCN", "C", "C"]
    views = compound_kernels(smiles)
    larger = compound_kernels(["c1ccccc1", *smiles])
    assert set(views) == {"morgan", "feature_morgan", "atom_pair", "path", "physchem"}
    for name, k in views.items():
        assert k.dtype == np.float32 and k.shape == (5, 5)
        assert np.all((k >= 0) & (k <= 1))
        np.testing.assert_array_equal(k, k.T)
        np.testing.assert_array_equal(k.diagonal(), np.ones(5))
        np.testing.assert_array_equal(k, larger[name][1:, 1:])
        assert k[0, 1] == k[3, 4] == 1
        assert k[0, 2] < 1


def test_compound_views_include_chirality_and_repeated_environments():
    views = compound_kernels(["F[C@H](Cl)Br", "F[C@@H](Cl)Br", "CCCCCCCC", "CCCCCCCCC"])
    assert views["morgan"][0, 1] < 1
    # Long alkanes have the same distinct radius-2 environments with different counts.
    assert 0 < views["morgan"][2, 3] < 1


@pytest.mark.parametrize("bad", [[], ["CCO", ""], ["CCO", "C("]])
def test_compound_views_reject_missing_or_invalid_input(bad):
    with pytest.raises(ValueError):
        compound_kernels(bad)
