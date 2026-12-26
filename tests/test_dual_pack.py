"""Synthetic calibration, projection and independent tower export checks."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("rdkit")
pytest.importorskip("scipy")
pytest.importorskip("sklearn")

from retrieval.dual_landmarks import DualLandmarks, compound_basis, rna_basis
from retrieval.dual_pack import blend, calibrate, compress
from retrieval.dual_portable import Encoder, separate_heads
from retrieval.dual_refine import ContextDual


TRAIN = [0, 2, 3, 5]
SEEN = np.arange(17) % 3 != 0


def _pairs():
    rng = np.random.default_rng(23)
    return [(rng.normal(size=(6, d)).astype("f"), rng.normal(size=(17, d)).astype("f"))
            for d in (3, 5, 2)]


def _scores(c, r):
    # Reference calibration in score space, independent of tower scaling.
    s = c.astype(float) @ r.astype(float).T
    s -= s[:, SEEN].mean(1, keepdims=True)
    return s / np.sqrt(np.mean(s[TRAIN][:, SEEN] ** 2))


@pytest.mark.parametrize("weight", [0., .3, 1.])
def test_blend_equals_calibrated_validation_scores(weight):
    a, b = _pairs()[:2]
    c, r = blend([a, b], TRAIN, SEEN, weight)
    expected = (1 - weight) * _scores(*a) + weight * _scores(*b)
    np.testing.assert_allclose(c @ r.T, expected, atol=2e-6)


def test_calibration_rejects_constant_training_scores():
    c, r = _pairs()[0]
    r[SEEN] = 1.
    with pytest.raises(ValueError, match="Degenerate"):
        calibrate((c, r), TRAIN, SEEN)


def test_projection_uses_only_training_rows_and_seen_rnas():
    pairs = _pairs()
    full, compact, transform, offset = compress(pairs, TRAIN, SEEN, dim=4)
    c, r = full
    expected = np.mean([_scores(*pair) for pair in pairs], axis=0)
    np.testing.assert_allclose(c @ r.T, expected, atol=2e-6)
    # Compare scores to an exact truncated SVD, insensitive to sign choices.
    basis = np.linalg.svd(r[SEEN].astype(float), full_matrices=False)[2][:4].T
    np.testing.assert_allclose(compact[0] @ compact[1].T, (c @ basis) @ (r @ basis).T,
                               atol=1e-5)
    for c, r in pairs:
        c[[1, 4]] *= 1000.
        r[~SEEN] -= 1000.
    _, _, altered, bias = compress(pairs, TRAIN, SEEN, dim=4)
    np.testing.assert_allclose(altered, transform)
    np.testing.assert_allclose(bias, offset)


def test_standalone_export_reproduces_three_seed_archives(tmp_path):
    torch.manual_seed(17)
    smiles = ["CCO", "CCN", "c1ccccc1", "O"]
    rnas = [(base * 31, "." * 31) for base in "AUCG"] + [("AUCG" * 7 + "AUC", "." * 31)]
    centres = smiles[:3]
    bags = [rnas[:2], [rnas[1]], rnas[2:4]]
    x = torch.from_numpy(compound_basis(smiles, centres))
    z = torch.from_numpy(rna_basis(rnas, bags))
    checkpoints, pairs = [], []
    for arch, factory, cfg in [("landmarks", DualLandmarks, {"context": False}),
                               ("refine", ContextDual, {"smooth": True}),
                               ("refine", ContextDual, {"smooth": False})]:
        models = [factory(**cfg).eval() for _ in range(3)]
        checkpoints.append((arch, dict(config=cfg, chem_centres=centres, rna_centres=bags,
                                       states=[m.state_dict() for m in models])))
        with torch.no_grad():
            # Training archives concatenate three seeds and scale both towers.
            c = torch.cat([m.chem(x) for m in models], 1) / 3**.5
            r = torch.cat([m.rna(z) for m in models], 1) / 3**.5
        pairs.append((c.numpy(), r.numpy()))
    seen = np.array([True, True, True, True, False])
    _, compact, transform, offset = compress(pairs, [0, 1, 2], seen, dim=3)
    separate_heads(checkpoints, transform / 3**.5, offset, tmp_path)
    for side, records, expected in zip(("chem", "rna"), (smiles, rnas), compact):
        encoder = Encoder(tmp_path / f"{side}.pt")
        np.testing.assert_allclose(encoder(records), expected, atol=2e-5)
        np.testing.assert_allclose(encoder(records[-1:]), expected[-1:], atol=2e-5)
