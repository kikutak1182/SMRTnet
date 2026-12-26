"""Synthetic checks of episodic masking, gradient flow and standalone inference."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("rdkit")
pytest.importorskip("scipy")

from retrieval import dual_landmark_cv as cv
from retrieval import dual_landmarks as dual


SMILES = ["CCO", "N", "c1ccccc1"]
RNAS = [("AUCG" * 7 + "AUC", "." * 31), ("G" * 31, "(" * 31),
        ("AUCG" * 7 + "AUC", "()" * 15 + "."), ("U" * 31, ")" * 31)]
BAGS = [[RNAS[1]], RNAS[:3], [RNAS[2], RNAS[3]]]


def test_basis_pooling_order_and_singletons():
    x = dual.compound_basis(["O", "CC", "N"], SMILES)
    assert x.shape == (3, len(SMILES), 5)
    for i, value in enumerate(["O", "CC", "N"]):
        np.testing.assert_allclose(x[i:i+1], dual.compound_basis([value], SMILES))
    z = dual.rna_basis(RNAS, BAGS, block_size=3)
    assert z.shape == (len(RNAS), len(SMILES), 12)
    np.testing.assert_allclose(z, dual.rna_basis(RNAS, BAGS, block_size=1))
    features = dual.rna_features(RNAS)
    for k, name in enumerate(("seq_pos", "joint_pos", "seq_kmer", "joint_kmer",
                              "struct_kmer", "center")):
        f = features[name]
        sim = (f @ f.T).toarray().clip(0, 1)
        for i, bag in enumerate(BAGS):
            pooled = sim[:, [RNAS.index(row) for row in bag]]
            np.testing.assert_allclose(z[:, i, k], pooled.max(1), atol=1e-6)
            np.testing.assert_allclose(z[:, i, k+6], np.log1p(8*(pooled**8).sum(1))/3,
                                       atol=1e-6)
    with pytest.raises(ValueError):
        dual.rna_basis(RNAS, [BAGS[0], []])
    with pytest.raises(ValueError):
        dual.compound_basis(SMILES, [])


def _enumerated_loss(logits, positive):
    """Evaluate each positive's denominator explicitly, including only itself and contrasts."""
    query_means = []
    for row, mask in zip(logits, positive):
        if mask.any():
            terms = []
            for pos in row[mask]:
                terms.append(torch.logsumexp(torch.cat([pos[None], row[~mask]]), 0) - pos)
            query_means.append(torch.stack(terms).mean())
    return torch.stack(query_means).mean()


@pytest.mark.parametrize("reverse", [0., .35, 1.])
def test_infonce_value_and_gradient(reverse):
    # A multi-positive row, a multi-positive column, and an empty row and column.
    mask = torch.tensor([[1, 1, 0, 0], [0, 0, 1, 0], [1, 0, 0, 0], [0, 0, 0, 0]],
                        dtype=torch.bool)
    logits = torch.linspace(-7., 8., 16, dtype=torch.float64).reshape(4, 4).requires_grad_()
    actual = dual.contrastive(logits, mask, reverse)
    expected = ((1-reverse) * _enumerated_loss(logits, mask)
                + reverse * _enumerated_loss(logits.T, mask.T))
    torch.testing.assert_close(actual, expected)
    (g,) = torch.autograd.grad(actual, logits)
    (ref,) = torch.autograd.grad(expected, logits)
    assert torch.isfinite(g).all()
    torch.testing.assert_close(g, ref)


@pytest.mark.parametrize("restricted", [False, True])
def test_fit_never_exposes_query_centres(monkeypatch, restricted):
    """Tag both axes to inspect the actual minibatches passed by fit()."""
    monkeypatch.setattr(cv, "STEPS", 5)
    monkeypatch.setattr(cv, "INTERVAL", 1)
    n, candidates = 15, 151
    rng = torch.Generator().manual_seed(1234)
    c = torch.rand(n, n, 5, generator=rng)
    r = torch.rand(candidates, n, 12, generator=rng)
    centre = torch.arange(1, n+1) / n
    c[:, :, 0] = centre[:, None]
    c[:, :, 1] = centre
    r[:, :, 0] = torch.arange(1, candidates+1)[:, None] / candidates
    r[:, :, 1] = centre
    # A query's own chemical landmark would immediately contaminate its input.
    c[torch.arange(n), torch.arange(n), 2:] = torch.nan
    y = torch.eye(n, candidates, dtype=torch.bool)
    y[:, n] = True
    seen, batches = [], []

    class CheckedModel(dual.DualLandmarks):
        def forward(self, x, z):
            q = (x[:, 0, 0]*n).round().long()-1
            ids = (z[:, 0, 0]*candidates).round().long()-1
            keep = sorted(set(range(n)) - set(q.tolist()))
            torch.testing.assert_close(x, c[q][:, keep])
            torch.testing.assert_close(z, r[ids][:, keep])
            assert torch.isfinite(x).all()
            assert set(y[q].any(0).nonzero().flatten().tolist()) <= set(ids.tolist())
            if restricted:
                assert y[:, ids].any(0).all()
            seen.extend(q.tolist())
            batches.append(y[q][:, ids])
            return super().forward(x, z)

    def checked_loss(scores, labels, reverse):
        torch.testing.assert_close(labels, batches[-1])
        return dual.contrastive(scores, labels, reverse)

    monkeypatch.setattr(cv, "DualLandmarks", CheckedModel)
    monkeypatch.setattr(cv, "contrastive", checked_loss)
    valid_c = torch.rand(2, n, 5, generator=rng)
    valid_y = torch.eye(2, candidates, dtype=torch.bool)
    model, state, log = cv.fit(c, r, y, valid_c, valid_y, 42, {"train_only": restricted})
    assert sorted(seen) == list(range(n))
    assert len(batches) == 5
    assert log["step"] == max(log["history"], key=lambda a: a[2])[0]
    for key, param in model.state_dict().items():
        torch.testing.assert_close(param, state[key])


@pytest.mark.parametrize("cfg", [{"context": False}, {"position_only": True}, {"heads": 2}])
def test_towers_train_and_use_consistent_landmark_coordinates(cfg):
    torch.manual_seed(42)
    model = dual.DualLandmarks(**cfg)
    c, r = torch.rand(3, 7, 5), torch.rand(4, 7, 12)
    logits = model(c, r)
    permutation = [4, 1, 6, 3, 0, 2, 5]
    torch.testing.assert_close(logits, model(c[:, permutation], r[:, permutation]))
    if cfg.get("position_only"):
        altered = r.clone()
        altered[:, :, [2, 3, 4, 5, 8, 9, 10, 11]] = 0
        torch.testing.assert_close(model.rna(r), model.rna(altered))
    dual.contrastive(logits, torch.eye(3, 4, dtype=torch.bool), reverse=.35).backward()
    for tower in [model.chem, model.rna]:
        for param in tower.parameters():
            assert torch.isfinite(param.grad).all()
            # A shared shift of every centre logit cancels in the softmax.
            if param is not model.chem.local[-1].bias:
                assert param.grad.abs().sum() > 0
    assert torch.isfinite(model.log_scale.grad) and model.log_scale.grad.abs() > 0


def test_standalone_checkpoint_and_mean_inner_product(tmp_path):
    torch.manual_seed(1)
    cfg = dict(heads=2, context=True)
    models = [dual.DualLandmarks(**cfg).eval() for _ in range(3)]
    checkpoint = tmp_path / "landmarks.pt"
    torch.save(dict(config=cfg, states=[m.state_dict() for m in models],
                    chem_centres=SMILES, rna_centres=BAGS), checkpoint)
    enc_c, enc_r = dual.load_towers(checkpoint)
    compounds = ["C", "CC(C)O"]
    rnas = [("A" * 31, "." * 31), RNAS[0], RNAS[-1]]
    c, r = enc_c(compounds), enc_r(rnas)
    assert c.shape == (2, (2*len(SMILES)+8)*3)
    assert r.shape == (3, c.shape[1])
    np.testing.assert_allclose(c, np.concatenate([enc_c([s]) for s in compounds]), atol=1e-6)
    np.testing.assert_allclose(r, np.concatenate([enc_r([s]) for s in rnas]), atol=1e-6)
    x = torch.from_numpy(dual.compound_basis(compounds, SMILES))
    z = torch.from_numpy(dual.rna_basis(rnas, BAGS))
    with torch.no_grad():
        expected = torch.stack([m.chem(x) @ m.rna(z).T for m in models]).mean(0)
    np.testing.assert_allclose(c @ r.T, expected.numpy(), atol=1e-6)


def test_recall_cutoff_uses_ascending_catalogue_ids_for_ties():
    truth = torch.zeros(2, 101, dtype=torch.bool)
    truth[0, 99] = True
    truth[1, 100] = True
    assert cv.recall100(torch.zeros(2, 101), truth) == .5
