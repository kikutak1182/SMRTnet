"""Synthetic checks of independent context encoders and the top-k objective."""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("rdkit")
pytest.importorskip("scipy")

from retrieval.dual_refine import ContextDual, objective


@pytest.mark.parametrize("smooth", [False, True])
def test_context_independent_encoders_and_gradients(smooth):
    torch.manual_seed(41)
    model = ContextDual(smooth)
    compounds, rnas = torch.rand(3, 7, 5), torch.rand(10, 7, 12)
    compounds[0].zero_()  # No fingerprint overlap with any centre.
    rnas[0].zero_()
    x, z = model.chem(compounds), model.rna(rnas)
    assert x.shape == (3, 2 * 7 + 12) and z.shape == (10, x.shape[1])
    torch.testing.assert_close(x, torch.cat([model.chem(c) for c in compounds.split(1)]))
    torch.testing.assert_close(z, torch.cat([model.rna(r) for r in rnas.split(1)]))
    logits = model(compounds, rnas)
    torch.testing.assert_close(logits, model.log_temp.exp() * (x @ z.T))
    order = [5, 6, 0, 3, 2, 1, 4]
    torch.testing.assert_close(logits, model(compounds[:, order], rnas[:, order]))
    pos = torch.eye(3, 10, dtype=torch.bool)
    objective(logits, pos, k=4, boundary=.4, reverse=.2).backward()
    for name, param in model.named_parameters():
        assert torch.isfinite(param.grad).all(), name
        # The last bias adds the same shift to every logit within a head.
        if name != "chem.weights.2.bias":
            assert param.grad.abs().sum() > 0, name


def _direction(scores, pos):
    values = []
    for row, mask in zip(scores, pos):
        if mask.any():
            denom = row[~mask].exp().sum()
            values.append(torch.log1p(denom / row[mask].exp()).mean())
    return torch.stack(values).mean()


@pytest.mark.parametrize("boundary, reverse", [(0., 0.), (.6, 0.), (.4, .2), (1., 0.)])
def test_rank_boundary_value_and_gradient(boundary, reverse):
    # The positive counts differ by query. Column zero has multiple positives
    # and several columns have none, so reverse InfoNCE must skip those.
    scores = torch.tensor([[9, 3, 5, 2, 1, 6, 4, 7], [2, 4, 1, 5, 7, 6, 8, 3],
                           [4, 5, 3, 1, 6, 9, 2, 8]], dtype=torch.float64, requires_grad=True)
    pos = torch.tensor([[1, 0, 0, 0, 1, 0, 0, 0], [1, 0, 0, 0, 0, 0, 0, 0],
                        [0, 1, 0, 0, 0, 1, 0, 0]], dtype=torch.bool)
    loss = objective(scores, pos, k=4, boundary=boundary, reverse=reverse)
    nce = ((1 - reverse) * _direction(scores, pos)
           + reverse * _direction(scores.T, pos.T))
    # Ranks 3, 4 and 5 among nonpositives only, manually enumerated by column.
    regrets = []
    for row, mask, cols in zip(scores, pos, [[2, 6, 1], [5, 3, 1], [0, 2, 6]]):
        cutoff = row[cols].mean()
        regrets.append(torch.log1p((cutoff + .5 - row[mask]).exp()).mean())
    expected = (1 - boundary) * nce + boundary * torch.stack(regrets).mean()
    torch.testing.assert_close(loss, expected)
    grad, = torch.autograd.grad(loss, scores)
    reference, = torch.autograd.grad(expected, scores)
    torch.testing.assert_close(grad, reference)
    assert (grad[pos] < 0).all() and (grad[~pos] >= 0).all()
