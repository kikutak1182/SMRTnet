"""Checks using synthetic inputs only. No public test rows are read."""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("rdkit")

from retrieval import dual_inductive as dual
from retrieval.losses import masked_per_positive_info_nce


def test_feature_blocks_are_record_local():
    xyz = ["CCO", "N", "C=C"]
    samples = [("AUCG" * 7 + "AUC", "." * 31), ("G" * 31, "(" * 31)]
    for fn, raw, expected in [(dual.chemical_inputs, xyz, 3072), (dual.rna_inputs, samples, 4096)]:
        x = fn(raw)
        assert x.shape == (len(raw), expected)
        torch.testing.assert_close(x, torch.cat([fn([s]) for s in raw]))
        assert torch.isfinite(x).all()
    with pytest.raises(ValueError):
        dual.rna_inputs([("AA", "..")])
    with pytest.raises(ValueError):
        dual.chemical_inputs([""])


def test_forward_and_reverse_info_nce_agree_with_reference():
    scores = torch.tensor([[2., -2., 1., 3.], [-1., 1., 0., 2.], [3., 0., 1., 1.]],
                          requires_grad=True)
    # Column 3 has no positives; column 0 has multiple positives.
    pos = torch.tensor([[1, 0, 1, 0], [0, 1, 0, 0], [1, 0, 0, 0]], dtype=torch.bool)
    for x, y in [(scores, pos), (scores.T, pos.T)]:
        actual = dual.contrastive_loss(x, y)
        expected = masked_per_positive_info_nce(x, y, ~y)
        torch.testing.assert_close(actual, expected)
        actual.backward()
        assert torch.isfinite(scores.grad).all()


def test_checkpoint_and_exact_score_fusion(tmp_path):
    torch.manual_seed(123)
    c = dual.views(torch.randn(5, 8), torch.randn(5, 5))
    r = dual.views(torch.randn(9, 6), torch.randn(9, 5))
    members, values = [], []
    for view in ["raw", "both", "both", "raw"]:
        widths = (c[view].shape[1], r[view].shape[1])
        model = dual.DualEncoder(*widths).eval()
        values.append(model.encode_compound(c[view]) @ model.encode_rna(r[view]).T)
        members.append(dict(view=view, widths=widths, state=model.state_dict()))
    path = tmp_path / "dual.pt"
    torch.save(dict(members=members), path)
    model = dual.Ensemble.load(path)
    cx, rx = model.encode_compound(c), model.encode_rna(r)
    torch.testing.assert_close(cx @ rx.T, torch.stack(values).mean(0))
    torch.testing.assert_close(cx[:1], model.encode_compound(dual.subset(c, [0])))
    torch.testing.assert_close(rx[2:3], model.encode_rna(dual.subset(r, [2])))
    torch.testing.assert_close(cx.norm(dim=1), torch.ones(len(cx)))
    torch.testing.assert_close(rx.norm(dim=1), torch.ones(len(rx)))
    assert cx.shape[1] == rx.shape[1] == 512


def test_validation_ties_and_peak_selection(monkeypatch):
    ties = torch.zeros(2, 3)
    truth = torch.tensor([[1, 0, 0], [0, 1, 0]], dtype=torch.bool)
    assert dual.recall(ties, truth, k=1) == .5
    monkeypatch.setattr(dual, "PATIENCE", 2)
    monkeypatch.setattr(dual, "EPOCHS", 6)
    vals = iter([.4, .5, .5, .3])
    monkeypatch.setattr(dual, "recall", lambda scores, labels: next(vals))
    cx = torch.ones(4, 3)
    rx = torch.ones(7, 5)
    labels = torch.eye(4, 7, dtype=torch.bool)
    params, history = dual.train_member(cx, rx, labels, cx[:1], labels[:1],
                                        dual.RECIPES["masked"], 43)
    assert history["epoch"] == params["epoch"] == 2
    assert len(history["history"]) == 4
    assert history["train_candidates"] == 4
