"""Small synthetic checks for the frozen contrastive control export."""

import numpy as np
import pytest

from retrieval import dual_control as control


def test_independent_vectors_average_scores_and_ignore_other_rows():
    torch = pytest.importorskip("torch")

    class Graphs:
        def __init__(self, x):
            self.x = x

        def subset(self, ids):
            return Graphs(self.x[ids])

    class Head:
        def __init__(self, seed):
            self.start = seed - 42

        def encode_compound(self, x):
            return torch.nn.functional.normalize(x[:, self.start:self.start + 128])

        def encode_rna(self, x, graphs):
            return torch.nn.functional.normalize(x[:, self.start:self.start + 128] + graphs.x)

    heads = [(Head(seed), 1, 0.) for seed in control.SEEDS]
    rng = np.random.default_rng(5)
    cf = torch.from_numpy(rng.normal(size=(4, 256)).astype(np.float32))
    rf = torch.from_numpy(rng.normal(size=(259, 256)).astype(np.float32))
    g = Graphs(torch.from_numpy(rng.normal(size=(259, 128)).astype(np.float32)))
    c = control.encode_compound(heads, cf)
    r = control.encode_rna(heads, rf, g)
    assert c.shape == (4, 384) and r.shape == (259, 384)
    assert c.dtype == r.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(c, axis=1), 1, atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(r, axis=1), 1, atol=1e-6)
    mean = np.mean([m.encode_compound(cf).numpy() @ m.encode_rna(rf, g).numpy().T
                    for m, _, _ in heads], axis=0)
    np.testing.assert_allclose(c @ r.T, mean, atol=1e-6)
    np.testing.assert_array_equal(c[1:2], control.encode_compound(heads, cf[1:2]))
    np.testing.assert_array_equal(r[-1:], control.encode_rna(heads, rf[-1:], g.subset(slice(-1, None))))
    with pytest.raises(ValueError, match="graph"):
        control.encode_rna(heads, rf[:1], g)
    with pytest.raises(ValueError, match="features"):
        control.encode_compound(heads, cf[:, :128])


def test_replay_uses_validation_ids_and_each_seed_separately():
    c = np.array([[-1.], [1.]], dtype=np.float32)
    r = np.ones((101, 1), dtype=np.float32)
    r[0] = -1.
    compound = control._join([c, -c, c])
    rna = control._join([r] * 3)
    labels = np.zeros((1, len(r)), bool)
    labels[0, 0] = True
    heads = [(None, 1, 0.), (None, 3, 1.), (None, 2, 0.)]
    checks = control._check_validation(heads, compound, rna, [1], labels, "c200")
    assert [row["replay"] for row in checks] == [0., 1., 0.]
    with pytest.raises(AssertionError, match="Validation mismatch"):
        control._check_validation(heads, compound, rna, [0], labels, "c200")


def test_rejects_corrupt_inputs(tmp_path):
    with pytest.raises(ValueError, match="seed"):
        control._join([np.ones((1, 1))])
    with pytest.raises(ValueError, match="unit"):
        control._join([np.zeros((2, 128))] * 3)
    target = tmp_path / "asset"
    target.write_bytes(b"different")
    with pytest.raises(ValueError, match="SHA-256"):
        control._verify(target, {}, "invalid")
