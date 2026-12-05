import copy

import pytest
import torch
from torch_geometric.data import Batch

from retrieval.local_graph import build_graph, parse_window, DenseGraphs
from retrieval.local_encoder import LocalGraphEncoder, LocalBiEncoder
from retrieval.losses import masked_per_positive_info_nce


def test_boundary_policy_never_invents_pairs():
    pairs, unmatched, proxy = parse_window("A" * 7, "))(..)(", expected_length=None)
    assert pairs == [(2, 5)] and unmatched == [0, 1, 6]
    assert proxy == "..(..)."
    with pytest.raises(ValueError, match="Unbalanced"):
        parse_window("A" * 7, "))(..)(", expected_length=None, boundary_policy="strict")
    for structure in ("[.....]", "(.....a"):
        with pytest.raises(ValueError, match="Unsupported"):
            parse_window("A" * 7, structure, expected_length=None)


def test_edges_and_mask():
    g = build_graph("A" * 31, "(" * 10 + "." * 11 + ")" * 10)
    pairs = g.edge_index[:, g.edge_type == 2]
    assert pairs.shape == (2, 20)
    assert (0, 30) in list(map(tuple, pairs.T.tolist()))
    assert bool(g.local_mask[15]) and bool(g.local_mask[30])
    assert not bool((g.edge_index[0] == g.edge_index[1]).any())


def test_dense_matches_pyg_output_and_gradient():
    graphs = [build_graph("A" * 31, "." * 31),
              build_graph("G" * 31, "((" + "." * 27 + "))")]
    for mode in ("motif", "window"):
        torch.manual_seed(1)
        a = LocalGraphEncoder(dropout=0, mode=mode)
        b = copy.deepcopy(a)
        out_a = a(DenseGraphs.from_graphs(graphs))
        out_b = b(Batch.from_data_list(graphs))
        torch.testing.assert_close(out_a, out_b, atol=2e-6, rtol=2e-5)
        out_a.square().sum().backward()
        out_b.square().sum().backward()
        for p, q in zip(a.parameters(), b.parameters()):
            torch.testing.assert_close(p.grad, q.grad, atol=2e-5, rtol=2e-4)


def test_variable_lengths_and_one_node():
    graphs = [build_graph("A", ".", expected_length=None),
              build_graph("A" * 5, "(...)", expected_length=None)]
    assert LocalGraphEncoder()(Batch.from_data_list(graphs)).shape == (2, 128)
    with pytest.raises(ValueError, match="31"):
        build_graph("A" * 5, "(...)")
    graphs[0].local_mask[:] = False
    with pytest.raises(ValueError, match="Empty"):
        LocalGraphEncoder()(Batch.from_data_list(graphs))


def test_zero_gate_preserves_base_and_aux_trains_graph():
    model = LocalBiEncoder(condition="E01").eval()
    base = LocalBiEncoder(condition="A").eval()
    features = torch.randn(2, 256)
    graph = DenseGraphs.from_graphs([build_graph("A" * 31, "." * 31), build_graph("G" * 31, "." * 31)])
    z, local = model.encode_rna(features, graph, return_local=True)
    torch.testing.assert_close(z, base.encode_rna(features), rtol=0, atol=0)
    c = model.encode_compound(torch.randn(1, 256))
    loss = masked_per_positive_info_nce(model.scores(c, local), torch.tensor([[True, False]]),
                                      torch.tensor([[False, True]]))
    loss.backward()
    assert sum(float(p.grad.abs().sum()) for p in model.local_encoder.parameters() if p.grad is not None) > 0
    assert all(p.grad is None for p in model.rna_projection.parameters())


def test_multi_positive_auxiliary_excludes_other_positives():
    logits = torch.tensor([[1., 2., 3., 100.]], requires_grad=True)
    loss = masked_per_positive_info_nce(logits, torch.tensor([[True, True, False, False]]),
                                      torch.tensor([[False, False, True, False]]))
    expected = (torch.nn.functional.softplus(torch.tensor(2.)) + torch.nn.functional.softplus(torch.tensor(1.))) / 2
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert bool((logits.grad[0, :2] < 0).all()) and logits.grad[0, 3] == 0
