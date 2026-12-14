from collections import Counter
import copy

import numpy as np
import pandas as pd
import pytest
import torch
from torch_geometric.data import Batch

from retrieval.local_encoder import LocalBiEncoder, LocalGraphEncoder
from retrieval.local_experiment import CONDITIONS
from retrieval.local_graph import build_graph, DenseGraphs
from retrieval.local_c_ablations import task_identity
from retrieval.structure_shuffle import structure_permutation, build_shuffle_cache, load_shuffle_cache


def graphs():
    return [build_graph("A"*31, "."*31),
            build_graph("G"*31, "("*5+"."*21+")"*5)]


def test_pointwise_does_not_read_any_edge():
    model = LocalBiEncoder(condition="B").eval().local_encoder
    graph = DenseGraphs.from_graphs(graphs())
    altered = copy.deepcopy(graph)
    altered.adjacency.normal_()
    torch.testing.assert_close(model(graph), model(altered), rtol=0, atol=0)


def test_nopair_removes_only_pair_messages():
    normal = LocalBiEncoder(condition="C").eval().local_encoder
    nopair = LocalBiEncoder(condition="C_nopair").eval().local_encoder
    # Pair endpoints must be within the 3-layer receptive field of the
    # central window; distant terminal stems cannot affect its pooled output.
    graph = DenseGraphs.from_graphs([build_graph("G"*31, "("*12+"."*7+")"*12)])
    removed = copy.deepcopy(graph)
    removed.adjacency[:, 2] = 0
    torch.testing.assert_close(nopair(graph), normal(removed), rtol=0, atol=0)
    assert not torch.allclose(normal(graph), nopair(graph))
    np.testing.assert_array_equal(graph.x.numpy(), removed.x.numpy())


def test_allpool_ignores_window_mask_and_matches_full_window():
    allpool = LocalBiEncoder(condition="C_allpool").eval().local_encoder
    window = LocalBiEncoder(condition="C").eval().local_encoder
    graph = DenseGraphs.from_graphs(graphs())
    full = copy.deepcopy(graph)
    full.window_mask[:] = True
    torch.testing.assert_close(allpool(graph), window(full), rtol=0, atol=0)
    assert not torch.allclose(allpool(graph), window(graph))


@pytest.mark.parametrize("condition", ["C_nopair", "C_local01", "C_local03", "C_allpool", "C_structure_shuffle"])
def test_c_controls_preserve_initial_weights_and_base_output(condition):
    a, b = LocalBiEncoder(seed=43, condition="C").eval(), LocalBiEncoder(seed=43, condition=condition).eval()
    for key, value in a.state_dict().items():
        assert torch.equal(value, b.state_dict()[key])
    graph = DenseGraphs.from_graphs(graphs())
    features = torch.randn(2, 256)
    torch.testing.assert_close(a.encode_rna(features, graph), b.encode_rna(features, graph), rtol=0, atol=0)


def test_local_loss_only_changes_objective_coefficient():
    a = LocalBiEncoder(condition="C_local01").eval()
    b = LocalBiEncoder(condition="C_local03").eval()
    graph = DenseGraphs.from_graphs(graphs())
    features = torch.randn(2, 256)
    za, la = a.encode_rna(features, graph, return_local=True)
    zb, lb = b.encode_rna(features, graph, return_local=True)
    torch.testing.assert_close(za, zb, rtol=0, atol=0)
    torch.testing.assert_close(la, lb, rtol=0, atol=0)
    assert CONDITIONS["C_local01"] == .1 and CONDITIONS["C_local03"] == .3
    la[0, 0].backward()
    assert sum(float(p.grad.abs().sum()) for p in a.local_encoder.parameters() if p.grad is not None) > 0


@pytest.mark.parametrize("mode,pair_edges,passing", [("all", True, True), ("window", False, True), ("window", True, False)])
def test_control_dense_and_sparse_outputs_and_gradients_agree(mode, pair_edges, passing):
    torch.manual_seed(23)
    a = LocalGraphEncoder(dropout=0, mode=mode, pair_edges=pair_edges, message_passing=passing)
    b = copy.deepcopy(a)
    x = a(DenseGraphs.from_graphs(graphs()))
    y = b(Batch.from_data_list(graphs()))
    torch.testing.assert_close(x, y, atol=2e-6, rtol=2e-5)
    x.square().sum().backward(); y.square().sum().backward()
    for p,q in zip(a.parameters(), b.parameters()):
        if p.grad is None or q.grad is None:
            # Sparse PyG can attach zero gradients to unused relations.
            grad = q.grad if p.grad is None else p.grad
            assert grad is None or not bool(grad.any())
        else:
            torch.testing.assert_close(p.grad, q.grad, atol=2e-5, rtol=2e-4)


def test_shuffle_is_reproducible_full_derangement_preserving_multiset():
    structures = ["a"]*4+["b"]*3+["c"]*2+["d"]
    for seed in (42, 43, 44):
        before = np.random.get_state()
        donor = structure_permutation(structures, seed)
        after = np.random.get_state()
        np.testing.assert_array_equal(before[1], after[1])
        np.testing.assert_array_equal(donor, structure_permutation(structures, seed))
        assert sorted(donor) == list(range(len(structures)))
        shuffled = [structures[int(j)] for j in donor]
        assert Counter(structures) == Counter(shuffled)
        assert all(a != b for a,b in zip(structures, shuffled))
    with pytest.raises(ValueError):
        structure_permutation(["a", "a", "b"], 42)


def test_shuffle_graph_rebuilds_structure_but_preserves_sequence_and_positions(tmp_path):
    frame = pd.DataFrame(dict(RNAID=[0,1,2], Sequence=["A"*31,"U"*31,"G"*31],
                              Structure=["."*31, "("*5+"."*21+")"*5, "("*31]))
    path = tmp_path / "shuffle.pt"
    payload = build_shuffle_cache(frame, path, 42)
    reloaded = load_shuffle_cache(frame, path, 42)
    assert reloaded["donor_positions"] == payload["donor_positions"]
    for row, graph in zip(frame.itertuples(index=False), reloaded["graphs"]):
        original = build_graph(row.Sequence, row.Structure, row.RNAID)
        assert graph.sequence == original.sequence and graph.structure != original.structure
        torch.testing.assert_close(graph.x[:, :4], original.x[:, :4], rtol=0, atol=0)
        torch.testing.assert_close(graph.x[:, 10], original.x[:, 10], rtol=0, atol=0)
        rebuilt = build_graph(graph.sequence, graph.structure, int(graph.rna_id))
        torch.testing.assert_close(graph.x, rebuilt.x, rtol=0, atol=0)
        torch.testing.assert_close(graph.edge_index, rebuilt.edge_index, rtol=0, atol=0)


def test_prioritized_tasks_cover_all_90_unique_models():
    rows = [task_identity(stage, task) for stage, count in (("priority1",30),("priority2",45),("priority3",15))
            for task in range(1,count+1)]
    assert len(rows) == len(set(rows)) == 90
    assert task_identity("priority1",1) == ("B",1,42)
    assert task_identity("priority1",16) == ("C_nopair",1,42)
    assert task_identity("priority3",15) == ("C_structure_shuffle",5,44)
    with pytest.raises(ValueError):
        task_identity("priority1",31)
