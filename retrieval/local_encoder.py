"""Three R-GCN layers, masked pooling, and independent residual RNA fusion."""
import math

import torch
from torch import nn
import torch.nn.functional as F
from torch_geometric.nn import RGCNConv, global_add_pool

from retrieval.local_graph import DenseGraphs, FEATURE_DIM


class FeatureProjection(nn.Module):
    """Exact layer/state layout of the deployed SMRTnet retrieval head."""
    def __init__(self, input_dim=256, hidden=256, dimension=128):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(input_dim, hidden), nn.GELU(), nn.Dropout(.1),
                                    nn.Linear(hidden, dimension), nn.LayerNorm(dimension))

    def forward(self, features):
        return self.layers(features)


class LocalGraphEncoder(nn.Module):
    def __init__(self, hidden=128, dropout=0.1, mode="motif", message_passing=True, pair_edges=True):
        super().__init__()
        if mode not in ("motif", "window", "all"):
            raise ValueError("Unknown pooling mode")
        self.mode, self.message_passing, self.pair_edges = mode, message_passing, pair_edges
        self.layers = nn.ModuleList([RGCNConv(FEATURE_DIM + 1 if i == 0 else hidden, hidden, 3,
                                                  aggr="mean") for i in range(3)])
        self.dropout = nn.Dropout(dropout)

    def forward(self, graph):
        if isinstance(graph, DenseGraphs):
            x = graph.x
            mask = (torch.ones_like(graph.window_mask) if self.mode == "all" else
                    graph.motif_mask if self.mode == "motif" else graph.window_mask)
            if not bool(mask.any(-1).all()):
                raise ValueError("Empty local pooling region")
            for layer in self.layers:
                out = x @ layer.root + layer.bias
                if self.message_passing:
                    for relation in range(3 if self.pair_edges else 2):
                        out = out + (graph.adjacency[:, relation] @ x) @ layer.weight[relation]
                x = self.dropout(F.relu(out))
            return (x * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)
        # Public PyG interface also supports variable graph lengths.
        x = graph.x
        edges, types = graph.edge_index, graph.edge_type
        keep = types != 2 if not self.pair_edges else torch.ones_like(types, dtype=torch.bool)
        if not self.message_passing:
            keep[:] = False
        for layer in self.layers:
            x = self.dropout(F.relu(layer(x, edges[:, keep], types[keep])))
        batch = getattr(graph, "batch", None)
        if batch is None:
            batch = torch.zeros(len(x), dtype=torch.long, device=x.device)
        if self.mode == "all":
            mask = torch.ones(len(x), dtype=torch.bool, device=x.device)
        elif self.mode == "motif":
            mask = graph.local_mask
        else:
            counts = torch.bincount(batch)
            starts = torch.cumsum(counts, 0) - counts
            mask = (torch.arange(len(x), device=x.device) - starts[batch] - counts[batch] // 2).abs() <= 5
        numerator = global_add_pool(x * mask[:, None], batch)
        denominator = global_add_pool(mask[:, None].to(x.dtype), batch)
        if bool((denominator == 0).any()):
            raise ValueError("Empty local pooling region")
        return numerator / denominator


class LocalBiEncoder(nn.Module):
    """Frozen SMRTnet features -> trainable heads, graph branch, 128D vectors.

    The compound head is exactly the existing head. RNA graph computation is
    independent of compounds; only the fused vector is used by search.
    """
    def __init__(self, seed=42, condition="D", hidden=256, dimension=128):
        super().__init__()
        # Construct the base heads first to preserve baseline initialization.
        torch.manual_seed(seed)
        self.rna_projection = FeatureProjection(256, hidden, dimension)
        self.compound_projection = FeatureProjection(256, hidden, dimension)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / .07)))
        self.condition = condition
        # Local initialization must not perturb dropout streams of the base heads.
        with torch.random.fork_rng():
            torch.manual_seed(seed + 10000)
            mode = ("all" if condition == "C_allpool" else "window" if condition in
                    ("B", "C", "C_nopair", "C_local01", "C_local03", "C_structure_shuffle") else "motif")
            self.local_encoder = LocalGraphEncoder(dimension, mode=mode,
                message_passing=condition != "B", pair_edges=condition not in ("D_nopair", "C_nopair")) if condition != "A" else None
            self.local_projection = nn.Linear(dimension, dimension, bias=False)
            self.fusion_projection = nn.Linear(dimension, dimension, bias=False)
        self.alpha = nn.Parameter(torch.zeros(()))

    def encode_rna(self, features, graph=None, return_local=False):
        base = self.rna_projection(features)
        local = None
        if self.local_encoder is not None:
            if graph is None:
                raise ValueError("Local RNA encoding requires RNA graphs")
            h = self.local_encoder(graph)
            base = base + self.alpha * self.fusion_projection(h)
            local = F.normalize(self.local_projection(h), dim=-1)
        fused = F.normalize(base, dim=-1)
        return (fused, local) if return_local else fused

    def encode_compound(self, features):
        return F.normalize(self.compound_projection(features), dim=-1)

    def scores(self, compound, rna):
        return self.logit_scale.exp().clamp(max=100) * (compound @ rna.T)
