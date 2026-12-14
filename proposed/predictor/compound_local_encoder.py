"""Independent compound-local pooling, fused before L2 normalization.

RNA uses the unchanged C architecture. No RNA-dependent atom/fragment attention
is used: all compounds still produce one independent 128-dimensional vector.
"""
import torch
from torch import nn
import torch.nn.functional as F

from retrieval.local_encoder import LocalBiEncoder
from retrieval.compound_local_features import FAMILIES

CONDITIONS = ("F1", "F2", "F3", "F4", "S1")
KINDS = {"F1":"atom", "F2":"brics", "F3":"brics", "F4":"brics", "S1":"smarts"}
AUXILIARY = {"C":0., "F1":0., "F2":0., "F3":0., "F4":.1, "S1":0.}


class CompoundLocalPool(nn.Module):
    def __init__(self, input_width, attention=True, width=128):
        super().__init__()
        self.attention = attention
        self.projection = nn.Linear(input_width, width)
        self.family_projection = nn.Linear(len(FAMILIES), width, bias=False)
        self.norm = nn.LayerNorm(width)
        self.score = nn.Sequential(nn.Linear(width, 64), nn.Tanh(), nn.Linear(64, 1, bias=False))

    def forward(self, batch, return_weights=False):
        values = self.norm(F.gelu(self.projection(batch.values) + self.family_projection(batch.families)))
        logits = self.score(values).squeeze(-1) if self.attention else values.new_zeros(batch.mask.shape)
        weights = logits.masked_fill(~batch.mask, -torch.inf).softmax(-1)
        pooled = (values * weights[..., None]).sum(1)
        return (pooled, weights) if return_weights else pooled


class CompoundLocalBiEncoder(LocalBiEncoder):
    def __init__(self, seed=42, compound_condition="C", atom_width=768):
        if compound_condition not in ("C", *CONDITIONS):
            raise ValueError("Unknown compound experiment condition")
        super().__init__(seed=seed, condition="C")
        self.compound_condition = compound_condition
        with torch.random.fork_rng():
            torch.manual_seed(seed + 20000)
            self.compound_local = CompoundLocalPool(atom_width, attention=compound_condition != "F2") if compound_condition != "C" else None
            self.compound_fusion = nn.Linear(128, 128, bias=False) if compound_condition != "C" else None
            self.compound_local_projection = nn.Linear(128, 128, bias=False) if compound_condition != "C" else None
        self.compound_alpha = nn.Parameter(torch.zeros(()))

    def encode_compound(self, features, tokens=None, return_local=False):
        base = self.compound_projection(features)
        local = None
        if self.compound_local is not None:
            if tokens is None:
                raise ValueError("Compound local tokens are required")
            hidden = self.compound_local(tokens)
            base = base + self.compound_alpha * self.compound_fusion(hidden)
            local = F.normalize(self.compound_local_projection(hidden), dim=-1)
        fused = F.normalize(base, dim=-1)
        return (fused, local) if return_local else fused
