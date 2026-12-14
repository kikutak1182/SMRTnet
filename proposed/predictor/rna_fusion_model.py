"""RNA feature concatenation before the projection, with Model C initialization."""
import torch
from torch import nn
from torch.nn import functional as F

from retrieval.local_encoder import LocalBiEncoder


class PreProjectionConcat(LocalBiEncoder):
    def __init__(self, seed):
        super().__init__(seed=seed, condition='C')
        base = self.rna_projection.layers[0]
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            expanded = nn.Linear(base.in_features + 128, base.out_features)
            expanded.weight.zero_()
            expanded.weight[:, :base.in_features].copy_(base.weight)
            expanded.bias.copy_(base.bias)
        self.rna_projection.layers[0] = expanded
        del self.fusion_projection, self.local_projection, self.alpha

    def encode_rna(self, features, graph):
        devices = [features.device.index] if features.is_cuda else []
        # Keep graph dropout from advancing the shared projection RNG stream.
        with torch.random.fork_rng(devices=devices):
            local = self.local_encoder(graph)
        combined = torch.cat((features, local), dim=-1)
        return F.normalize(self.rna_projection(combined), dim=-1)
