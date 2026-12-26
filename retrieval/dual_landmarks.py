"""Episodic contrastive bi-encoder for independent SMILES and RNA inputs.

Each coordinate is a kernel unit. Its fixed centres are a single training
molecule in one encoder, a bag of training RNA fragments in the other. No
sample ID or interaction table is passed to either forward method.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from retrieval.multiview_compound import compound_kernels
from retrieval.multiview_rna import rna_features


def compound_basis(smiles, centres):
    """Only each input's similarities to the frozen chemistry centres survive."""
    centres = list(centres)
    smiles = list(smiles)
    if not smiles or not centres:
        raise ValueError("Empty inputs or basis")
    # Each kernel has fixed scales; no centring across inputs.
    tables = compound_kernels(centres + smiles)
    return np.stack([v[len(centres):, :len(centres)] for v in tables.values()], axis=-1)


def rna_basis(rnas, bags, block_size=256):
    """Kernel pooling over frozen RNA centres, independent for every new RNA."""
    rnas = list(rnas)
    if not rnas or not bags or not all(bags) or block_size <= 0:
        raise ValueError("Empty inputs, basis unit or block")
    unique = sorted({tuple(row) for bag in bags for row in bag})
    index = {row: i for i, row in enumerate(unique)}
    cols = np.array([index[tuple(row)] for bag in bags for row in bag])
    offsets = np.cumsum([0] + [len(b) for b in bags[:-1]])
    kernels = {k: v.T for k, v in rna_features(unique).items()}
    result = np.empty((len(rnas), len(bags), 12), dtype=np.float32)
    for start in range(0, len(rnas), block_size):
        x = rna_features(rnas[start:start + block_size])
        out = result[start:start + block_size]
        for i, name in enumerate(('seq_pos', 'joint_pos', 'seq_kmer',
                                  'joint_kmer', 'struct_kmer', 'center')):
            sim = (x[name] @ kernels[name]).toarray().clip(0, 1)
            edges = np.ascontiguousarray(sim[:, cols])
            out[:, :, i] = np.maximum.reduceat(edges, offsets, axis=1)
            mass = np.add.reduceat(edges**8, offsets, axis=1)
            out[:, :, i + 6] = np.log1p(8 * mass) / 3
    return result


def network(dim, width, output):
    return nn.Sequential(nn.Linear(dim, width), nn.SiLU(), nn.Linear(width, output))


class CompoundTower(nn.Module):
    """Learn sharp and broad radial basis functions from chemical similarities."""
    def __init__(self, heads=1, context=True):
        super().__init__()
        self.local = network(10, 32, heads)
        self.context = network(10, 24, 8) if context else None
        self.register_buffer('power', torch.tensor([4., 1.5])[:heads])

    def forward(self, x):
        s = x.mean(-1, keepdim=True).clamp_min(1e-6)
        peak = s.amax(1, keepdim=True)
        logit = s.log()
        rel = s / peak
        desc = torch.cat((x * 3, s * 3, rel, rel**4, peak.expand_as(s),
                          s.mean(1, keepdim=True).expand_as(s) * 6), -1)
        attention = torch.softmax(logit * self.power + self.local(desc), dim=1)
        # Normalising each head removes the scale change from the number of centres.
        result = F.normalize(attention, dim=1).flatten(1)
        if self.context is not None:
            summary = torch.cat([x.amax(1), x.mean(1) * 4], -1)
            result = torch.cat([result, self.context(summary)], dim=1)
        return result


class RNATower(nn.Module):
    """Gated pooling within each RNA prototype bank with optional global context."""
    def __init__(self, heads=1, context=True, position_only=False):
        super().__init__()
        self.position_only = position_only
        self.local = network(12 if context else 8, 24, heads)
        self.context = network(8, 24, 8) if context else None
        self.register_buffer('cols', torch.tensor(
            [0, 1, 0, 1, 6, 7, 6, 7] if position_only else [0, 1, 2, 3, 8, 9, 10, 11]))

    def forward(self, x):
        raw = x.index_select(-1, self.cols)
        # A smooth match, not an ID lookup. Exact, close and weak matches
        # have different widths. Each summary uses only the current RNA.
        near = raw[:, :, 1] ** 24
        kmer = raw[:, :, 3] ** 4
        smooth = raw[:, :, 2] ** 4
        base = torch.stack((near, kmer, smooth, raw[:, :, 0]**6), dim=-1)
        inputs = torch.cat((base, raw[:, :, 4:]), -1)
        if self.context is not None:
            summary = torch.cat((base.amax(1), torch.log1p(base.sum(1))), -1)
            inputs = torch.cat((inputs, summary[:, None, :4].expand_as(base)), -1)
        # The fixed radial envelope ensures distant landmarks remain quiet.
        gate = (near + kmer + smooth + .02).clamp_max(1)
        profile = self.local(inputs) * gate.unsqueeze(-1)
        profile = profile + (near + .25 * kmer).unsqueeze(-1)
        result = profile.flatten(1)
        if self.context is not None:
            result = torch.cat([result, self.context(summary)], dim=1)
        return result


class DualLandmarks(nn.Module):
    def __init__(self, heads=1, context=True, position_only=False):
        super().__init__()
        if heads not in (1, 2):
            raise ValueError("Expected one or two heads")
        self.chem = CompoundTower(heads, context)
        self.rna = RNATower(heads, context, position_only)
        self.log_scale = nn.Parameter(torch.tensor(1.8))

    def forward(self, c, r):
        return self.log_scale.exp().clamp(max=40) * (self.chem(c) @ self.rna(r).T)


def contrastive(logits, pos, reverse=0.):
    """Multi-positive InfoNCE, treating each positive against all nonpositives."""
    def direction(z, y):
        n = y.sum(1)
        logneg = torch.logsumexp(z.masked_fill(y, -torch.inf), dim=1)
        loss = (F.softplus(logneg[:, None] - z) * y).sum(1) / n.clamp_min(1)
        return loss.sum() / (n > 0).sum().clamp_min(1)
    forward = direction(logits, pos)
    if not reverse:
        return forward
    return (1 - reverse) * forward + reverse * direction(logits.T, pos.T)


def load_towers(path, device='cpu'):
    """Return separate raw-input encoder callables; no source dataset needed."""
    saved = torch.load(path, map_location='cpu', weights_only=True)
    models = []
    for state in saved['states']:
        model = DualLandmarks(**saved['config'])
        model.load_state_dict(state)
        models.append(model.eval().to(device))

    def make_encoder(prepare, basis, towers):
        @torch.inference_mode()
        def encode(records):
            values = torch.as_tensor(prepare(records, basis), device=device)
            z = torch.cat([tower(values) for tower in towers], 1)
            return (z / len(towers)**.5).cpu().numpy()
        return encode

    return (make_encoder(compound_basis, saved['chem_centres'], [m.chem for m in models]),
            make_encoder(rna_basis, saved['rna_centres'], [m.rna for m in models]))
