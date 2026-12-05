"""GPU training on every pair in the 31-nt RNA catalogue."""
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from retrieval.comparator_experiment import DEFAULT_ROOT as COMPARATORS
from retrieval.matched_cv_models import SMARTBind, SMRTnet


class CatalogueLoss:
    """Use the same class weights after expanding the negative set."""
    def __init__(self, positive, negative):
        self.positive_weight = (positive + negative) / (2 * positive)
        self.negative_weight = (positive + negative) / (2 * negative)

    def __call__(self, logits, labels):
        weight = torch.where(labels, self.positive_weight, self.negative_weight)
        return F.binary_cross_entropy_with_logits(logits, labels.to(logits.dtype), weight, reduction="sum")


class SMRTnetCatalogue(SMRTnet):
    def begin(self):
        self.encoders.train()

    def block(self, compounds, rnas, labels, loss):
        optimizer = self.optimizer
        optimizer.zero_grad(set_to_none=True)
        compound = self.encoders.encode_compound(*self.compound_inputs(compounds)).concatenated
        rna = self.encoders.encode_rna(*(x[rnas] for x in self.rna)).concatenated
        nc, nr = labels.shape
        # The head view keeps its eval flag. The original shared layers use train
        # mode for their own dropout and batch normalization.
        logits = self.head(rna.tile(nc, 1), compound.repeat_interleave(nr, dim=0)).view(nc, nr)
        value = loss(logits, labels)
        (value / labels.numel()).backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5., error_if_nonfinite=True)
        optimizer.step()
        return value.detach()

    def end(self):
        self.scheduler.step()


class SMARTBindCatalogue(SMARTBind):
    def begin(self):
        self.model.train()

    def block(self, compounds, rnas, labels, loss):
        for optimizer in self.optimizers:
            optimizer.zero_grad(set_to_none=True)
        base = self.native.last_features(self.model, self.prefix[self.expand[rnas]])
        rna = F.normalize(self.model.rna_featurizer(base), dim=-1)
        compound = F.normalize(self.model.smol_featurizer(self.fp2[compounds]), dim=-1)
        value = loss(compound @ rna.T, labels)
        (value / labels.numel()).backward()
        for optimizer in self.optimizers:
            torch.nn.utils.clip_grad_norm_(optimizer.param_groups[0]["params"], .1, error_if_nonfinite=True)
            optimizer.step()
        return value.detach()

    def end(self):
        pass


class PairClassifier:
    def __init__(self, adapter):
        self.adapter, self.model = adapter, adapter.model
        self.optimizer = self.adapter.optimizer

    def begin(self):
        self.adapter.invalidate()
        self.model.train()

    def end(self):
        pass

    def score(self, ids, verify=False):
        scores, actual = self.adapter.score(ids)
        if actual != list(ids):
            raise ValueError("Changed query ordering")
        return scores


class RNAsmolCatalogue(PairClassifier):
    def block(self, compounds, rnas, labels, loss):
        from torch_geometric.data import Batch

        self.optimizer.zero_grad(set_to_none=True)
        graph = Batch.from_data_list([self.adapter.graphs[i] for i in compounds]).cuda()
        compound = self.model.ligand_encoder(graph)
        rna = self.model.protein_encoder(self.adapter.tokens[rnas])
        nc, nr = labels.shape
        scores = self.model.classifier(torch.cat((rna.tile(nc, 1), compound.repeat_interleave(nr, dim=0)), dim=1))
        logits = (scores[:, 1] - scores[:, 0]).view(nc, nr)
        value = loss(logits, labels)
        (value / labels.numel()).backward()
        self.optimizer.step()
        return value.detach()


class DeepRNACatalogue(PairClassifier):
    """Cache frozen encoder outputs, then update all trainable interaction layers."""
    @torch.no_grad()
    def __init__(self, adapter):
        from torch_geometric.data import Batch

        super().__init__(adapter)
        self.model.eval()
        tokens, inverse = torch.unique(adapter.tokens, dim=0, return_inverse=True)
        self.inverse = inverse
        self.raw_rna = torch.cat([self.model.rna_embedding(t, repr_layers=[12])["representations"][12]
                                  for t in tokens.split(64)])
        self.mask = (adapter.tokens >= 4) & (adapter.tokens <= 7)
        self.raw_compounds = []
        for graph in adapter.graphs:
            item = Batch.from_data_list([graph]).cuda()
            _, features = self.model.compound_embedding(item.x, item.edge_index, item.edge_attr, item.batch)
            self.raw_compounds.append(features)

    def begin(self):
        super().begin()
        self.model.rna_embedding.eval()
        self.model.compound_embedding.eval()

    def block(self, compounds, rnas, labels, loss):
        model = self.model
        self.optimizer.zero_grad(set_to_none=True)
        raw = self.raw_rna[self.inverse[rnas]]
        mask = self.mask[rnas]
        rna = model.relu(model.rna_linear2(model.relu(model.rna_linear(raw))))
        rna = rna * mask.unsqueeze(-1)
        guide = rna.sum(1, keepdim=True) / mask.sum(1, keepdim=True).unsqueeze(-1).clamp(min=1)
        rna = torch.cat((guide, rna), dim=1)
        mask = torch.cat((torch.ones((len(rnas), 1), dtype=torch.bool, device=rna.device), mask), dim=1)
        detached_rna = rna.detach().requires_grad_()
        total = torch.zeros((), device=rna.device)
        for i, compound_id in enumerate(compounds):
            raw_nodes = self.raw_compounds[compound_id]
            node = model.relu(model.compound_linear2(model.relu(model.compound_linear(raw_nodes))))
            node = torch.cat((node.mean(0, keepdim=True), node), dim=0)
            detached_nodes = node.detach().requires_grad_()
            for start in range(0, len(rnas), 64):
                stop = min(start + 64, len(rnas))
                logits = self.adapter.pair_head(detached_rna[start:stop],
                                                detached_nodes.expand(stop - start, -1, -1), mask[start:stop])
                value = loss(logits, labels[i, start:stop])
                (value / labels.numel()).backward()
                total += value.detach()
            node.backward(detached_nodes.grad)
        rna.backward(detached_rna.grad)
        self.optimizer.step()
        return total


def build(method, data, original_pairs, seed, output, molformer):
    if method == "smrtnet":
        return SMRTnetCatalogue(data, original_pairs, seed, output / "features.npz", molformer)
    if method == "smartbind":
        return SMARTBindCatalogue(data, original_pairs, seed)
    from retrieval.comparator_models import build_adapter

    adapter = build_adapter(COMPARATORS, method, "cuda")
    return RNAsmolCatalogue(adapter) if method == "rnasmol" else DeepRNACatalogue(adapter)
