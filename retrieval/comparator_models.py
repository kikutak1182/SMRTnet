"""Adapters retaining public comparator networks and native supervised losses."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn
from torch_geometric.data import Batch
from torch_geometric.utils import to_dense_batch

from retrieval.comparator_experiment import load_module, catalogue, RNAFM_WEIGHTS, sha


class Adapter:
    def __init__(self, root, device):
        self.root, self.device = root, torch.device(device)
        self.data = catalogue()
        verification = json.loads((root / "features/verification.json").read_text())
        if verification["status"] != "passed" or sha(root / "features/rnasmol.pt") != verification["feature_sha256"]:
            raise ValueError("Unverified or changed preprocessing cache")
        self.features = torch.load(root / "features/rnasmol.pt", map_location="cpu", weights_only=False)
        self.pairs = self.features["pairs"]

    def training_pairs(self, fold):
        ids = self.data["splits"][fold]["train"]
        pairs = self.pairs[np.isin(self.pairs[:, 0], ids)]
        if set(pairs[:, 0]) != set(ids):
            raise ValueError("Training coverage mismatch")
        return pairs

    def state_digest(self):
        digest = hashlib.sha256()
        for key, value in sorted(self.model.state_dict().items()):
            digest.update(key.encode())
            digest.update(value.detach().cpu().numpy().tobytes())
        return digest.hexdigest()

    def save(self, path):
        temporary = Path(path).with_suffix(".tmp")
        torch.save(self.model.state_dict(), temporary)
        temporary.replace(path)

    def load(self, path):
        self.model.load_state_dict(torch.load(path, map_location=self.device, weights_only=False), strict=True)
        self.invalidate()

    def invalidate(self):
        self.eval_cache = None

    def verify_reload(self, path, ids, expected):
        # Reconstruct the architecture and reload every tensor, including buffers.
        fresh = build_adapter(self.root, self.method, str(self.device))
        fresh.load(path)
        actual, actual_ids = fresh.score(ids)
        np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-5)
        if list(actual_ids) != list(ids):
            raise ValueError("Reload query IDs changed")
        del fresh
        return dict(status="passed", fresh_model_reload=True,
                    max_score_difference=float(np.max(np.abs(actual - expected))),
                    checkpoint_sha256=sha(path), full_candidate_coverage=True)

    def pilot(self):
        pairs = self.training_pairs(1)[:4]
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        loss = self.loss(pairs)
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite pilot loss")
        loss.backward()
        gradients = [p.grad for p in self.model.parameters() if p.grad is not None]
        if not gradients or not all(torch.isfinite(g).all() for g in gradients):
            raise ValueError("Nonfinite or missing gradients")
        self.optimizer.step()
        self.invalidate()
        self.model.eval()
        with torch.inference_mode():
            reference = self.direct(pairs).cpu().numpy()
            optimized = self.pilot_factorized(pairs).cpu().numpy()
            singles = torch.cat([self.direct(row[None]) for row in pairs]).cpu().numpy()
            reverse = self.direct(pairs[::-1].copy()).flip(0).cpu().numpy()
        np.testing.assert_allclose(reference, optimized, rtol=2e-5, atol=2e-5)
        np.testing.assert_allclose(reference, singles, rtol=2e-5, atol=2e-5)
        np.testing.assert_allclose(reference, reverse, rtol=2e-5, atol=2e-5)
        checkpoint = self.root / self.method / f"pilot_{self.device.type}.pt"
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        self.save(checkpoint)
        fresh = build_adapter(self.root, self.method, str(self.device))
        fresh.load(checkpoint)
        fresh.model.eval()
        with torch.inference_mode():
            reloaded = fresh.direct(pairs).cpu().numpy()
        np.testing.assert_allclose(reference, reloaded, rtol=2e-5, atol=2e-5)
        del fresh
        elapsed, candidate_scores = None, 0
        if self.device.type == "cuda":
            # A complete validation query establishes full scoring coverage.
            cid = self.data["splits"][1]["validation"][0]
            tick = time.time()
            scores, ids = self.score([cid])
            elapsed, candidate_scores = time.time() - tick, int(scores.size)
            if not np.isfinite(scores).all() or scores.shape != (1, 6129):
                raise ValueError("Invalid pilot full-candidate scores")
        return dict(forward_backward_passed=True, loss=float(loss.detach().cpu()),
            parameters=sum(p.numel() for p in self.model.parameters()),
            trainable_parameters=sum(p.numel() for p in self.model.parameters() if p.requires_grad),
            eval_factorization_max_difference=float(np.max(np.abs(reference - optimized))),
            singleton_batch_max_difference=float(np.max(np.abs(reference - singles))),
            reorder_max_difference=float(np.max(np.abs(reference - reverse))),
            fresh_checkpoint_reload_passed=True, candidate_scores=candidate_scores,
            full_validation_query_seconds=elapsed,
            estimated_55_query_validation_seconds=55 * elapsed if elapsed is not None else None,
            weight_provenance=self.weight_provenance)


class RNAsmolAdapter(Adapter):
    method = "rnasmol"

    def __init__(self, root, device):
        super().__init__(root, device)
        upstream = load_module("comparator_rnasmol_model", root / "sources/rnasmol_author/rnasmol/model.py")
        self.model = upstream.MCNN_GCN(3, 26, embedding_size=96, filter_num=32, out_dim=2, ban_heads=2).to(device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=5e-5)
        self.tokens = self.features["tokens"].to(device)
        self.graphs = self.features["graphs"]
        self.eval_cache = None
        self.weight_provenance = "Fresh initialization; no interaction-trained public checkpoint"

    def batch(self, pairs):
        graph = Batch.from_data_list([self.graphs[int(cid)] for cid in pairs[:, 0]]).to(self.device)
        graph.target = self.tokens[torch.as_tensor(pairs[:, 1].copy(), device=self.device)]
        return graph

    def direct(self, pairs):
        logits = self.model(self.batch(pairs))[-1]
        return logits[:, 1] - logits[:, 0]

    def loss(self, pairs):
        logits = self.model(self.batch(pairs))[-1]
        return nn.functional.cross_entropy(logits, torch.as_tensor(pairs[:, 2], device=self.device))

    def pilot_factorized(self, pairs):
        batch = self.batch(pairs)
        rna = self.model.protein_encoder(batch.target)
        compound = self.model.ligand_encoder(batch)
        logits = self.model.classifier(torch.cat([rna, compound], dim=-1))
        return logits[:, 1] - logits[:, 0]

    @torch.inference_mode()
    def cache(self):
        if self.eval_cache is not None:
            return self.eval_cache
        self.model.eval()
        # Public forward uses the separate encoders followed by concatenation.
        # BAN is not connected to the classifier; omitting it at eval is exact.
        unique, inverse = torch.unique(self.tokens, dim=0, return_inverse=True)
        self.rna_expand = inverse.cpu().numpy()
        self.unique_representatives = torch.as_tensor(np.unique(self.rna_expand, return_index=True)[1], device=self.device)
        rna = torch.cat([self.model.protein_encoder(chunk) for chunk in unique.split(128)])[inverse]
        ligand = []
        for start in range(0, len(self.graphs), 64):
            ligand.append(self.model.ligand_encoder(Batch.from_data_list(self.graphs[start:start + 64]).to(self.device)))
        self.eval_cache = rna, torch.cat(ligand)
        return self.eval_cache

    def fast_pairs(self, pairs):
        rna, compound = self.cache()
        cid = torch.as_tensor(pairs[:, 0].copy(), device=self.device)
        rid = torch.as_tensor(pairs[:, 1].copy(), device=self.device)
        logits = self.model.classifier(torch.cat([rna[rid], compound[cid]], dim=-1))
        return logits[:, 1] - logits[:, 0]

    @torch.inference_mode()
    def score(self, ids):
        self.model.eval()
        output = []
        rna, compounds = self.cache()
        unique_rna = rna[self.unique_representatives]
        for cid in ids:
            parts = []
            for chunk in unique_rna.split(2048):
                compound = compounds[cid].unsqueeze(0).expand(len(chunk), -1)
                logits = self.model.classifier(torch.cat([chunk, compound], dim=-1))
                parts.append((logits[:, 1] - logits[:, 0]).cpu().numpy())
            output.append(np.concatenate(parts)[self.rna_expand])
        return np.stack(output), list(ids)

    def train_epoch(self, fold, seed, epoch):
        self.model.train()
        self.invalidate()
        pairs = self.training_pairs(fold)
        indices = np.random.default_rng(np.random.SeedSequence([seed, epoch])).permutation(len(pairs))
        total = 0.0
        for start in range(0, len(pairs), 2048):
            group = pairs[indices[start:start + 2048]]
            self.optimizer.zero_grad(set_to_none=True)
            for offset in range(0, len(group), 128):
                current = group[offset:offset + 128]
                loss = self.loss(current)
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite RNAsmol training loss")
                (loss * len(current) / len(group)).backward()
                total += float(loss.detach()) * len(current)
            self.optimizer.step()
        return total / len(pairs)


class DeepRNAAdapter(Adapter):
    method = "deeprna"

    def __init__(self, root, device):
        super().__init__(root, device)
        sys.path.insert(0, str(root / "sources/rnafm"))
        import fm
        rna, alphabet = fm.pretrained.rna_fm_t12(str(RNAFM_WEIGHTS))
        mole = load_module("comparator_molebert_model", root / "sources/molebert/model.py")
        compound = mole.GNN_graphpred(5, 300, 1, JK="last", drop_ratio=0.5, graph_pooling="mean", gnn_type="gin")
        weights = root / "sources/molebert/model_gin/Mole-BERT.pth"
        compound.gnn.load_state_dict(torch.load(weights, map_location="cpu", weights_only=False), strict=True)
        upstream = load_module("comparator_deeprna_model", root / "sources/deeprna_dti/src/model.py")
        self.model = upstream.DeepRNA_DTI(rna, compound, init=True).to(device)
        for name, parameter in self.model.named_parameters():
            if name.startswith(("rna_embedding.", "compound_embedding.")):
                parameter.requires_grad_(False)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=0.001, weight_decay=0.0001)
        _, _, self.tokens = alphabet.get_batch_converter()([(str(i), s) for i, (s, _) in enumerate(self.data["rnas"])])
        self.tokens = self.tokens.to(device)
        loader = load_module("comparator_molebert_loader", root / "sources/molebert/loader.py")
        from rdkit import Chem
        self.graphs = [loader.mol_to_graph_data_obj_simple(Chem.MolFromSmiles(s)) for s in self.data["compounds"]]
        self.eval_cache = None
        self.weight_provenance = dict(RNAFM=str(RNAFM_WEIGHTS), RNAFM_sha256=sha(RNAFM_WEIGHTS),
            MoleBERT_sha256=sha(weights), MoleBERT_weights_commit="5b6551f08a2088d286e14c43f9aae88c51282b20",
            supervised_interaction_weights_used=False)

    def inputs(self, pairs):
        batch = Batch.from_data_list([self.graphs[int(cid)] for cid in pairs[:, 0]]).to(self.device)
        rna = self.tokens[torch.as_tensor(pairs[:, 1].copy(), device=self.device)]
        return rna, (batch.x, batch.edge_index, batch.edge_attr, batch.batch)

    def direct(self, pairs):
        return self.model(*self.inputs(pairs), task="dti").flatten()

    def loss(self, pairs):
        pred = self.direct(pairs)
        return nn.functional.binary_cross_entropy_with_logits(pred, torch.as_tensor(pairs[:, 2], dtype=torch.float32, device=self.device))

    def pilot_factorized(self, pairs):
        outputs = []
        for pair in pairs:
            tokens, compound_input = self.inputs(pair[None])
            rna = self.model.rna_embedding(tokens, repr_layers=[12])["representations"][12]
            rna = self.model.relu(self.model.rna_linear2(self.model.relu(self.model.rna_linear(rna))))
            mask = (tokens >= 4) & (tokens <= 7)
            rna = rna * mask.unsqueeze(-1)
            guide = rna.sum(1, keepdim=True) / mask.sum(1, keepdim=True).unsqueeze(-1).clamp(min=1)
            rna = torch.cat([guide, rna], 1)
            _, compound = self.model.compound_embedding(*compound_input)
            compound = self.model.relu(self.model.compound_linear2(self.model.relu(self.model.compound_linear(compound))))
            compound = torch.cat([compound.mean(0, keepdim=True), compound], 0).unsqueeze(0)
            mask = torch.cat([torch.ones((1, 1), dtype=torch.bool, device=self.device), mask], 1)
            outputs.append(self.pair_head(rna, compound, mask))
        return torch.cat(outputs)

    @torch.inference_mode()
    def cache(self):
        if self.eval_cache is not None:
            return self.eval_cache
        self.model.eval()
        unique, inverse = torch.unique(self.tokens, dim=0, return_inverse=True)
        self.rna_expand = inverse.cpu().numpy()
        self.unique_representatives = torch.as_tensor(np.unique(self.rna_expand, return_index=True)[1], device=self.device)
        chunks = []
        for token in unique.split(64):
            rna = self.model.rna_embedding(token, repr_layers=[12])["representations"][12]
            rna = self.model.relu(self.model.rna_linear2(self.model.relu(self.model.rna_linear(rna))))
            mask = (token >= 4) & (token <= 7)
            rna = rna * mask.unsqueeze(-1)
            guide = rna.sum(1, keepdim=True) / mask.sum(1, keepdim=True).unsqueeze(-1).clamp(min=1)
            chunks.append(torch.cat([guide, rna], 1))
        rnas = torch.cat(chunks)[inverse]
        compounds = []
        for graph in self.graphs:
            batch = Batch.from_data_list([graph]).to(self.device)
            _, nodes = self.model.compound_embedding(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
            nodes = self.model.relu(self.model.compound_linear2(self.model.relu(self.model.compound_linear(nodes))))
            compounds.append(torch.cat([nodes.mean(0, keepdim=True), nodes], 0))
        mask = ((self.tokens >= 4) & (self.tokens <= 7))
        masks = torch.cat([torch.ones((6129, 1), dtype=torch.bool, device=self.device), mask], 1)
        self.eval_cache = rnas, compounds, masks
        return self.eval_cache

    def pair_head(self, rna, compound, rna_mask):
        model = self.model
        attention = (rna @ (model.att_weight1 @ model.att_weight2)) @ compound.transpose(1, 2)
        joint = attention.unsqueeze(-1) * rna.unsqueeze(2) * compound.unsqueeze(1)
        hidden = model.relu(model.shared_linear1(model.relu(model.shared_linear0(joint))))
        # All compound positions here are real atoms plus guide, with no padding.
        mask = rna_mask[:, :, None]
        pooled = (hidden * mask.unsqueeze(-1)).sum((1, 2)) / (rna_mask.sum(1, keepdim=True) * compound.shape[1])
        return model.dti_linear2(model.relu(model.dti_linear1(pooled))).flatten()

    def fast_pairs(self, pairs):
        rna, compounds, masks = self.cache()
        # Group by compound to avoid padding and preserve the native masked mean.
        output = torch.empty(len(pairs), device=self.device)
        for cid in sorted(set(int(c) for c in pairs[:, 0])):
            positions = np.flatnonzero(pairs[:, 0] == cid)
            rid = torch.as_tensor(pairs[positions, 1].copy(), device=self.device)
            graph = compounds[cid].unsqueeze(0).expand(len(rid), -1, -1)
            output[torch.as_tensor(positions, device=self.device)] = self.pair_head(rna[rid], graph, masks[rid])
        return output

    @torch.inference_mode()
    def score(self, ids):
        self.model.eval()
        output = []
        rna, compounds, masks = self.cache()
        rna, masks = rna[self.unique_representatives], masks[self.unique_representatives]
        for cid in ids:
            pieces = []
            for start in range(0, len(rna), 32):
                stop = min(len(rna), start + 32)
                graph = compounds[cid].unsqueeze(0).expand(stop - start, -1, -1)
                pieces.append(self.pair_head(rna[start:stop], graph, masks[start:stop]).cpu().numpy())
            output.append(np.concatenate(pieces)[self.rna_expand])
        return np.stack(output), list(ids)

    def train_epoch(self, fold, seed, epoch):
        self.model.train()  # Retain the upstream frozen embedding dropout/BN mode.
        self.invalidate()
        pairs = self.training_pairs(fold)
        indices = np.random.default_rng(np.random.SeedSequence([seed, epoch])).permutation(len(pairs))
        total = 0.0
        for start in range(0, len(pairs), 32):
            group = pairs[indices[start:start + 32]]
            self.optimizer.zero_grad(set_to_none=True)
            loss = self.loss(group)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite DeepRNA training loss")
            loss.backward()
            self.optimizer.step()
            total += float(loss.detach()) * len(group)
        return total / len(pairs)


def build_adapter(root, method, device):
    return {"rnasmol": RNAsmolAdapter, "deeprna": DeepRNAAdapter}[method](root, device)
