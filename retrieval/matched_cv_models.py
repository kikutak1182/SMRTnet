"""Model-specific training over the frozen, labelled-pair comparison inputs."""
from contextlib import contextmanager
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

from retrieval.comparator_experiment import REPO
from retrieval.retrieval_validation_audit import OTHER, SMART


def pair_batches(size, seed, epoch, batch_size):
    order = np.random.default_rng(np.random.SeedSequence([seed, epoch])).permutation(size)
    batches = list(np.split(order, np.arange(batch_size, size, batch_size)))
    if len(batches[-1]) == 1:
        tail = batches.pop()
        batches[-1] = np.concatenate((batches[-1], tail))
    return batches


class SMRTnet:
    def __init__(self, data, pairs, seed, features, mol_weights):
        import dgl
        from dgllife.utils import CanonicalAtomFeaturizer, CanonicalBondFeaturizer, smiles_to_bigraph
        from rna_model_runtime.runtime import Model, MolTranBertTokenizer
        from retrieval.encoders import SMRTnetEncoders
        from retrieval.reranker import SMRTnetFusionHead
        from smrtnet.model import SmrtNet

        self.seed, self.pairs, self.dgl = seed, pairs, dgl
        self.features = features
        assets = REPO / "model_distribution/rna_compound_model_epoch20_v1_r2/assets"
        self.tokenizer = MolTranBertTokenizer(str(assets / "mol_vocab.txt"))
        cfg = json.loads((assets / "model_config.json").read_text())
        cfg.update(cuda=0, lm_rna_config=str(REPO / "LM_RNA/parameters.json"),
                   lm_rna_model=str(next((REPO / "LM_RNA/model_state_dict").glob("*/*/LMmodel.pt"))),
                   lm_mol_model=str(mol_weights))
        self.model = SmrtNet(SimpleNamespace(**cfg)).cuda()
        self.encoders = SMRTnetEncoders(self.model, Path(cfg["lm_rna_model"]))
        # Keep the inference view over exactly the same MDF parameters.
        trainable = [p for p in self.model.parameters() if p.requires_grad]
        self.head = SMRTnetFusionHead(self.model).cuda()
        for parameter in trainable:
            parameter.requires_grad_(True)
        self.optimizer = torch.optim.Adam(trainable, lr=1e-4, weight_decay=1e-6, fused=True)
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, lambda epoch: 1 + 7 * min(epoch, 100) / 100)
        self.compounds = data["compounds"]
        node, edge = CanonicalAtomFeaturizer(), CanonicalBondFeaturizer(self_loop=True)
        self.graphs = [smiles_to_bigraph(s, add_self_loop=True, node_featurizer=node, edge_featurizer=edge)
                       for s in self.compounds]
        if any(g is None or "h" not in g.ndata for g in self.graphs):
            raise ValueError("SMRTnet graph preprocessing did not cover all compounds")
        self.rna = tuple(torch.cat(values).cuda() for values in zip(*(Model._rna_inputs(*r) for r in data["rnas"])))
        self.fixed_maps = []
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            for module in self.model.blocks.modules():
                if isinstance(getattr(module, "omega", None), torch.Tensor):
                    from smrtnet.fast_transformers.feature_maps.fourier_features import orthogonal_random_matrix_
                    fixed = torch.empty(module.omega.shape, dtype=module.omega.dtype, device="cpu")
                    if module.orthogonal:
                        orthogonal_random_matrix_(fixed)
                    else:
                        fixed.normal_()
                    self.fixed_maps.append((module, fixed.cuda()))

    def compound_inputs(self, ids):
        graph = self.dgl.batch([self.graphs[i] for i in ids]).to("cuda")
        tokens = self.tokenizer.batch_encode_plus([self.compounds[i] for i in ids], padding=True, add_special_tokens=True)
        return graph, *(torch.as_tensor(tokens[key], device="cuda") for key in ("input_ids", "attention_mask"))

    @contextmanager
    def fixed_evaluation(self):
        self.encoders.eval()
        self.head.eval()
        saved = [(module, module.omega.clone(), module.new_feature_map) for module, _ in self.fixed_maps]
        try:
            for module, fixed in self.fixed_maps:
                module.omega.copy_(fixed)
                module.new_feature_map = lambda: None
            yield
        finally:
            for module, omega, hook in saved:
                module.omega.copy_(omega)
                module.new_feature_map = hook

    def epoch(self, epoch):
        self.model.train()
        total = torch.zeros((), device="cuda")
        counts = np.zeros(2, dtype=np.int64)
        batch_size = 32
        for step, idx in enumerate(pair_batches(len(self.pairs), self.seed, epoch, batch_size), 1):
            compounds, rnas, labels = self.pairs[idx].T
            counts += np.bincount(labels, minlength=2)
            self.optimizer.zero_grad(set_to_none=True)
            logits = self.model(*self.compound_inputs(compounds), *(x[rnas] for x in self.rna)).reshape(-1)
            truth = torch.as_tensor(labels, device="cuda", dtype=logits.dtype)
            loss = F.binary_cross_entropy_with_logits(logits, truth, pos_weight=logits.new_tensor(2.))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5., error_if_nonfinite=True)
            self.optimizer.step()
            total += loss.detach() * len(idx)
            if step % 100 == 0:
                print(f"epoch={epoch} batch={step}", flush=True)
        self.scheduler.step()
        return float(total / len(self.pairs)), int(counts[1]), int(counts[0])

    @torch.inference_mode()
    def score(self, ids, verify=False, save_features=False):
        compound_ids = np.arange(len(self.compounds)) if save_features else np.asarray(ids)
        with self.fixed_evaluation():
            rnas = torch.cat([self.encoders.encode_rna(*(x[i:i + 128] for x in self.rna)).concatenated
                              for i in range(0, len(self.rna[0]), 128)])
            compounds = torch.cat([self.encoders.encode_compound(*self.compound_inputs([i])).concatenated
                                   for i in compound_ids])
            if verify:
                n = 16
                direct = self.model(*self.compound_inputs([compound_ids[0]] * n),
                                    *(x[:n] for x in self.rna)).reshape(-1)
                fast = self.head(rnas[:n], compounds[:1].expand(n, -1))
                torch.testing.assert_close(direct, fast, rtol=2e-4, atol=3e-5)
            if save_features:
                np.savez(self.features, rna=rnas.cpu().numpy(), compound=compounds.cpu().numpy(),
                         rna_ids=np.arange(len(rnas)), compound_ids=compound_ids)
                compounds = compounds[np.asarray(ids)]
            scores = [torch.cat([self.head(chunk, c.expand_as(chunk)) for chunk in rnas.split(1024)]).cpu().numpy()
                      for c in compounds]
        return np.stack(scores)


class SMARTBind:
    def __init__(self, data, pairs, seed):
        import train_smartbind_cv as native

        self.native, self.seed = native, seed
        self.model = native.fresh_model(seed)
        cache = native.load_cache(SMART, torch)
        seq = cache["sequences"]
        sequence_ids = {s: i for i, s in enumerate(seq)}
        self.expand = torch.tensor([sequence_ids[s] for s, _ in data["rnas"]], device="cuda")
        self.pairs = pairs.copy()
        self.pairs[:, 1] = self.expand.cpu().numpy()[self.pairs[:, 1]]
        self.prefix, self.fp2 = cache["prefix"].cuda(), cache["fp2"].cuda()
        hyper = native.HYPER
        self.optimizers = [
            torch.optim.AdamW(layer.parameters(), lr=lr, weight_decay=hyper["weight_decay"], fused=True)
            for layer, lr in ((self.model.rna_featurizer, hyper["head_lr"]),
                              (self.model.smol_featurizer, hyper["head_lr"]),
                              (self.model.rna_fm_model.layers[-1], hyper["rnafm_lr"]))
        ]

    def epoch(self, epoch):
        self.model.train()
        total = torch.zeros((), device="cuda")
        counts = np.zeros(2, dtype=np.int64)
        for idx in pair_batches(len(self.pairs), self.seed, epoch, 24):
            c, s, y = self.pairs[idx].T
            counts += np.bincount(y, minlength=2)
            for optimizer in self.optimizers:
                optimizer.zero_grad(set_to_none=True)
            unique, inverse = np.unique(s, return_inverse=True)
            base = self.native.last_features(self.model, self.prefix[unique])
            rna = self.model.rna_featurizer(base[inverse])
            compound = self.model.smol_featurizer(self.fp2[c])
            logits = F.cosine_similarity(rna, compound)
            loss = F.binary_cross_entropy_with_logits(logits, torch.as_tensor(y, device="cuda", dtype=logits.dtype))
            loss.backward()
            for optimizer in self.optimizers:
                torch.nn.utils.clip_grad_norm_(optimizer.param_groups[0]["params"], .1, error_if_nonfinite=True)
                optimizer.step()
            total += loss.detach() * len(idx)
        return float(total / len(self.pairs)), int(counts[1]), int(counts[0])

    def score(self, ids, verify=False):
        scores = self.native.full_scores(self.model, self.prefix, self.fp2, self.expand, torch)
        if verify and (scores.shape[0] != len(self.fp2) or not np.isfinite(scores).all()):
            raise ValueError("SMARTBind returned an invalid score catalogue")
        return scores[np.asarray(ids)]


class ModelC:
    def __init__(self, data, pairs, seed, features):
        from retrieval.dataset import prepare_interaction_dataset, read_interactions
        from retrieval.local_encoder import LocalBiEncoder
        from retrieval.local_graph import DenseGraphs, load_cache

        with np.load(features) as item:
            np.testing.assert_array_equal(item["rna_ids"], np.arange(len(data["rnas"])))
            np.testing.assert_array_equal(item["compound_ids"], np.arange(len(data["compounds"])))
            self.rna = torch.from_numpy(item["rna"]).cuda()
            self.compounds = torch.from_numpy(item["compound"]).cuda()
        self.seed = seed
        self.model = LocalBiEncoder(seed=seed, condition="C").cuda()
        prepared = prepare_interaction_dataset(read_interactions(REPO / "data/SMRTnet_data.txt"))
        cache = load_cache(REPO / "retrieval/runs/local_structure_audit/graphs.pt", prepared)
        self.graph = DenseGraphs.from_graphs(cache["graphs"]).to("cuda")
        mask = np.full((len(self.compounds), len(self.rna)), -1, dtype=np.int8)
        c, r, y = pairs.T
        mask[c, r] = y
        self.labels = torch.from_numpy(mask).cuda()
        self.ids = np.unique(c)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=.001, weight_decay=.0001)

    def epoch(self, epoch):
        from retrieval.losses import masked_per_positive_info_nce

        self.model.train()
        order = np.random.default_rng(np.random.SeedSequence([self.seed, epoch, 11])).permutation(self.ids)
        losses = []
        counts = torch.zeros(2, dtype=torch.int64, device="cuda")
        for offset in range(0, len(order), 2):
            ids = order[offset:offset + 2]
            self.optimizer.zero_grad(set_to_none=True)
            # Rows outside this batch's labelled mask have no loss or gradient.
            keep = (self.labels[ids] >= 0).any(dim=0)
            labels = self.labels[ids][:, keep]
            counts += torch.stack(((labels == 0).sum(), (labels == 1).sum()))
            compound = self.model.encode_compound(self.compounds[ids])
            base = self.model.rna_projection(self.rna[keep])
            with torch.random.fork_rng(devices=[0]):
                local = self.model.local_encoder(self.graph.subset(keep))
            rna = F.normalize(base + self.model.alpha * self.model.fusion_projection(local), dim=-1)
            loss = masked_per_positive_info_nce(self.model.scores(compound, rna), labels == 1, labels == 0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1., error_if_nonfinite=True)
            self.optimizer.step()
            losses.append(loss.detach())
        return float(torch.stack(losses).mean()), int(counts[1]), int(counts[0])

    @torch.inference_mode()
    def score(self, ids, verify=False):
        self.model.eval()
        rna = torch.cat([self.model.encode_rna(self.rna[i:i + 128], self.graph.subset(slice(i, i + 128)))
                         for i in range(0, len(self.rna), 128)])
        compounds = self.model.encode_compound(self.compounds[np.asarray(ids)])
        return (compounds @ rna.T).cpu().numpy()
