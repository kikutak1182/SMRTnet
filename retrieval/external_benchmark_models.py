"""Scheduled model workers for the fixed external-benchmark protocol."""
from __future__ import annotations

import csv
import gc
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from retrieval.external_benchmark import (
    REPO, OTHER, COMPARATOR, METHODS, SEEDS, read_json, dump, sha, read_tsv,
)
from retrieval.retrieval_validation_audit import catalogue


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def cpu_state(model):
    return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}


def atomic_save(value, path):
    temporary = Path(path).with_suffix(".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def training_features():
    """All original compounds, with the unchanged, audited CV1 frozen backbone."""
    data = catalogue()
    primary = REPO / "retrieval/runs/local_features/fold1/features.npz"
    secondary = REPO / "retrieval/runs/local_cv/test/fold1_test_features.npz"
    meta = read_json(primary.with_name("manifest.json"))
    if (meta["feature_sha256"] != sha(primary) or
            meta["backbone_sha256"] != sha(REPO / "results/SMRTnet_model/SMRTnet_cv1.pth")):
        raise ValueError("Unverified fixed-backbone training features")
    compound = np.full((len(data["compounds"]), 256), np.nan, dtype=np.float32)
    with np.load(primary) as values:
        np.testing.assert_array_equal(values["rna_ids"], np.arange(len(data["rnas"])))
        rnas = values["rna"].copy()
        compound[values["compound_ids"]] = values["compound"]
    with np.load(secondary) as values:
        if np.isfinite(compound[values["compound_ids"]]).any():
            raise ValueError("Previously held-out feature IDs overlap cached train/validation IDs")
        compound[values["compound_ids"]] = values["compound"]
    if not np.isfinite(compound).all():
        raise ValueError("Incomplete full-source compound features")
    return data, torch.from_numpy(rnas).cuda(), torch.from_numpy(compound).cuda()


class ModelC:
    def __init__(self, seed):
        from retrieval.local_encoder import LocalBiEncoder
        from retrieval.local_graph import DenseGraphs
        self.seed = seed
        self.data, self.rf, self.cf = training_features()
        self.model = LocalBiEncoder(seed=seed, condition="C").cuda()
        cache = torch.load(REPO / "retrieval/runs/local_structure_audit/graphs.pt", map_location="cpu", weights_only=False)
        if len(cache["graphs"]) != len(self.rf):
            raise ValueError("Wrong training graph coverage")
        self.graph = DenseGraphs.from_graphs(cache["graphs"]).to("cuda")
        self.positive = torch.zeros((len(self.cf), len(self.rf)), dtype=torch.bool, device="cuda")
        for cid, ids in self.data["positive"].items():
            self.positive[cid, sorted(ids)] = True
        self.optimizers = [torch.optim.AdamW(self.model.parameters(), lr=.001, weight_decay=.0001)]

    def state(self):
        return cpu_state(self.model)

    def restore(self, state):
        self.model.load_state_dict(state, strict=True)

    @torch.no_grad()
    def probe(self):
        self.model.eval()
        rna = self.model.encode_rna(self.rf[:4], self.graph.subset(torch.arange(4, device="cuda")))
        mol = self.model.encode_compound(self.cf[:4])
        return (rna * mol).sum(-1).cpu().numpy()

    def epoch(self, epoch):
        from retrieval.losses import masked_per_positive_info_nce
        self.model.train()
        order = np.random.default_rng(np.random.SeedSequence([self.seed, epoch, 11])).permutation(len(self.cf))
        losses = []
        for start in range(0, len(order), 2):
            ids = torch.as_tensor(order[start:start + 2], device="cuda")
            self.optimizers[0].zero_grad(set_to_none=True)
            compound = self.model.encode_compound(self.cf[ids])
            base = self.model.rna_projection(self.rf)
            with torch.random.fork_rng(devices=[0]):
                local = self.model.local_encoder(self.graph)
            rna = F.normalize(base + self.model.alpha * self.model.fusion_projection(local), dim=-1)
            pos = self.positive[ids]
            loss = masked_per_positive_info_nce(self.model.scores(compound, rna), pos, ~pos)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite Model C loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1., error_if_nonfinite=True)
            self.optimizers[0].step()
            losses.append(float(loss.detach()))
        return float(np.mean(losses))


class Comparator:
    def __init__(self, method, seed):
        from retrieval.comparator_experiment import check_protocol
        from retrieval.comparator_models import build_adapter
        check_protocol(COMPARATOR)
        self.seed = seed
        self.adapter = build_adapter(COMPARATOR, method, "cuda")
        # This instance alone changes from a CV subset to the complete source.
        self.adapter.training_pairs = lambda _fold: self.adapter.pairs
        self.model = self.adapter.model
        self.optimizers = [self.adapter.optimizer]

    def state(self):
        return cpu_state(self.model)

    def restore(self, state):
        self.model.load_state_dict(state, strict=True)
        self.adapter.invalidate()

    @torch.no_grad()
    def probe(self):
        self.model.eval()
        return self.adapter.direct(self.adapter.pairs[:4]).cpu().numpy()

    def epoch(self, epoch):
        return self.adapter.train_epoch(1, self.seed, epoch)


class SMARTBind:
    def __init__(self, seed):
        sys.path.insert(0, str(OTHER / "scripts"))
        import train_smartbind_cv as native
        self.native, self.seed = native, seed
        self.model = native.fresh_model(seed)
        self.cache = native.load_cache(OTHER / "artifacts/smartbind_cv5_200_constant_20261015", torch)
        self.prefix, self.fp2 = self.cache["prefix"].cuda(), self.cache["fp2"].cuda()
        self.rng = np.random.default_rng(seed)
        rows, compounds, _, sequences, _ = native.catalogue()
        ci, si = {s:i for i,s in enumerate(compounds)}, {s:i for i,s in enumerate(sequences)}
        positive, known, zeros = [], {}, {}
        for smiles, sequence, _, label in rows:
            cid, sid = ci[smiles], si[sequence]
            if label == "1":
                positive.append((cid, sid))
                known.setdefault(sid, set()).add(cid)
            else:
                zeros.setdefault(sid, set()).add(cid)
        self.positive = np.asarray(positive, dtype=np.int64)
        self.known = torch.zeros((len(compounds), len(sequences)), dtype=torch.bool, device="cuda")
        for cid,sid in positive:
            self.known[cid,sid] = True
        self.negative = {sid:np.array(sorted(set(range(len(compounds))) - ids), dtype=np.int64) for sid,ids in known.items()}
        self.explicit = {sid:np.array(sorted(zeros.get(sid,set()) - known[sid]), dtype=np.int64) for sid in known}
        hyper = native.HYPER
        self.optimizers = [torch.optim.AdamW(module.parameters(), lr=lr, weight_decay=hyper["weight_decay"], fused=True)
            for module,lr in ((self.model.rna_featurizer, hyper["head_lr"]),
                              (self.model.smol_featurizer, hyper["head_lr"]),
                              (self.model.rna_fm_model.layers[-1], hyper["rnafm_lr"]))]

    def state(self):
        return self.native.snapshot(self.model)

    def restore(self, state):
        self.native.restore(self.model, state)

    @torch.no_grad()
    def probe(self):
        self.model.eval()
        rna = F.normalize(self.model.rna_featurizer(self.native.last_features(self.model, self.prefix[:4])), dim=-1)
        mol = F.normalize(self.model.smol_featurizer(self.fp2[:4]), dim=-1)
        return (rna * mol).sum(-1).cpu().numpy()

    def epoch(self, epoch):
        model, native = self.model, self.native
        model.train()
        order = self.rng.permutation(len(self.positive))
        batches = [order[i:i + 24] for i in range(0, len(order), 24)]
        if len(batches[-1]) == 1:
            batches[-2] = np.concatenate([batches[-2], batches[-1]])
            batches.pop()
        total, count = 0., 0
        for indices in batches:
            batch = self.positive[indices]
            cids, sids = batch[:,0], batch[:,1]
            unique, inverse = np.unique(sids, return_inverse=True)
            negative = []
            for sid in sids:
                general = self.negative[int(sid)]
                hard = self.explicit[int(sid)]
                negative.append(np.concatenate([self.rng.choice(general, 48, replace=True),
                    self.rng.choice(hard if len(hard) else general, 24, replace=True)]))
            nt = torch.tensor(np.stack(negative), device="cuda")
            ct, st = torch.tensor(cids, device="cuda"), torch.tensor(unique, device="cuda")
            if self.known[nt, torch.tensor(sids, device="cuda")[:,None]].any():
                raise ValueError("Known training positive sampled as negative")
            for optimizer in self.optimizers:
                optimizer.zero_grad(set_to_none=True)
            base = native.last_features(model, self.prefix[st])
            anchor = F.normalize(model.rna_featurizer(base[torch.tensor(inverse, device="cuda")]), dim=-1)
            decoy = F.normalize(model.rna_featurizer(base), dim=-1) if len(unique) > 1 else None
            features = self.fp2[torch.cat([ct[:,None], nt], dim=1)]
            ligands = F.normalize(native.grouped_projection(model.smol_featurizer, features), dim=-1)
            pos = (anchor * ligands[:,0]).sum(-1)
            neg = (anchor[:,None] * ligands[:,1:]).sum(-1)
            ligand_loss = torch.relu(.6 + torch.sigmoid(neg) - torch.sigmoid(pos[:,None])).mean(1)
            if decoy is not None:
                similarity = ligands[:,0] @ decoy.T
                mask = ~self.known[ct[:,None], st[None,:]]
                rna_loss = (torch.relu(.6 + torch.sigmoid(similarity) - torch.sigmoid(pos[:,None])) * mask).sum(1) / mask.sum(1).clamp_min(1)
            else:
                rna_loss = torch.zeros_like(ligand_loss)
            loss = ((ligand_loss + rna_loss) / 2).mean()
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite SMARTBind loss")
            loss.backward()
            for module in (model.rna_featurizer, model.smol_featurizer, model.rna_fm_model.layers[-1]):
                torch.nn.utils.clip_grad_norm_(module.parameters(), .1, error_if_nonfinite=True)
            for optimizer in self.optimizers:
                optimizer.step()
            total += float(loss.detach()) * len(indices)
            count += len(indices)
        if count != len(self.positive):
            raise ValueError("SMARTBind lost training positives")
        return total / count


def build(method, seed):
    seed_all(seed)
    return ModelC(seed) if method == "model_c" else SMARTBind(seed) if method == "smartbind" else Comparator(method, seed)


def pilot(root, method, task, protocol):
    directory = root / method
    directory.mkdir(exist_ok=True)
    trainer = build(method, 42)
    initial = trainer.probe()
    started = time.monotonic()
    loss = trainer.epoch(1)
    expected = trainer.probe()
    if not np.isfinite(expected).all() or np.array_equal(initial, expected):
        raise ValueError("Pilot produced invalid or unchanged outputs")
    path = directory / "pilot.pt"
    atomic_save(trainer.state(), path)
    del trainer
    gc.collect()
    torch.cuda.empty_cache()
    fresh = build(method, 42)
    fresh.restore(torch.load(path, map_location="cpu", weights_only=False))
    actual = fresh.probe()
    np.testing.assert_allclose(actual, expected, rtol=3e-5, atol=3e-5)
    dump(directory / "pilot.json", dict(status="passed", method=method, train_epoch_loss=loss,
        full_source_epoch=True, checkpoint_reload=True, max_reload_error=float(np.max(np.abs(actual - expected))),
        elapsed_seconds=time.monotonic() - started, protocol_sha256=sha(root / "protocol.json"),
        job_id=__import__("os").environ["JOB_ID"], gpu=torch.cuda.get_device_name()))


def worker(root, method, task, protocol):
    if not 1 <= task <= len(SEEDS):
        raise ValueError("Training task must be 1..3")
    pilot_report = read_json(root / method / "pilot.json")
    if pilot_report["status"] != "passed" or pilot_report["protocol_sha256"] != sha(root / "protocol.json"):
        raise ValueError("Successful pilot required")
    seed, epochs = SEEDS[task - 1], protocol["budgets"][method]["epochs"]
    directory = root / method / f"seed{seed}"
    if (directory / "training.json").exists():
        raise FileExistsError("Completed training already exists")
    directory.mkdir(exist_ok=True)
    trainer = build(method, seed)
    history, start_epoch = [], 1
    latest = directory / "latest.pt"
    if latest.exists():
        saved = torch.load(latest, map_location="cpu", weights_only=False)
        if saved["protocol_sha256"] != sha(root / "protocol.json"):
            raise ValueError("Resume checkpoint has a different protocol")
        trainer.restore(saved["state"])
        for optimizer,state in zip(trainer.optimizers, saved["optimizers"]):
            optimizer.load_state_dict(state)
        random.setstate(saved["random"])
        np.random.set_state(saved["numpy"])
        torch.set_rng_state(saved["torch"])
        torch.cuda.set_rng_state_all(saved["cuda"])
        if hasattr(trainer, "rng"):
            trainer.rng.bit_generator.state = saved["generator"]
        history, start_epoch = saved["history"], saved["epoch"] + 1
    started = time.monotonic()
    for epoch in range(start_epoch, epochs + 1):
        loss = trainer.epoch(epoch)
        history.append(dict(epoch=epoch, train_loss=loss, elapsed_seconds=time.monotonic() - started))
        dump(directory / "history.json", history)
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            value = dict(state=trainer.state(), optimizers=[o.state_dict() for o in trainer.optimizers],
                random=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all(), generator=trainer.rng.bit_generator.state if hasattr(trainer, "rng") else None,
                epoch=epoch, history=history, protocol_sha256=sha(root / "protocol.json"))
            atomic_save(value, latest)
            print(f"{method} seed={seed} epoch={epoch}/{epochs} loss={loss:.6f}", flush=True)
    probe = trainer.probe()
    final = directory / "final.pt"
    atomic_save(dict(state=trainer.state(), epoch=epochs, seed=seed, method=method,
        protocol_sha256=sha(root / "protocol.json")), final)
    del trainer
    gc.collect()
    torch.cuda.empty_cache()
    fresh = build(method, seed)
    fresh.restore(torch.load(final, map_location="cpu", weights_only=False)["state"])
    np.testing.assert_allclose(fresh.probe(), probe, rtol=3e-5, atol=3e-5)
    dump(directory / "training.json", dict(status="passed", method=method, seed=seed, epochs=epochs,
        full_source_rows=24687, full_source_compounds=341, test_used_for_selection=False,
        fixed_epoch_budget=True, fresh_checkpoint_reload=True, checkpoint_sha256=sha(final),
        protocol_sha256=sha(root / "protocol.json"), elapsed_seconds=time.monotonic() - started,
        job_id=__import__("os").environ["JOB_ID"]))


def features(root, method, task, protocol):
    """Extract unlabeled test windows with each public fold's frozen encoders."""
    for name in METHODS:
        pilot_report = read_json(root / name / "pilot.json")
        if pilot_report["status"] != "passed" or pilot_report["protocol_sha256"] != sha(root / "protocol.json"):
            raise ValueError(f"Feature extraction requires a successful pilot: {name}")
    from rna_retrieval import ModelBundle
    from rna_retrieval.records import RNARecord
    from retrieval.compare_epochs import collect_features
    from retrieval.reranker import SMRTnetFusionHead
    if not 1 <= task <= 5:
        raise ValueError("Feature task must be public fold 1..5")
    directory = root / "features" / f"fold{task}"
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "verification.json").exists():
        raise FileExistsError("Feature stage already complete")
    test = read_json(root / "data/test_catalogue.json")
    bundle = ModelBundle.load(REPO / "model_distribution/rna_compound_model_epoch20_v1_r2", device="cuda:0")
    bundle.verify()
    backend = bundle._backend
    path = REPO / f"results/SMRTnet_model/SMRTnet_cv{task}.pth"
    state = torch.load(path, map_location="cpu", weights_only=False)
    backend._backbone.load_state_dict(state.get("state_dict", state), strict=True)
    backend._freeze_molformer_random_features()
    backend._backbone.requires_grad_(False).eval()
    records = [RNARecord(f"window_{i:06d}", sequence, structure) for i,(sequence,structure) in enumerate(test["windows"])]
    rnas = collect_features(backend._rna_projection, bundle.rna_encoder.encode, records, 128, f"external fold{task} RNA")
    compounds = collect_features(backend._compound_projection, bundle.compound_encoder.encode, test["compounds"], 32, f"external fold{task} compounds")
    np.savez(directory / "encoders.npz", rna=rnas, compound=compounds)
    head = SMRTnetFusionHead(backend._backbone).cuda().eval()
    rf, cf = torch.from_numpy(rnas).cuda(), torch.from_numpy(compounds).cuda()
    scores = []
    with torch.no_grad():
        for row in test["pairs"]:
            values = []
            for start in range(0, len(row["window_ids"]), 128):
                ids = row["window_ids"][start:start + 128]
                mol = cf[row["compound_id"]][None].expand(len(ids), -1)
                values.append(head(rf[ids], mol).sigmoid().cpu().numpy())
            scores.append(np.concatenate(values))
    flattened = np.concatenate(scores)
    if not np.isfinite(flattened).all():
        raise ValueError("Nonfinite SMRTnet reference scores")
    np.save(directory / "window_probabilities.npy", flattened)
    dump(directory / "verification.json", dict(status="passed", fold=task, backbone_sha256=sha(path),
        protocol_sha256=sha(root / "protocol.json"), windows=len(rnas), compounds=len(compounds),
        window_occurrences=len(flattened), files={str(p):sha(p) for p in
            (directory / "encoders.npz", directory / "window_probabilities.npy")}))


def feature_check(root, fold):
    directory = root / "features" / f"fold{fold}"
    report = read_json(directory / "verification.json")
    if report["status"] != "passed" or report["protocol_sha256"] != sha(root / "protocol.json"):
        raise ValueError("Unverified external SMRTnet features")
    for path,digest in report["files"].items():
        if sha(path) != digest:
            raise ValueError(f"External features changed: {path}")
    return directory


def pair_metrics(labels, scores):
    from sklearn.metrics import roc_auc_score, average_precision_score
    labels, scores = np.asarray(labels, dtype=int), np.asarray(scores)
    if scores.shape != labels.shape or not np.isfinite(scores).all():
        raise ValueError("Incomplete/nonfinite test scores")
    if set(labels.tolist()) != {0,1}:
        return dict(pairs=len(labels), positive=int(labels.sum()), auroc=None, average_precision=None,
                    prevalence=float(labels.mean()) if len(labels) else None)
    return dict(pairs=len(labels), positive=int(labels.sum()), auroc=float(roc_auc_score(labels,scores)),
                average_precision=float(average_precision_score(labels,scores)), prevalence=float(labels.mean()))


def save_scores(root, directory, values, *, method, seed=None, checkpoint=None):
    test = read_json(root / "data/test_catalogue.json")
    lengths = [len(r["window_ids"]) for r in test["pairs"]]
    values = np.asarray(values)
    if values.shape != (sum(lengths),) or not np.isfinite(values).all():
        raise ValueError("Window coverage mismatch")
    boundaries = np.cumsum([0,*lengths])
    scores = np.array([values[start:stop].max() for start,stop in zip(boundaries[:-1],boundaries[1:])])
    labels = np.array([r["label"] for r in test["pairs"]])
    unseen = np.array([r["unseen_compound"] for r in test["pairs"]])
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "test_scores.npz"
    np.savez_compressed(path, scores=scores, window_scores=values, boundaries=boundaries,
        labels=labels, pair_ids=np.array([r["pair_id"] for r in test["pairs"]]), unseen_compound=unseen)
    dump(directory / "test.json", dict(status="passed", method=method, seed=seed,
        protocol_sha256=sha(root / "protocol.json"), checkpoint_sha256=sha(checkpoint) if checkpoint else None,
        scores_sha256=sha(path), all_clean_pairs=pair_metrics(labels,scores),
        unseen_compounds=pair_metrics(labels[unseen],scores[unseen]), parent_aggregation="maximum over all 31nt windows"))


def reference(root, method, task, protocol):
    files = [feature_check(root,fold) / "window_probabilities.npy" for fold in range(1,6)]
    scores = np.median(np.stack([np.load(path) for path in files]), axis=0)
    save_scores(root, root / "smrtnet", scores, method="smrtnet_public_ensemble")


def rnasmol_inputs(root, adapter, test):
    from rdkit import Chem
    from torch_geometric.data import Data
    from retrieval.comparator_experiment import load_module
    path = COMPARATOR / "sources/rnasmol_author/rnasmol/preprocessing.py"
    original_argv = sys.argv
    try:
        sys.argv = [str(path), "external_fixed_test"]
        native = load_module("external_rnasmol_preprocessing", path)
    finally:
        sys.argv = original_argv
    graphs = []
    for smiles in test["compounds"]:
        molecule = Chem.MolFromSmiles(smiles)
        features,_,adjacency = native.mol_to_graph(molecule)
        ppr = native.get_top_k_matrix(native.get_ppr_matrix(adjacency,alpha=.1),k=5)
        a,b = np.where(ppr > 0)
        graphs.append(Data(x=torch.tensor(np.asarray(features),dtype=torch.float32),
            edge_index=torch.tensor(np.stack([a,b]),dtype=torch.long),edge_attr=torch.tensor(ppr[a,b],dtype=torch.float32)))
    folded = read_json(root / "data/rnasmol_folded.json")
    tokens = torch.zeros((len(test["windows"]),500),dtype=torch.long)
    for i,(sequence,_) in enumerate(test["windows"]):
        value = "".join(base.lower() if structure == "." else base.upper()
                        for base,structure in zip(sequence.replace("U","T"),folded[sequence]))
        tokens[i,:31] = torch.tensor(native.seqs2int(value))
    adapter.graphs, adapter.tokens = graphs,tokens.cuda()
    adapter.invalidate()


def deeprna_inputs(adapter, test):
    from rdkit import Chem
    from retrieval.comparator_experiment import load_module
    import fm
    alphabet = fm.Alphabet.from_architecture("roberta_large", theme="rna")
    _,_,tokens = alphabet.get_batch_converter()([(str(i),q) for i,(q,_) in enumerate(test["windows"])])
    loader = load_module("external_molebert_loader", COMPARATOR / "sources/molebert/loader.py")
    adapter.tokens = tokens.cuda()
    adapter.graphs = [loader.mol_to_graph_data_obj_simple(Chem.MolFromSmiles(s)) for s in test["compounds"]]
    adapter.invalidate()


def deep_cache(adapter):
    """Native frozen-embedding evaluation, with dynamic test catalogue sizes."""
    from torch_geometric.data import Batch
    model = adapter.model
    model.eval()
    unique,inverse = torch.unique(adapter.tokens,dim=0,return_inverse=True)
    encoded = []
    with torch.no_grad():
        for tokens in unique.split(64):
            rna = model.rna_embedding(tokens,repr_layers=[12])["representations"][12]
            rna = model.relu(model.rna_linear2(model.relu(model.rna_linear(rna))))
            mask = (tokens >= 4) & (tokens <= 7)
            rna = rna * mask.unsqueeze(-1)
            guide = rna.sum(1,keepdim=True) / mask.sum(1,keepdim=True).unsqueeze(-1).clamp(min=1)
            encoded.append(torch.cat([guide,rna],1))
        compounds = []
        for graph in adapter.graphs:
            batch = Batch.from_data_list([graph]).to("cuda")
            _,nodes = model.compound_embedding(batch.x,batch.edge_index,batch.edge_attr,batch.batch)
            nodes = model.relu(model.compound_linear2(model.relu(model.compound_linear(nodes))))
            compounds.append(torch.cat([nodes.mean(0,keepdim=True),nodes],0))
        mask = (adapter.tokens >= 4) & (adapter.tokens <= 7)
        masks = torch.cat([torch.ones((len(mask),1),dtype=torch.bool,device="cuda"),mask],1)
        adapter.eval_cache = torch.cat(encoded)[inverse],compounds,masks
    return adapter.eval_cache


def score(root, method, task, protocol):
    seed = SEEDS[task - 1]
    directory = root / method / f"seed{seed}"
    report = read_json(directory / "training.json")
    checkpoint = directory / "final.pt"
    if report["status"] != "passed" or report["checkpoint_sha256"] != sha(checkpoint):
        raise ValueError("Unverified final checkpoint")
    trainer = build(method,seed)
    trainer.restore(torch.load(checkpoint,map_location="cpu",weights_only=False)["state"])
    test = read_json(root / "data/test_catalogue.json")
    values = []
    trainer.model.eval()
    if method == "model_c":
        from torch_geometric.data import Batch
        from retrieval.local_graph import build_graph
        with np.load(feature_check(root,1) / "encoders.npz") as data:
            rf,cf = torch.from_numpy(data["rna"]).cuda(),torch.from_numpy(data["compound"]).cuda()
        with torch.no_grad():
            rnas = []
            for start in range(0,len(rf),128):
                graphs = [build_graph(q,s,i) for i,(q,s) in enumerate(test["windows"][start:start + 128])]
                batch = Batch.from_data_list(graphs).to("cuda")
                rnas.append(trainer.model.encode_rna(rf[start:start + 128],batch))
            rnas = torch.cat(rnas)
            compounds = torch.cat([trainer.model.encode_compound(row[None]) for row in cf])
            for row in test["pairs"]:
                values.append((rnas[row["window_ids"]] @ compounds[row["compound_id"]]).cpu().numpy())
    elif method == "smartbind":
        from smartbind.preprocess import convert_smiles_to_pf2
        sequences = sorted({q for q,_ in test["windows"]})
        index = {q:i for i,q in enumerate(sequences)}
        with torch.no_grad():
            rnas = []
            for start in range(0,len(sequences),64):
                _,_,tokens = trainer.model.batch_converter([(str(i),q) for i,q in enumerate(sequences[start:start + 64])])
                features = trainer.model.rna_fm_model(tokens.cuda(),repr_layers=[12])["representations"][12][:,1:-1].mean(1)
                rnas.append(F.normalize(trainer.model.rna_featurizer(features),dim=-1))
            rnas = torch.cat(rnas)
            fingerprint = torch.tensor(np.array([convert_smiles_to_pf2(s) for s in test["compounds"]],dtype=np.float32),device="cuda")
            compounds = F.normalize(trainer.model.smol_featurizer(fingerprint),dim=-1)
            for row in test["pairs"]:
                ids = [index[test["windows"][i][0]] for i in row["window_ids"]]
                values.append((rnas[ids] @ compounds[row["compound_id"]]).cpu().numpy())
    else:
        adapter = trainer.adapter
        if method == "rnasmol":
            rnasmol_inputs(root,adapter,test)
        else:
            deeprna_inputs(adapter,test)
            deep_cache(adapter)
        # Check optimized evaluation against the unchanged public full forward,
        # including external molecules and RNA windows, before scoring all pairs.
        check_pairs = np.array([[r["compound_id"],r["window_ids"][0],r["label"]] for r in test["pairs"][:4]])
        with torch.no_grad():
            direct = adapter.direct(check_pairs)
            optimized = adapter.fast_pairs(check_pairs)
            torch.testing.assert_close(direct,optimized,rtol=5e-5,atol=5e-5)
            for row in test["pairs"]:
                parts = []
                for start in range(0,len(row["window_ids"]),16):
                    ids = row["window_ids"][start:start + 16]
                    pairs = np.array([[row["compound_id"],i,0] for i in ids])
                    parts.append(adapter.fast_pairs(pairs).cpu().numpy())
                values.append(np.concatenate(parts))
    save_scores(root,directory,np.concatenate(values),method=method,seed=seed,checkpoint=checkpoint)


def collect(root, method, task, protocol):
    test = read_json(root / "data/test_catalogue.json")
    results = []
    for name in ("smrtnet",*METHODS):
        runs = []
        directories = [root / name] if name == "smrtnet" else [root / name / f"seed{s}" for s in SEEDS]
        for directory in directories:
            report = read_json(directory / "test.json")
            path = directory / "test_scores.npz"
            if report["status"] != "passed" or report["scores_sha256"] != sha(path):
                raise ValueError(f"Unverified test scores: {directory}")
            with np.load(path) as data:
                np.testing.assert_array_equal(data["pair_ids"],[r["pair_id"] for r in test["pairs"]])
                np.testing.assert_array_equal(data["labels"],[r["label"] for r in test["pairs"]])
                reduced = np.maximum.reduceat(data["window_scores"],data["boundaries"][:-1])
                np.testing.assert_array_equal(reduced,data["scores"])
                for subset,mask in (("all_clean_pairs",np.ones(len(test["pairs"]),dtype=bool)),("unseen_compounds",data["unseen_compound"])):
                    actual = pair_metrics(data["labels"][mask],data["scores"][mask])
                    if actual != report[subset]:
                        raise ValueError("Independent metric recomputation differs")
            runs.append(report)
        entry = dict(method=name,runs=runs)
        for subset in ("all_clean_pairs","unseen_compounds"):
            entry[subset] = {key:dict(mean=float(np.mean([r[subset][key] for r in runs])),
                seed_sample_sd=float(np.std([r[subset][key] for r in runs],ddof=1)) if len(runs)>1 else None)
                for key in ("auroc","average_precision") if all(r[subset][key] is not None for r in runs)}
        results.append(entry)
    dump(root / "results.json",dict(status="passed",protocol_sha256=sha(root / "protocol.json"),
        data=read_json(root / "data/manifest.json"),results=results,
        independent_score_and_metric_recomputation=True))
    lines = ["# External SMRTnet benchmark", "", "All source compounds used for refits; fixed validation-derived epoch budgets. SMRTnet is a fixed public ensemble reference.", "", "| Method | AUROC | AP |", "|---|---:|---:|"]
    for result in results:
        m = result["all_clean_pairs"]
        lines.append(f"| {result['method']} | {m['auroc']['mean']:.4f} | {m['average_precision']['mean']:.4f} |")
    lines += ["", f"Clean parent pairs: {len(test['pairs'])}; positive prevalence / AP baseline: {np.mean([r['label'] for r in test['pairs']]):.4f}.",
        "", "See protocol.json for input conditions, exclusions, window aggregation and limitations. This pair-classification evaluation is separate from the earlier 6129-candidate retrieval CV."]
    (root / "report.md").write_text("\n".join(lines)+"\n")
