"""Train independent inductive two-tower models on a single public SMRTnet fold.

No query / candidate interactions occur before the final inner product.
Inputs for the frozen branch are the corresponding fold's SMRTnet features.
"""
from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from retrieval.bidirectional_cv import DEFAULT, save_json
from retrieval.retrieval_validation_audit import ROOT, catalogue, read_json, sha


OUTPUT = ROOT / "runs/dual_inductive_20261216"
SEEDS = (42, 43)
EPOCHS, PATIENCE = 120, 24
HIDDEN, DIM = 192, 128
RECIPES = {
    "mixed": dict(view="both", pool="all", reverse=0., batch=48),
    "masked": dict(view="both", pool="train_positive", reverse=0., batch=48),
    "raw": dict(view="raw", pool="train_positive", reverse=0., batch=48),
    "joint": dict(view="both", pool="all", reverse=.2, batch=128),
}


def chemical_inputs(smiles):
    """Independent chiral atom and pharmacophore count features."""
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator as fg

    gens = [
        fg.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=True),
        fg.GetMorganGenerator(radius=2, fpSize=1024, includeChirality=True,
                              atomInvariantsGenerator=fg.GetMorganFeatureAtomInvGen()),
    ]
    mols = [Chem.MolFromSmiles(s) for s in smiles]
    if not mols or any(m is None or m.GetNumAtoms() == 0 for m in mols):
        raise ValueError("Expected nonempty valid SMILES")
    blocks = [np.stack([g.GetCountFingerprintAsNumPy(m) for m in mols]) for g in gens]
    return torch.from_numpy(np.sqrt(np.concatenate(blocks, axis=1).astype(np.float32)))


def rna_inputs(rnas):
    """Four fixed k-mer sketches. No corpus fitting or shared statistics."""
    rnas = list(rnas)
    if not rnas or any(len(s) != 31 or len(b) != 31 for s, b in rnas):
        raise ValueError("Expected 31 bases and structure symbols")
    bases = np.array([list(map("AUCG".index, s)) for s, _ in rnas], dtype=np.int64)
    joint = 3 * bases + np.array([list(map(".()".index, b)) for _, b in rnas])
    blocks = []
    for v, k, alphabet in ((bases, 5, 4), (bases, 8, 4), (joint, 3, 12), (joint, 5, 12)):
        n = len(v)
        codes = np.zeros((n, 32 - k), dtype=np.int64)
        for j in range(k):
            codes = codes * alphabet + v[:, j:j+32-k]
        if alphabet ** k > 1024:
            codes = ((codes * 2654435761) >> 22) & 1023
        counts = np.zeros((n, 1024), dtype=np.float32)
        np.add.at(counts, (np.arange(n)[:, None], codes), 1.)
        blocks.append(np.sqrt(counts))
    return torch.from_numpy(np.concatenate(blocks, axis=1))


def views(raw, frozen):
    """Rowwise transforms only, suitable for single-record encoding."""
    x = F.normalize(raw, dim=1)
    z = F.normalize(frozen, dim=1)
    return dict(raw=x * 16, both=torch.cat((x, z), dim=1) * (16 / math.sqrt(2)))


def tower(width):
    return nn.Sequential(nn.Dropout(.12), nn.Linear(width, HIDDEN), nn.LayerNorm(HIDDEN),
                         nn.GELU(), nn.Dropout(.15), nn.Linear(HIDDEN, DIM), nn.LayerNorm(DIM))


class DualEncoder(nn.Module):
    def __init__(self, compound_width, rna_width):
        super().__init__()
        self.chemical = tower(compound_width)
        self.rna = tower(rna_width)
        self.scale = nn.Parameter(torch.tensor(math.log(20.)))

    def encode_compound(self, x):
        return F.normalize(self.chemical(x), dim=1)

    def encode_rna(self, x):
        return F.normalize(self.rna(x), dim=1)

    def forward(self, c, r):
        return self.scale.exp().clamp(max=100) * (self.encode_compound(c) @ self.encode_rna(r).T)


def contrastive_loss(logits, positive):
    """Per-positive InfoNCE. The denominator excludes all other positives."""
    n = positive.sum(1)
    neg = logits.masked_fill(positive, -torch.inf).logsumexp(dim=1, keepdim=True)
    terms = F.softplus(neg - logits).masked_fill(~positive, 0)
    return (terms.sum(1) / n.clamp_min(1)).sum() / (n > 0).sum().clamp_min(1)


def recall(scores, truth, k=100):
    ids = torch.argsort(scores, dim=1, descending=True, stable=True)[:, :k]
    return float((truth.gather(1, ids).sum(1).double() / truth.sum(1)).mean())


def train_member(c, r, positive, valid_c, valid_truth, cfg, seed):
    torch.manual_seed(seed)
    widths = (c.shape[1], r.shape[1])
    model = DualEncoder(*widths).to(c.device)
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.005)
    if cfg["pool"] == "train_positive":
        keep = positive.any(0)
        bank, mask = r[keep], positive[:, keep]
    else:
        bank, mask = r, positive
    best, selected = -1., 0
    history = []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total = torch.zeros((), device=c.device)
        chunks = math.ceil(len(c) / cfg["batch"])
        for ids in torch.tensor_split(torch.randperm(len(c), device=c.device), chunks):
            opt.zero_grad(set_to_none=True)
            scores, y = model(c[ids], bank), mask[ids]
            loss = contrastive_loss(scores, y)
            if cfg["reverse"]:
                w = cfg["reverse"]
                loss = (1 - w) * loss + w * contrastive_loss(scores.T, y.T)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            total += loss.detach() * len(ids)
        model.eval()
        with torch.no_grad():
            value = recall(model.encode_compound(valid_c) @ model.encode_rna(r).T, valid_truth)
        history.append(dict(epoch=epoch, train_loss=float(total/len(c)), validation_recall100=value))
        if value > best:
            best, selected = value, epoch
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if epoch - selected >= PATIENCE:
            break
    return (dict(seed=seed, epoch=selected, view=cfg["view"], widths=widths, state=state),
            dict(seed=seed, epoch=selected, validation_recall100=best,
                 train_candidates=len(bank), history=history))


class Ensemble(nn.Module):
    """Load a collection of fitted heads and apply each modality independently."""
    def __init__(self, members):
        super().__init__()
        self.heads = nn.ModuleList()
        self.keys = []
        for m in members:
            model = DualEncoder(*m["widths"])
            model.load_state_dict(m["state"])
            self.heads.append(model)
            self.keys.append(m["view"])
        self.eval()

    @classmethod
    def load(cls, checkpoint):
        return cls(torch.load(checkpoint, map_location="cpu", weights_only=True)["members"])

    def encode_compound(self, x):
        return torch.cat([h.encode_compound(x[k]) for h, k in zip(self.heads, self.keys)],
                         dim=1) / math.sqrt(len(self.heads))

    def encode_rna(self, x):
        return torch.cat([h.encode_rna(x[k]) for h, k in zip(self.heads, self.keys)],
                         dim=1) / math.sqrt(len(self.heads))


def subset(x, ids):
    return {k: v[ids] for k, v in x.items()}


def run(root, fold):
    import rdkit

    if not os.getenv("JOB_ID") or not torch.cuda.is_available():
        raise RuntimeError("Use the GPU scheduler wrapper")
    torch.backends.cuda.matmul.allow_tf32 = False
    root.mkdir(parents=True, exist_ok=True)
    directory = root / f"fold{fold}"
    directory.mkdir(exist_ok=False)
    protocol = read_json(DEFAULT / "protocol.json")
    data = catalogue()
    split = data["splits"][fold]
    if split != read_json(DEFAULT / "splits.json")["public"][str(fold)]:
        raise ValueError("Released split differs from cached split")
    cache = DEFAULT / f"public{fold}.npz"
    sources = {ROOT / k: v for k, v in protocol["training_files"].items()
               if k.startswith(("data/", "dataset_cv_best/"))}
    sources.update({DEFAULT / k: protocol["assets"][k] for k in (cache.name, "splits.json")})
    if not all(sha(k) == h for k, h in sources.items()):
        raise ValueError("Data or asset checksum mismatch")
    for p in (Path(__file__).resolve(), ROOT / "retrieval/retrieval_validation_audit.py",
              ROOT / "scripts/hpc/run_dual_inductive.sh", DEFAULT / "protocol.json"):
        sources[p] = sha(p)
    tr, va = split["train"], split["validation"]

    def truth(ids):
        y = torch.zeros(len(ids), len(data["rnas"]), dtype=torch.bool)
        for i, cid in enumerate(ids):
            y[i, sorted(data["positive"][cid])] = True
        if not y.any(1).all():
            raise ValueError("Query with no positives")
        return y.cuda()

    pos, vpos = truth(tr), truth(va)
    settings = dict(
        fold=fold, split=split, recipes=RECIPES, epochs=EPOCHS, patience=PATIENCE, seeds=SEEDS,
        selection="Earliest max validation R@100 per seed, best two validation seed-mean score ensembles",
        train_positive_count=int(pos.sum()), validation_positive_count=int(vpos.sum()),
        job_id=os.environ["JOB_ID"], versions=dict(torch=str(torch.__version__), numpy=np.__version__,
                                                    rdkit=rdkit.__version__),
        sources={str(p.relative_to(ROOT)): h for p, h in sources.items()})
    save_json(directory / "protocol.json", settings)
    with np.load(cache) as z:
        c = views(chemical_inputs(data["compounds"]).cuda(), torch.from_numpy(z["compound"]).cuda())
        r = views(rna_inputs(data["rnas"]).cuda(), torch.from_numpy(z["rna"]).cuda())
    tc, vc = subset(c, tr), subset(c, va)
    members, metrics = {}, {}
    for name, cfg in RECIPES.items():
        key = cfg["view"]
        rows, saved = [], []
        for seed in SEEDS:
            params, meta = train_member(tc[key], r[key], pos, vc[key], vpos, cfg, seed)
            saved.append(params)
            rows.append(meta)
            print("Completed", fold, name, seed)
        members[name] = saved
        with torch.inference_mode():
            model = Ensemble(saved).cuda()
            scores = model.encode_compound(vc) @ model.encode_rna(r).T
            value = recall(scores, vpos)
        metrics[name] = dict(members=rows, validation_recall100=value)
        save_json(directory / f"{name}.json", metrics[name])

    chosen = sorted(metrics, key=lambda n: -metrics[n]["validation_recall100"])[:2]
    checkpoint = root / f"fold{fold}.pt"
    torch.save(dict(fold=fold, recipes=chosen, members=[m for n in chosen for m in members[n]]),
               checkpoint)
    with torch.inference_mode():
        model = Ensemble.load(checkpoint).cuda()
        cx, rx = model.encode_compound(c), model.encode_rna(r)
        value = recall(cx[va] @ rx.T, vpos)
        if not (torch.isfinite(cx).all() and torch.isfinite(rx).all()):
            raise ValueError("Nonfinite embedding")
        output = root / f"fold{fold}.npz"
        np.savez(output, compound=cx.cpu().numpy(), rna=rx.cpu().numpy())
    if not all(sha(p) == h for p, h in sources.items()):
        raise RuntimeError("Source changed while training")
    save_json(root / f"fold{fold}.json", dict(
        **settings, metrics=metrics, selected=chosen, validation_recall100=value,
        dimension=cx.shape[1], checkpoint_sha256=sha(checkpoint), embeddings_sha256=sha(output)))
    print("Exported", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", type=int, choices=range(1, 6), required=True)
    parser.add_argument("--root", type=Path, default=OUTPUT)
    args = parser.parse_args()
    run(args.root, args.fold)
