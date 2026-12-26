"""Export frozen public-CV contrastive encoders as independent unit vectors.

Run `python -m retrieval.dual_control --fold 1` once per fold. Each NPZ uses
ascending global catalogue IDs. Columns are 128D vectors from seeds 42/43/44
concatenated and divided by sqrt(3), so a single dot product averages scores.

For new inputs use the same public fold's 256D pre-fusion SMRTnet features
(float32 matrices, one item per row, singleton fixed-map policy). For example:

    heads = load_heads(fold=1, branch="c200")  # or "concat"
    c = encode_compound(heads, compound_features)
    g = DenseGraphs.from_graphs([build_graph(seq, db) for seq, db in rnas])
    r = encode_rna(heads, rna_features, g)

DenseGraphs and build_graph are from retrieval.local_graph. Either side can
be computed alone. The encoder functions need no labels or candidate lists.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np

from retrieval.bidirectional_cv import DEFAULT as CACHE, LEGACY, save_json
from retrieval.bidirectional_report import rank_metrics
from retrieval.retrieval_validation_audit import LOCAL, ROOT, SEEDS, catalogue, read_json, sha

DEFAULT = ROOT / "runs/dual_control_20261216"
CONCAT = LEGACY / "rna_fusion_cv_20261120"


def _verify(path, hashes, expected=None):
    digest = sha(path)
    if expected is not None and digest != expected:
        raise ValueError(f"SHA-256 mismatch for {path}")
    hashes[str(path.relative_to(ROOT))] = digest
    return digest


def load_heads(fold, branch="c200", *, hashes=None):
    """Load three frozen CPU models, checking the selected epoch and input identity."""
    import torch
    from retrieval.local_encoder import LocalBiEncoder
    from retrieval.rna_fusion_model import PreProjectionConcat

    if fold not in range(1, 6) or branch not in ("c200", "concat"):
        raise ValueError("Expected public fold 1–5 and c200 or concat")
    hashes = {} if hashes is None else hashes
    model_c = branch == "c200"
    base = LOCAL if model_c else CONCAT
    protocol_hash = _verify(base / "protocol.json", hashes)
    protocol = read_json(base / "protocol.json")
    if model_c:
        identity = protocol["identities"][str(fold)]
        frozen = base / "report/selection_frozen.json"
        _verify(frozen, hashes)
        selected = {r["seed"]: r for r in read_json(frozen)["rows"]
                    if r["fold"] == fold and r["condition"] == "C"}
    heads = []
    for seed in SEEDS:
        path = base / f"fold{fold}" / (f"C_seed{seed}" if model_c else f"seed{seed}")
        summary = path / ("completed.json" if model_c else "summary.json")
        _verify(summary, hashes)
        meta = read_json(summary)
        digest = _verify(path / "best.pt", hashes, meta["checkpoint_sha256"])
        checkpoint = torch.load(path / "best.pt", map_location="cpu", weights_only=True)
        if model_c:
            epoch = meta["best"]["epoch"]
            if (meta["condition"] != "C" or meta["seed"] != seed or meta["epochs"] != 200
                    or meta["identity"] != identity or selected[seed]["epoch"] != epoch
                    or selected[seed]["checkpoint_sha256"] != digest
                    or checkpoint["selected"] != meta["best"]):
                raise ValueError(f"Model C selection mismatch for {path}")
            model = LocalBiEncoder(seed=seed, condition="C")
            model.load_state_dict(checkpoint["state_dict"])
            recall = meta["best"]["recall@100"]
        else:
            epoch = meta["selected_epoch"]
            if (meta["status"] != "passed" or checkpoint["epoch"] != epoch
                    or any((obj["fold"], obj["seed"], obj["protocol_sha256"])
                           != (fold, seed, protocol_hash) for obj in (meta, checkpoint))):
                raise ValueError(f"Concat selection mismatch for {path}")
            model = PreProjectionConcat(seed)
            model.load_state_dict(checkpoint["state"])
            recall = meta["validation_recall100"]
        heads.append((model.eval().requires_grad_(False), epoch, recall))
    return heads


def _features(x):
    import torch

    x = torch.as_tensor(x, dtype=torch.float32, device="cpu")
    if x.ndim != 2 or x.shape[1] != 256 or len(x) == 0 or not torch.isfinite(x).all():
        raise ValueError("Expected nonempty finite (N, 256) features")
    return x


def _join(blocks):
    if len(blocks) != len(SEEDS):
        raise ValueError("Expected one vector block for each seed")
    for x in blocks:
        if x.ndim != 2 or not np.allclose(np.linalg.norm(x, axis=1), 1., atol=2e-6, rtol=0):
            raise ValueError("Expected unit vector rows from every head")
    return np.concatenate(blocks, axis=1).astype(np.float32, copy=False) / np.float32(np.sqrt(len(blocks)))


def encode_compound(heads, features):
    """Encode compound features independently, using the original singleton projection."""
    import torch

    x = _features(features)
    with torch.inference_mode():
        return _join([torch.cat([model.encode_compound(row[None]) for row in x]).numpy()
                      for model, _, _ in heads])


def encode_rna(heads, features, graphs):
    """Encode one RNA graph and feature vector per row in bounded CPU batches."""
    import torch

    x = _features(features)
    if len(graphs.x) != len(x):
        raise ValueError("One graph per RNA feature is required")
    with torch.inference_mode():
        return _join([torch.cat([
            model.encode_rna(x[i:i + 256], graphs.subset(slice(i, i + 256)))
            for i in range(0, len(x), 256)
        ]).numpy() for model, _, _ in heads])


def _check_validation(heads, compound, rna, valid, truth, branch):
    checks = []
    c_blocks = np.split(compound[valid], len(SEEDS), axis=1)
    r_blocks = np.split(rna, len(SEEDS), axis=1)
    for seed, (_, epoch, expected), c, r in zip(SEEDS, heads, c_blocks, r_blocks):
        scores = (c @ r.T) * len(SEEDS)
        actual = rank_metrics(scores, truth, [100])["recall100"]
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12,
                                   err_msg=f"Validation mismatch for {branch} seed {seed}")
        checks.append(dict(branch=branch, seed=seed, epoch=epoch, saved=expected, replay=actual))
    return checks


def export(root, fold):
    import torch
    from retrieval.local_graph import DenseGraphs

    root.mkdir(parents=True, exist_ok=True)
    output = root / f"fold{fold}.npz"
    if output.exists() or output.with_suffix(".json").exists():
        raise FileExistsError(f"Refusing to replace {output}")
    hashes = {}
    _verify(Path(__file__).resolve(), hashes)
    _verify(CACHE / "protocol.json", hashes)
    protocol = read_json(CACHE / "protocol.json")
    for name in ("graphs.pt", "splits.json", f"public{fold}.npz"):
        _verify(CACHE / name, hashes, protocol["assets"][name])
    for name, expected in protocol["training_files"].items():
        if name.startswith(("retrieval/", "data/", "dataset_cv_best/")):
            _verify(ROOT / name, hashes, expected)
    identity = read_json(LOCAL / "protocol.json")["identities"][str(fold)]
    if (identity["source_sha256"] != hashes["data/SMRTnet_data.txt"]
            or identity["feature_sha256"] != protocol["feature_sha256"][
                f"retrieval/runs/local_features/fold{fold}/features.npz"]
            or identity["backbone_sha256"] != protocol["feature_sha256"][
                f"results/SMRTnet_model/SMRTnet_cv{fold}.pth"]
            or any(hashes[f"dataset_cv_best/smi_{key}{fold}.txt"] != digest
                   for key, digest in identity["splits"].items())):
        raise ValueError("Feature provenance mismatch")

    data = catalogue()
    split = data["splits"][fold]
    if read_json(CACHE / "splits.json")["public"][str(fold)] != split:
        raise ValueError("Public split mismatch")
    valid = split["validation"]
    truth = np.zeros((len(valid), len(data["rnas"])), dtype=bool)
    for i, cid in enumerate(valid):
        truth[i, sorted(data["positive"][cid])] = True
    graphs = DenseGraphs(**torch.load(CACHE / "graphs.pt", map_location="cpu", weights_only=True))
    with np.load(CACHE / f"public{fold}.npz") as z:
        cf, rf = z["compound"], z["rna"]
    if len(cf) != len(data["compounds"]) or len(rf) != len(data["rnas"]):
        raise ValueError("Catalogue sizes differ from feature rows")

    vectors, checks = {}, []
    for branch, prefix in (("c200", ""), ("concat", "concat_")):
        heads = load_heads(fold, branch, hashes=hashes)
        c = encode_compound(heads, cf)
        r = encode_rna(heads, rf, graphs)
        checks.extend(_check_validation(heads, c, r, valid, truth, branch))
        vectors[prefix + "compound"], vectors[prefix + "rna"] = c, r
    with output.open("xb") as stream:
        np.savez(stream, **vectors)
    save_json(output.with_suffix(".json"), dict(
        fold=fold, seeds=SEEDS, job=os.getenv("JOB_ID"), validation=checks,
        inputs=hashes, sha256=sha(output), torch=torch.__version__, numpy=np.__version__,
        order="ascending global catalogue ID", aggregation="seed concatenation divided by sqrt(3)",
        shapes={k: list(v.shape) for k, v in vectors.items()}))
    print(f"Wrote {output} after {len(checks)} validation checks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT)
    parser.add_argument("--fold", type=int, choices=range(1, 6), default=os.getenv("SGE_TASK_ID"))
    args = parser.parse_args()
    if args.fold not in range(1, 6):
        parser.error("Pass --fold 1..5 or submit an SGE array")
    export(args.root, args.fold)
