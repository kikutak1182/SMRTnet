"""Export frozen public-fold score ensembles for fusion, without measuring test labels."""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from retrieval.bidirectional_cv import DEFAULT, LEGACY, make_model, save_json
from retrieval.bidirectional_report import checked_scores, rank_metrics
from retrieval.retrieval_validation_audit import (
    LOCAL, ROOT, SEEDS, catalogue, local_scores, read_json, sha,
)

CONCAT = LEGACY / "rna_fusion_cv_20261120"


def replay_validation(path, seed, rna, compounds, graph):
    import torch

    model = make_model(seed, "public").eval()
    state = torch.load(path / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state["state"])
    with torch.inference_mode():
        vectors = torch.cat([
            model.encode_rna(rna[i:i + 256], graph.subset(slice(i, i + 256)))
            for i in range(0, len(rna), 256)
        ])
        return (model.encode_compound(compounds) @ vectors.T).numpy()


def export(root, fold):
    import torch
    from retrieval.local_graph import DenseGraphs

    hashes = {}

    def verify(path, expected=None):
        digest = sha(path)
        if expected is not None and digest != expected:
            raise ValueError(f"Input hash changed: {path}")
        hashes[str(path.relative_to(ROOT))] = digest
        return digest

    data = catalogue()
    split = data["splits"][fold]
    protocol = read_json(DEFAULT / "protocol.json")
    version = verify(DEFAULT / "protocol.json")
    concat_version = verify(CONCAT / "protocol.json")
    for name in ("graphs.pt", "splits.json", f"public{fold}.npz"):
        verify(DEFAULT / name, protocol["assets"][name])
    source = "data/SMRTnet_data.txt"
    verify(ROOT / source, protocol["training_files"][source])
    if read_json(DEFAULT / "splits.json")["public"][str(fold)] != split:
        raise ValueError("Public split changed")

    valid, test = split["validation"], split["test"]
    rids = np.arange(len(data["rnas"]))
    truth = np.zeros((len(valid), len(rids)), dtype=bool)
    for row, cid in enumerate(valid):
        truth[row, sorted(data["positive"][cid])] = True
    graph = DenseGraphs(**torch.load(DEFAULT / "graphs.pt", map_location="cpu", weights_only=True))
    with np.load(DEFAULT / f"public{fold}.npz") as z:
        rna = torch.from_numpy(z["rna"])
        compounds = torch.from_numpy(z["compound"][valid])

    tests = LEGACY / f"local_cv/test/fold{fold}_test_features.npz"
    verify(tests, protocol["feature_sha256"][str(tests.relative_to(ROOT))])
    scores = defaultdict(list)
    checks = []

    def record(method, seed, val_scores, test_scores, expected):
        if test_scores.shape != (len(test), len(rids)) or not np.isfinite(test_scores).all():
            raise ValueError(f"Invalid test scores for {method}")
        if method == "w75":
            metric = "rna_recall5"
            actual = rank_metrics(val_scores.T, truth.T, [5])["recall5"]
        else:
            metric = "compound_recall100"
            actual = rank_metrics(val_scores, truth, [100])["recall100"]
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12,
                                   err_msg=f"Validation replay differs for {method} seed {seed}")
        checks.append(dict(method=method, seed=seed, metric=metric, replay=actual, saved=expected))
        scores["validation_" + method].append(val_scores)
        scores["test_" + method].append(test_scores)

    for seed in SEEDS:
        path = LOCAL / f"fold{fold}/C_seed{seed}"
        meta = read_json(path / "completed.json")
        if (meta["condition"], meta["seed"], meta["identity"]["fold"]) != ("C", seed, fold):
            raise ValueError("Model C identity mismatch")
        verify(path / "best.pt", meta["checkpoint_sha256"])
        verify(path / "embeddings.npz")
        with np.load(path / "embeddings.npz") as z:
            np.testing.assert_array_equal(z["compound_ids"], valid)
            val_scores = z["compound"] @ z["rna"].T
        test_scores, ids = local_scores(path / "best.pt", path / "embeddings.npz", tests)
        np.testing.assert_array_equal(ids, test)
        record("c200", seed, val_scores, test_scores, meta["best"]["recall@100"])

        for method in ("concat", "w75"):
            if method == "concat":
                path = CONCAT / f"fold{fold}/seed{seed}"
                identity = dict(status="passed", protocol_sha256=concat_version)
                key = "validation_recall100"
            else:
                path = DEFAULT / f"train/public/fold{fold}/seed{seed}/w75"
                identity = dict(protocol="public", reverse_percent=75, protocol_sha256=version)
                key = "validation_recall5"
            identity.update(fold=fold, seed=seed)
            meta, test_scores = checked_scores(path, test, rids, identity, None)
            for name, field in (("best.pt", "checkpoint_sha256"), ("test_scores.npz", "scores_sha256")):
                hashes[str((path / name).relative_to(ROOT))] = meta[field]
            val_scores = replay_validation(path, seed, rna, compounds, graph)
            record(method, seed, val_scores, test_scores, meta[key])

    root.mkdir(parents=True, exist_ok=True)
    output = root / f"prior{fold}.npz"
    np.savez(output, validation_ids=valid, test_ids=test,
             **{name: np.mean(values, axis=0) for name, values in scores.items()})
    save_json(output.with_suffix(".json"), dict(
        protocol="public", fold=fold, seeds=SEEDS, aggregation="arithmetic mean of scores",
        validation=checks, inputs=hashes, code_sha256=sha(Path(__file__)), scores_sha256=sha(output)))
    print(f"Wrote {output} after {len(checks)} validation checks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--fold", type=int, required=True, choices=range(1, 6))
    args = parser.parse_args()
    export(args.root, args.fold)
