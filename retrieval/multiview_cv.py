"""Fit train-only neighborhood models and save predictions, without evaluating test labels."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import platform
import time

import joblib
import numpy as np
import rdkit
import scipy
import sklearn

from retrieval.bidirectional_cv import cold_splits, save_json
from retrieval.multiview import cosine_views, fit_ranker, neighbors, predict
from retrieval.multiview_alignment import alignment_kernels
from retrieval.multiview_compound import compound_kernels
from retrieval.multiview_rna import rna_features
from retrieval.multiview_split import _components, grouped_splits
from retrieval.retrieval_validation_audit import ROOT, SEEDS, catalogue, sha

PROTOCOLS = ("public", "cold_rna", "grouped20")
SOURCE = ROOT / "data/SMRTnet_data.txt"


def folds(data):
    return {"public": data["splits"], "cold_rna": cold_splits(data["rnas"]),
            "grouped20": grouped_splits(data["rnas"])}


def memberships(protocol, data):
    if protocol == "public":
        return np.arange(len(data["compounds"]))
    if protocol == "cold_rna":
        return np.array([s for s, _ in data["rnas"]])
    if protocol != "grouped20":
        raise ValueError(protocol)
    groups = np.empty(len(data["rnas"]), int)
    for i, ids in enumerate(_components(data["rnas"])):
        groups[ids] = i
    return groups


def label_matrix(data, field):
    labels = np.zeros((len(data["compounds"]), len(data["rnas"])), bool)
    for c, r in data[field].items():
        labels[c, sorted(r)] = True
    return labels


def input_hashes():
    code = [ROOT / f"retrieval/{name}.py" for name in (
        "multiview", "multiview_cv", "multiview_compound", "multiview_rna",
        "multiview_split", "multiview_alignment", "bidirectional_cv", "retrieval_validation_audit")]
    return {str(p.relative_to(ROOT)): sha(p) for p in [SOURCE, *code]}


def run(root, fold):
    start = time.monotonic()
    root.mkdir(parents=True, exist_ok=True)
    if (root / f"models{fold}.json").exists():
        raise FileExistsError("Use a new output directory")
    data = catalogue()
    inputs = input_hashes()
    truth = label_matrix(data, "positive")
    compounds = compound_kernels(data["compounds"])
    rnas = cosine_views(rna_features(data["rnas"]))
    alignment = alignment_kernels(data["rnas"])
    print("Views ready", time.monotonic()-start)
    graphs = {
        "public": {name: neighbors(rnas[name]) for name in ("seq_kmer", "joint_kmer", "joint_pos")},
        "rna": {"chemical": neighbors(sum(compounds.values()) / len(compounds)),
                "properties": neighbors(compounds["physchem"])},
    }
    aligned_graphs = {k: neighbors(v) for k, v in alignment.items()}
    records = {}
    for protocol, by_fold in folds(data).items():
        split = by_fold[fold]
        public = protocol == "public"
        ref = np.asarray(split["train"])
        groups = memberships(protocol, data)
        a, b, c = [set(groups[split[s]]) for s in ("train", "validation", "test")]
        if a & b or a & c or b & c:
            raise ValueError("Overlapping groups")
        train = (truth if public else truth.T)[ref]
        kernels = compounds if public else rnas
        graph = graphs["public" if public else "rna"]
        extra = ({}, aligned_graphs) if public else (alignment, {})
        fitted = []
        for seed in SEEDS:
            fitted.append(fit_ranker(kernels, graph, ref, train, groups[ref], seed, extra))
            print("Fit", protocol, fold, seed, time.monotonic()-start)
        model_file = root / f"{protocol}_fold{fold}.joblib"
        joblib.dump(fitted, model_file)
        fitted = joblib.load(model_file)
        outputs = {}
        for part in ("validation", "test"):
            query = np.asarray(split[part])
            results = predict(kernels, graph, ref, query, train, fitted, alignment=extra)
            outputs[part + "_ids"] = query
            for name, scores in results.items():
                if not np.isfinite(scores).all():
                    raise ValueError("Nonfinite score")
                outputs[f"{part}_{name}"] = scores if public else scores.T
        path = root / f"{protocol}_fold{fold}.npz"
        np.savez(path, **outputs)
        records[protocol] = dict(split=split, train_pairs=int(train.sum()), features=fitted[0][1],
                                 model_sha256=sha(model_file), scores_sha256=sha(path))
        print("Saved", path, time.monotonic()-start)
    if inputs != input_hashes():
        raise ValueError("Input changed during training")
    save_json(root / f"models{fold}.json", dict(
        fold=fold, seeds=SEEDS, source=inputs, runs=records, job=os.getenv("JOB_ID"),
        versions=dict(python=platform.python_version(), rdkit=rdkit.__version__,
                      numpy=np.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--fold", type=int, required=True, choices=range(1, 6))
    args = parser.parse_args()
    run(args.root, args.fold)
