"""Recompute both retrieval recalls from the public test labels for each fold."""

import argparse
import csv
from pathlib import Path

import numpy as np

from retrieval.retrieval_validation_audit import ROOT, catalogue
from retrieval.search import DEFAULT_ASSETS, MODELS, rank


def reference_recalls():
    results = ROOT / "results"
    expected = {}
    with (results / "riboprint/folds.csv").open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            key = row["method"].lower(), int(row["fold"])
            expected[key] = float(row["compound_recall100"]), float(row["rna_recall5"])
    # The original SMRTnet tables report percentages.
    rows = []
    for folder, metric in (("compound_to_rna", "recall100"), ("rna_to_compound", "recall5")):
        with (results / folder / "summary.csv").open(newline="", encoding="utf-8") as stream:
            rows.append(next(row for row in csv.DictReader(stream)
                             if row["method"] == "SMRTnet" and row["metric"] == metric))
    for fold in range(1, 6):
        expected["smrtnet", fold] = tuple(float(row[f"fold{fold}"]) / 100 for row in rows)
    return expected


def recall(assets, model, fold, side, truth, candidates, k):
    queries = sorted(truth)
    scores, ids = rank(assets, model, fold, side, queries, k)
    if scores.shape != ids.shape or ids.shape != (len(queries), k) or not np.isfinite(scores).all():
        raise ValueError(f"{model} fold {fold} {side}: invalid search output")
    values = []
    for query, row in zip(queries, ids):
        found = set(row)
        if len(found) != k or not found <= candidates:
            raise ValueError(f"{model} fold {fold} {side} {query}: invalid candidate IDs")
        values.append(len(found & truth[query]) / len(truth[query]))
    return np.mean(values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=DEFAULT_ASSETS)
    assets = parser.parse_args().assets
    if not (assets / "manifest.json").is_file():
        parser.error("Extract the Box ZIP or specify --assets (docs/search.md).")
    data = catalogue()
    expected = reference_recalls()
    rnas = set(range(len(data["rnas"])))
    observed = {model: [] for model in MODELS}
    for fold, split in data["splits"].items():
        forward = {cid: data["positive"][cid] for cid in split["test"]}
        reverse = {}
        for cid, positives in forward.items():
            for rid in positives:
                reverse.setdefault(rid, set()).add(cid)
        for model in MODELS:
            actual = (
                recall(assets, model, fold, "compound", forward, rnas, 100),
                recall(assets, model, fold, "rna", reverse, set(forward), 5),
            )
            np.testing.assert_allclose(actual, expected[model, fold], rtol=0, atol=1e-12,
                                       err_msg=f"{model} fold {fold}: Recall@100 / Recall@5")
            observed[model].append(actual)
    print("5-fold verification passed    compound→RNA R@100    RNA→compound R@5")
    for model, folds in observed.items():
        c2r, r2c = np.mean(folds, axis=0)
        print(f"{model:<28} {c2r:>19.2%} {r2c:>18.2%}")


if __name__ == "__main__":
    main()
