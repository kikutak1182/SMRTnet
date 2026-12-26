"""Inspect ranked catalogue IDs from a saved fold, without consulting relevance labels."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

import numpy as np

from retrieval.multiview_cv import PROTOCOLS
from retrieval.multiview_report import candidates, read_scores
from retrieval.retrieval_validation_audit import read_json, sha


def ranked_ids(scores, queries, candidates, query_id, k):
    if (scores.shape != (len(queries), len(candidates)) or
            not np.isfinite(scores).all() or not 1 <= k <= len(candidates)):
        raise ValueError("Invalid matrix or cutoff")
    indices = np.flatnonzero(np.asarray(queries) == query_id)
    if len(indices) != 1:
        raise ValueError("Query ID not in this fold's query set")
    row = scores[indices[0]]
    ids = np.asarray(candidates)
    top = np.lexsort((ids, -row))[:k]
    return [(i, int(ids[j]), float(row[j])) for i, j in enumerate(top, 1)]


def search(root, protocol, fold, direction, query_id, k, hybrid=False, extended=False):
    record = read_json(root / f"models{fold}.json")["runs"][protocol]
    path = root / f"{protocol}_fold{fold}.npz"
    if sha(path) != record["scores_sha256"]:
        raise ValueError("Changed CV predictions")
    held = record["split"]["test"]
    with np.load(path) as source:
        shape = source["test_boost"].shape
    values = read_scores(path, "test", held, shape)
    public, forward = protocol == "public", direction == "compound"
    compounds = held if public else np.arange(shape[0])
    rnas = np.arange(shape[1]) if public else held
    method = "extended" if extended else "multiview"
    if hybrid:
        if not public:
            raise ValueError("Hybrid is available only on the public split")
        prior = root / f"prior{fold}.npz"
        if sha(prior) != read_json(prior.with_suffix(".json"))["scores_sha256"]:
            raise ValueError("Changed neural ensemble")
        values.update(read_scores(prior, "test", held, shape))
        method = "hybrid_forward" if forward else "hybrid_reverse"
    s = candidates(values)[method]
    if forward:
        return ranked_ids(s, compounds, rnas, query_id, k)
    return ranked_ids(s.T, rnas, compounds, query_id, k)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--protocol", choices=PROTOCOLS, required=True)
    parser.add_argument("--fold", type=int, choices=range(1, 6), required=True)
    parser.add_argument("--direction", choices=("compound", "rna"), required=True,
                        help="Modality of the query")
    parser.add_argument("--query-id", type=int, required=True, help="Zero-based global catalogue ID")
    parser.add_argument("--k", type=int, default=5)
    variants = parser.add_mutually_exclusive_group()
    variants.add_argument("--hybrid", action="store_true")
    variants.add_argument("--extended", action="store_true", help="Use only the alignment-augmented learner")
    args = parser.parse_args()
    rows = search(**vars(args))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("rank", "candidate_id", "score"))
    writer.writerows(rows)
