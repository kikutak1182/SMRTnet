"""Independently audit positive-pair ranks, full-sort samples and macro recalls."""
from collections import defaultdict
import csv
import math
from pathlib import Path
from statistics import fmean

import numpy as np

from retrieval.retrieval_validation_audit import ROOT, catalogue, read_json


METHODS = ("RiboPrint", "RiboGraph", "RiboAnchor")
REFERENCE = ROOT / "runs/smrtnet4_20261224/comparison/positive_pairs.csv"


def _pairs(path):
    pairs = {}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = tuple(int(row[field]) for field in ("fold", "compound_id", "rna_id"))
            if key in pairs:
                raise ValueError(f"Duplicate positive {key} in {path}")
            pairs[key] = row
    return pairs


def _base(fold, method):
    if method == "RiboAnchor":
        with np.load(ROOT / f"runs/dual_final_20261218/fold{fold}/vectors.npz") as v:
            return v["compact320_compound"], v["compact320_rna"]
    if method == "RiboGraph":
        with np.load(ROOT / f"runs/dual_control_20261216/fold{fold}.npz") as v:
            return v["compound"], v["rna"]
    path = ROOT / f"runs/dual_inductive_20261216/fold{fold}.npz"
    start = 256 * read_json(path.with_suffix(".json"))["selected"].index("masked")
    with np.load(path) as v:
        return tuple(v[key][:, start:start + 256].copy() for key in ("compound", "rna"))


def _summary(path, pairs, groups, sizes, prior):
    """Recompute each query's fraction from the CSV, then average queries and folds."""
    rows = {}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["scope"] != "all":
                continue
            key = (row["method"], row["direction"], int(row["added"]))
            if key in rows:
                raise ValueError(f"Duplicate summary row {key}")
            rows[key] = row
    fields = next(iter(pairs.values())).keys()
    checked = 0
    panels_by_direction = {}
    for method in METHODS:
        for direction, queries in groups.items():
            prefix = f"{method}_{direction}_"
            panels = sorted(int(k[len(prefix):]) for k in fields if k.startswith(prefix))
            if not panels or panels[0] != 0:
                raise ValueError(f"Missing baseline for {prefix}")
            if panels_by_direction.setdefault(direction, panels) != panels:
                raise ValueError(f"Inconsistent panel sizes for {prefix}")
            previous = 0
            for added in panels:
                field = prefix + str(added)
                row = rows.pop((method, direction, added))
                results = {5: defaultdict(list), 100: defaultdict(list)}
                for (fold, query), positives in queries.items():
                    ranks = [int(p[field]) for p in positives.values()]
                    candidates = sizes[direction][fold] + added
                    if len(set(ranks)) != len(ranks) or min(ranks) < 1 or max(ranks) > candidates:
                        raise ValueError(f"Invalid ranks in {field} for fold {fold} query {query}")
                    for key, rank in zip(positives, ranks):
                        delta = rank - int(pairs[key][prefix + str(previous)])
                        if not 0 <= delta <= added - previous:
                            raise ValueError(f"Impossible rank change for {key} in {field}")
                        if not added and prior and rank != int(prior[key][prefix[:-1]]):
                            raise ValueError(f"Published rank mismatch for {key} in {field}")
                    for k in results:
                        results[k][fold].append(sum(r <= k for r in ranks) / len(ranks))
                for k, by_fold in results.items():
                    actual = float(row[f"recall{k}"] or "nan")
                    if min(sizes[direction].values()) + added < k:
                        if not math.isnan(actual):
                            raise ValueError(f"Undefined recall{k} should be blank for {field}")
                    else:
                        expected = fmean(fmean(values) for values in by_fold.values())
                        if not math.isclose(expected, actual, rel_tol=0.0, abs_tol=1e-12):
                            raise ValueError(f"Recall{k} mismatch for {field}: {expected} vs {actual}")
                    checked += 1
                previous = added
    if rows:
        raise ValueError(f"Unexpected summary entries: {list(rows)}")
    return checked, panels_by_direction


def _sort_check(fold, method, direction, groups, queries, base, extra, test):
    """Sort complete lists in candidate ID order, with additions following base IDs."""
    sample = np.linspace(0, len(queries) - 1, 4, dtype=int)
    checked = 0
    for i in sample:
        positives = groups[direction][fold, queries[i]]
        for added in (0, extra.shape[1]):
            scores = np.concatenate((base[i], extra[i, :added]))
            order = np.argsort(-scores, kind="stable")
            ranks = np.empty_like(order)
            ranks[order] = np.arange(1, len(order) + 1)
            field = f"{method}_{direction}_{added}"
            for key, row in positives.items():
                target = key[2] if direction == "c2r" else test.index(key[1])
                if ranks[target] != int(row[field]):
                    raise ValueError(f"Full sort mismatch for {key} in {field}")
                checked += 1
    return checked


def verify(root, output):
    """Check the saved experiment without relying on the evaluator's rank algorithm."""
    root, output = Path(root), Path(output)
    data = catalogue()
    pairs = _pairs(output / "positive_pairs.csv")
    prior = _pairs(REFERENCE) if REFERENCE.exists() else None
    groups = {"c2r": defaultdict(dict), "r2c": defaultdict(dict)}
    sizes = {"c2r": {}, "r2c": {}}
    expected = set()
    for fold, split in data["splits"].items():
        sizes["c2r"][fold] = len(data["rnas"])
        sizes["r2c"][fold] = len(split["test"])
        for cid in split["test"]:
            for rid in data["positive"][cid]:
                key = (fold, cid, rid)
                expected.add(key)
                groups["c2r"][fold, cid][key] = pairs[key]
                groups["r2c"][fold, rid][key] = pairs[key]
    if expected != pairs.keys() or (prior is not None and expected != prior.keys()):
        raise ValueError("Positive pair identities differ from the public test splits")
    metrics, panels = _summary(output / "summary.csv", pairs, groups, sizes, prior)
    checks = 0
    for fold, split in data["splits"].items():
        test = sorted(split["test"])
        active = sorted(r for f, r in groups["r2c"] if f == fold)
        for method in METHODS:
            c, r = _base(fold, method)
            s = c[test] @ r.T
            with np.load(root / f"fold{fold}/{method}.npz") as extra:
                # Keep the evaluator's full GEMM shapes to preserve float32 rounding.
                for direction, side, ids, q, base in (
                    ("c2r", "rna", test, c[test], s),
                    ("r2c", "compound", active, r[active], s.T[active]),
                ):
                    bank = extra[side]
                    if bank.dtype != np.float32 or bank.shape != (panels[direction][-1], q.shape[1]):
                        raise ValueError(f"Invalid {side} vectors for fold {fold} {method}")
                    checks += _sort_check(fold, method, direction, groups, ids, base, q @ bank.T, test)
                    del bank
    return dict(positive_pairs=len(pairs), reference_ranks=len(prior or {}) * len(METHODS) * 2,
                summary_fields=metrics, full_sort_ranks=checks,
                full_sort_queries=4 * len(data["splits"]) * len(METHODS) * 2,
                sample="Four evenly spaced active query IDs per fold, model and direction, "
                       "sorted at baseline and at maximum library size")
