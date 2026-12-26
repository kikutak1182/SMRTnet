"""Exact bidirectional ranking under nested, unlabelled catalogue additions."""
from __future__ import annotations

from collections import defaultdict
import os
import platform
import subprocess
import time

import numpy as np

from retrieval.retrieval_validation_audit import ROOT, catalogue, read_json, sha, write_csv, write_json
from .run import HERE, MODELS, SIDES, inputs, public, verified

# Independent, consecutive blocks at a fixed size are a sensitivity check.
SIZES = {"c2r": (0, 1000, 10000, 20000, 50000, 100000),
         "r2c": (0, 100, 1000, 5000, 10000, 20000)}
BLOCK = {"c2r": 20000, "r2c": 5000}
K = {"c2r": 100, "r2c": 5}


def positive_ranks(base, extra, queries, targets, sizes):
    """Count extra scores strictly above each positive. Original IDs win ties.

    Return one rank per positive for each nested panel, plus counts for disjoint
    blocks. Score matrices are in ascending original ID and library row order.
    """
    if (sizes[0] != 0 or sizes[-1] != extra.shape[1] or sizes != sorted(set(sizes))
            or len(base) != len(extra) or not np.isfinite(base).all() or not np.isfinite(extra).all()):
        raise ValueError("Invalid candidate panels or scores")
    order = np.argsort(-base, axis=1, kind="stable")
    inverse = np.empty_like(order)
    inverse[np.arange(len(order))[:, None], order] = np.arange(1, base.shape[1] + 1)
    ranks = {0: inverse[queries, targets]}
    ties = 0
    for start, stop in zip(sizes, sizes[1:]):
        counts = []
        for q, threshold in zip(queries, base[queries, targets]):
            block = extra[q, start:stop]
            counts.append(np.count_nonzero(block > threshold))
            ties += np.count_nonzero(block == threshold)
        ranks[stop] = ranks[start] + counts
    return ranks, int(ties)


def metrics(rank, query, candidates):
    """Average positive recall within query and then across active queries."""
    _, ids, n = np.unique(query, return_inverse=True, return_counts=True)
    best = np.full(len(n), candidates + 1, dtype=np.int64)
    np.minimum.at(best, ids, rank)
    result = dict(queries=len(n), positives=len(rank), mrr=float(np.mean(1. / best)))
    for k in (1, 5, 10, 100, 500):
        valid = k <= candidates
        counts = np.bincount(ids, weights=rank <= k, minlength=len(n))
        result[f"recall{k}"] = float(np.mean(counts / n)) if valid else None
        result[f"hit{k}"] = float(np.mean(best <= k)) if valid else None
        result[f"random{k}"] = k / candidates if valid else None
    return result


def group_folds(rows):
    groups = defaultdict(list)
    for row in rows:
        key = ("direction", "scope", "method", "added", "offset")
        groups[tuple(row[k] for k in key)].append(row)
    out = []
    for values in groups.values():
        if sorted(v["fold"] for v in values) != [1, 2, 3, 4, 5]:
            raise ValueError("Missing or duplicate fold")
        agg = {k: values[0][k] for k in key}
        agg["candidates_min"] = min(v["candidates"] for v in values)
        agg["candidates_max"] = max(v["candidates"] for v in values)
        for k in ("queries", "positives"):
            agg[k] = sum(v[k] for v in values)
        for k in values[0]:
            if k in key or k in ("queries", "positives", "fold", "candidates"):
                continue
            x = [v[k] for v in values]
            agg[k] = float(np.mean(x)) if None not in x else None
            if k in ("recall5", "recall100"):
                agg[k + "_sd"] = float(np.std(x, ddof=1)) if None not in x else None
        out.append(agg)
    return out


def scopes(data, split, compounds, rnas, keys):
    """Keep the complete ranked lists and change only which positives count."""
    kmers = [{s[:30], s[1:]} for s, _ in data["rnas"]]
    train = set.union(*(data["positive"].get(c, set()) for c in split["train"]))
    fit = split["train"] + split["validation"]
    all_fit = set.union(*(data["positive"].get(c, set()) | data["label0"].get(c, set()) for c in fit))
    known = {keys[c] for c in fit}

    def distant(pool):
        seen = set.union(*(kmers[r] for r in pool))
        return np.array([not (kmers[r] & seen) for r in rnas])

    return dict(all=np.ones(len(rnas), dtype=bool), no_train_positive_30nt=distant(train),
                strict=distant(all_fit) & np.array([keys[c] not in known for c in compounds]))


def full_search(base, queries, library, k):
    """Time an exhaustive score and top-k selection on already encoded vectors."""
    start = time.perf_counter()
    extra = queries @ library.T
    scored = time.perf_counter()
    # The public score block is cached for both directions. Break threshold
    # ties by original order, exactly as for the positive ranks.
    top = []
    for a, b in zip(base, extra):
        scores = np.concatenate([a, b])
        cut = np.partition(scores, len(scores) - k)[-k]
        better = np.flatnonzero(scores > cut)
        equal = np.flatnonzero(scores == cut)[:k - len(better)]
        ids = np.concatenate([better, equal])
        top.append(ids[np.argsort(-scores[ids], kind="stable")])
    stop = time.perf_counter()
    timing = dict(queries=len(queries), original=base.shape[1], added=len(library),
                  k=k, inner_product_s=scored - start, topk_s=stop - scored,
                  seconds=stop - start, queries_per_second=len(queries) / (stop - start))
    return extra, np.stack(top), timing


def orient(direction, s, r, c, test, active, i, j):
    if direction == "c2r":
        return s, c[test], i, j, test, np.arange(len(r))
    return s.T[active], r[active], np.searchsorted(active, j), i, active, test


def evaluate(root, output):
    from rdkit import Chem
    from .verify import verify

    output.mkdir(parents=True, exist_ok=True)
    records = inputs(root)
    manifest = read_json(root / "library.json")
    data = catalogue()
    keys = [Chem.MolToInchiKey(Chem.MolFromSmiles(s)).split("-")[0] for s in data["compounds"]]
    rows, repeated, pairs, timings, sensitivity, top_hits = [], [], [], [], [], []
    checks = dict(library=manifest, job=os.getenv("JOB_ID"), host=platform.node(),
                  commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                  code={p.name: sha(p) for p in sorted(HERE.glob("*.py"))}, folds={})
    lines = {(s, r, b): n for n, (s, r, b, label) in enumerate(data["rows"], 1) if label == "1"}
    for fold, split in data["splits"].items():
        print("Scoring fold", fold)
        directory = root / f"fold{fold}"
        checks["folds"][fold] = audit = {}
        test = np.array(split["test"])
        truth = np.zeros((len(test), len(data["rnas"])), dtype=bool)
        for i, cid in enumerate(test):
            truth[i, sorted(data["positive"][cid])] = True
        i, j = np.nonzero(truth)
        active = np.unique(j)
        subsets = scopes(data, split, test[i], j, keys)
        details = [dict(fold=fold, compound_id=cid, rna_id=rid,
                        source_line=lines[(data["compounds"][cid], *data["rnas"][rid])],
                        **{k: int(v[n]) for k, v in subsets.items() if k != "all"})
                   for n, (cid, rid) in enumerate(zip(test[i], j))]
        audit["backbone"] = verified(directory / "backbone.npz", root, fold)
        audit["replay"] = verified(directory / "replay.npz", root, fold)
        with np.load(directory / "replay.npz") as z:
            replay = dict(z)
        for method, (r, c) in public(fold, split).items():
            path = directory / f"{method}.npz"
            audit[method] = verified(path, root, fold)
            if method != "RiboAnchor" and audit[method]["backbone"] != audit["backbone"]["sha256"]:
                raise ValueError("Changed backbone output")
            s = c[test] @ r.T
            with np.load(path) as z:
                for direction, side, items in zip(("c2r", "r2c"), SIDES, records):
                    sizes, step, k = SIZES[direction], BLOCK[direction], K[direction]
                    lib = z[side]
                    if lib.shape != (len(items), MODELS[method]) or len(lib) != sizes[-1]:
                        raise ValueError("Unexpected library shape")
                    base, q, qi, tj, qids, targets = orient(direction, s, r, c, test, active, i, j)
                    n = base.shape[1]
                    tags = dict(fold=fold, method=method, direction=direction)
                    extra, top, timing = full_search(base, q, lib, k)
                    edges = list(range(0, len(lib) + 1, step))
                    ranks, ties = positive_ranks(base, extra, qi, tj, sorted(set(sizes) | set(edges)))
                    timings.append(dict(**tags, **timing, positive_decoy_ties=ties,
                                        added_fraction=float((top >= n).mean())))
                    for a, b, rank in zip(qi, tj, ranks[len(lib)]):
                        if (rank <= k and top[a, rank - 1] != b) or (rank > k and b in top[a]):
                            raise ValueError("Top-k and positive rank disagree")
                    for query, hits in zip(qids, top):
                        for rank, index in enumerate(hits, 1):
                            top_hits.append(dict(**tags, query_id=query, rank=rank,
                                                 source="public" if index < n else "added",
                                                 candidate_id=targets[index] if index < n else index - n))
                    for added in sizes:
                        for detail, rank in zip(details, ranks[added]):
                            detail[f"{method}_{direction}_{added}"] = rank
                        for scope, mask in subsets.items():
                            rows.append(dict(**tags, scope=scope, added=added, offset=0, candidates=n + added,
                                             **metrics(ranks[added][mask], qi[mask], n + added)))
                    for a, b in zip(edges, edges[1:]):
                        rank = ranks[0] + (ranks[b] - ranks[a])
                        repeated.append(dict(**tags, scope="all", added=step, offset=a, candidates=n + step,
                                             **metrics(rank, qi, n + step)))
                    del extra
                    if method != "RiboAnchor":
                        rr, cc = (replay[method + "_" + key] for key in SIDES)
                        new, query, *_ = orient(direction, cc[test] @ rr.T, rr, cc, test, active, i, j)
                        fresh, _ = positive_ranks(new, query @ lib.T, qi, tj, [0, len(lib)])
                        for added, rank in fresh.items():
                            baseline = ranks[added]
                            field = f"recall{k}"
                            sensitivity.append(dict(**tags, added=added, k=k,
                                original=metrics(baseline, qi, n + added)[field],
                                reencoded=metrics(rank, qi, n + added)[field],
                                changed_hits=int(np.count_nonzero((rank <= k) != (baseline <= k)))))
        pairs.extend(details)

    write_csv(output / "folds.csv", rows)
    write_csv(output / "summary.csv", group_folds(rows))
    write_csv(output / "disjoint_panels.csv", group_folds(repeated))
    write_csv(output / "positive_pairs.csv", pairs)
    write_csv(output / "search.csv", timings)
    write_csv(output / "replay.csv", sensitivity)
    write_csv(root / "top_hits.csv", top_hits)
    checks["verification"] = verify(root, output)
    checks["outputs"] = {p.name: sha(p) for p in sorted(output.glob("*.csv"))}
    write_json(output / "checks.json", checks)
    print(checks["verification"])
