"""Grouped screening of singleton-supported RNA. Fixed public SMRTnet folds."""
import argparse
import csv
import os
import platform
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator as fg
from scipy.sparse import csr_matrix
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from retrieval.retrieval_validation_audit import (
    ROOT, catalogue, read_json, sha, write_csv, write_json,
)

DEFAULT = ROOT / "results/riboprint_prefilter/positive_screen"
INDUCTIVE = ROOT / "runs/dual_inductive_20261216"


def fingerprints(smiles):
    """RiboPrint's two Morgan blocks, square-root counts and unit normalization."""
    gens = (fg.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=True),
            fg.GetMorganGenerator(radius=2, fpSize=1024, includeChirality=True,
                                  atomInvariantsGenerator=fg.GetMorganFeatureAtomInvGen()))
    mols = [Chem.MolFromSmiles(s) for s in smiles]
    x = np.sqrt(np.column_stack([
        np.stack([g.GetCountFingerprintAsNumPy(m) for m in mols]) for g in gens
    ]).astype(np.float32))
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def masked(fold, split):
    p = INDUCTIVE / f"fold{fold}.npz"
    info = read_json(p.with_suffix(".json"))
    assert info["split"] == split and sha(p) == info["embeddings_sha256"]
    i = 256 * info["selected"].index("masked")
    with np.load(p) as v:
        return [v[key][:, i:i+256].copy() for key in ("compound", "rna")]


def stats(y):
    # Each RNA gets a group in [0, n_train), or a protected sentinel n_train.
    groups = np.where(y.sum(0) == 1, y.argmax(0), len(y))
    degree = y.sum(1, dtype=np.float32) + 1
    a = y.astype(np.float32)
    return groups, np.log(degree), np.ascontiguousarray((a @ a.T) / degree[:, None])


def features(sim, log_degree, links):
    weighted = links @ (sim**4)
    return np.column_stack((sim, log_degree, np.log(weighted+1e-8),
                            np.full_like(sim, sim.max()), np.full_like(sim, sim.mean())))


def train(x, y):
    """Leave out 1/5 of train compounds at a time. Never use validation here."""
    rows, weights = [], []
    for held in np.array_split(np.random.default_rng(42).permutation(len(y)), 5):
        ref = np.setdiff1d(np.arange(len(y)), held)
        groups, logd, links = stats(y[ref])
        total = np.bincount(groups, minlength=len(ref)+1)[:-1]
        for i in held:
            counts = np.bincount(groups[y[i]], minlength=len(ref)+1)[:-1]
            rows.append(features(x[ref] @ x[i], logd, links))
            weights.extend([counts, total - counts])
    a = np.concatenate([np.tile(r, (2, 1)) for r in rows])
    weights = np.concatenate(weights)
    labels = np.concatenate([np.repeat([1, 0], len(r)) for r in rows])
    nz = weights > 0
    model = LogisticRegression(max_iter=500).fit(a[nz], labels[nz], sample_weight=weights[nz])
    # A fixed intercept cancels from the calibration and all comparisons.
    return model.coef_[0].astype(np.float32)


def make_scorers(x, chem, y):
    groups, logd, links = stats(y)
    m = csr_matrix(x)
    beta = train(x, y)
    unit = chem / np.linalg.norm(chem, axis=1, keepdims=True)
    smoothed = links @ unit

    def score(method, fp, q):
        if method == "rp_cos":
            return unit @ q - np.float32(.2)*logd
        if method == "rp_links":
            v = smoothed @ q
            return (v - v.mean()) / max(v.std(), 1e-8) - logd
        s = m @ fp
        if method == "logistic":
            return features(s, logd, links) @ beta
        if method == "morgan":
            return s
        if method == "morgan_links":
            return (links @ (s**4)) / np.exp(logd)
        raise ValueError(method)

    return groups, score


def cut(scores, known, order):
    # One outcome per validation compound. A fully protected row has minimum +inf.
    lowest = np.where(known, scores, np.inf).min(axis=1)
    floor = np.partition(lowest, order-1)[order-1]
    assert (lowest < floor).sum() < order
    return floor


def top(a, k, keep):
    ids = np.argsort(-np.where(keep, a, -np.inf), kind="stable")[:, :k]
    chosen = np.zeros_like(keep)
    np.put_along_axis(chosen, ids, True, axis=1)
    return chosen & keep


def bench(queries, x, cp, rp, groups, gates, basis):
    """Compare full search with scoring contiguous runs of accepted groups only."""
    perm = np.argsort(groups, kind="stable")
    sorted_rna = rp[perm]
    runs = np.r_[0, np.cumsum(np.bincount(groups))]
    projected = np.ascontiguousarray(rp @ basis)

    def select(s, k):
        # Keep ties in input (RNA ID) order.
        floor = np.partition(s, -k)[-k]
        ids = np.flatnonzero(s >= floor)
        return ids[np.argsort(-s[ids], kind="stable")[:k]]

    def gated(q, keep, saved):
        bounds = runs[np.flatnonzero(np.diff(np.r_[False, keep, False]))]
        s = np.full(len(perm), -np.inf, np.float32)
        for a, b in bounds.reshape(-1, 2):
            s[perm[a:b]] = sorted_rna[a:b] @ q
        if saved is not None and saved.size:
            s[saved] = rp[saved] @ q
        return select(s, 100)

    times = []
    names = ["none", *gates, "rp_cos_veto"]
    for r in range(6):
        for i in queries:
            for name in (names[::-1] if (r+i) % 2 else names):
                q = cp[i]
                if name == "none":
                    start = ready = perf_counter_ns()
                    ids = select(rp @ q, 100)
                else:
                    method = name.removesuffix("_veto")
                    fn, threshold = gates[method]
                    start = perf_counter_ns()
                    unit = q / np.linalg.norm(q) if method.startswith("rp_") else None
                    keep = np.r_[fn(method, x[i], unit) >= threshold, True]
                    saved = None
                    if method != name:
                        ids = select(projected @ (q @ basis), 256)
                        saved = ids[~keep[groups[ids]]]
                    ready = perf_counter_ns()
                    ids = gated(q, keep, saved)
                end = perf_counter_ns()
                if r:
                    times.append((i, name, (ready-start)/1e3, (end-start)/1e3))
                else:
                    ref = rp @ q
                    if name != "none":
                        mask = keep[groups]
                        if saved is not None:
                            mask[saved] = True
                        ref[~mask] = -np.inf
                    # Independent BLAS calls can round boundary ties differently.
                    if set(ids) != set(select(ref, 100)):
                        assert np.min(ref[ids]) >= np.partition(ref, -100)[-100] - 1e-6
    return times


def run(out):
    data = catalogue()
    x = fingerprints(data["compounds"])
    y = np.zeros((len(x), len(data["rnas"])), bool)
    for i, ids in data["positive"].items():
        y[i, list(ids)] = True
    with (ROOT / "runs/smrtnet4_20261224/folds.csv").open() as stream:
        baseline = {int(r["fold"]): r for r in csv.DictReader(stream) if r["method"] == "masked"}
    rows, times, losses = [], [], []
    for f, split in data["splits"].items():
        tr, va, te = [np.array(split[k]) for k in ("train", "validation", "test")]
        cp, rp = masked(f, split)
        unit = cp / np.linalg.norm(cp, axis=1, keepdims=True)
        groups, score = make_scorers(x[tr], cp[tr], y[tr])
        truth = y[te]
        full = cp[te] @ rp.T
        valid = truth.any(0)
        # Optional veto. This projection never adds new exclusions.
        basis = np.linalg.eigh(rp.T @ rp)[1][:, -16:]
        low = (cp[te] @ basis) @ (rp @ basis).T
        protect = top(low, 256, np.ones_like(truth))
        gates = {}
        # Split-conformal order for nominal 95% coverage of the whole positive set.
        order95 = (len(va)+1)//20
        assert order95 in (1, 2)
        rules = {}
        for name in ("morgan", "morgan_links", "logistic", "rp_cos", "rp_links"):
            def scores(ids):
                return np.stack([np.r_[score(name, x[i], unit[i]), np.float32(np.inf)][groups]
                                 for i in ids])
            validation = scores(va)
            tested = scores(te)
            for order in (1, 2, 5):
                floor = cut(validation, y[va], order)
                if order == 1:
                    gates[name] = score, floor
                rules[name, order] = (floor, tested >= floor)
        for method in ("morgan_links", "rp_cos"):
            rules[method, "q05"] = rules[method, order95]
        a, b = [rules[m, "q05"] for m in ("morgan_links", "rp_cos")]
        rules["union", "q05"] = ("", a[1] | b[1])
        for (name, order), (floor, accepted) in rules.items():
            for veto in (False, True):
                passed = accepted | (protect & veto)
                assert passed[:, groups == len(tr)].all()
                for i, j in zip(*np.where(~passed & truth)):
                    losses.append(dict(fold=f, method=name, order=order, veto=veto,
                                       compound_id=int(te[i]), rna_id=int(j)))
                for direction, k in (("c2r", 100), ("r2c", 5)):
                    def orient(a):
                        return a if direction == "c2r" else a[:, valid].T
                    labels, s, keep = map(orient, (truth, full, passed))
                    base = top(s, k, np.ones_like(keep))
                    chosen = top(s, k, keep)
                    ref = "compound_recall100" if direction == "c2r" else "rna_recall5"
                    def recall(mask):
                        return ((mask & labels).sum(1) / labels.sum(1)).mean()
                    np.testing.assert_allclose(recall(base), float(baseline[f][ref]), atol=1e-12, rtol=0)
                    lost = labels & ~keep
                    assert np.array_equal(base & ~chosen, base & ~keep)
                    rows.append(dict(fold=f, method=name, order=order, veto=veto, direction=direction,
                                     n_cal=len(va), floor=float(floor) if name != "union" else "",
                                     rank=order95 if order == "q05" else order, n_query=len(s),
                                     candidates=int(s.size), excluded=int((~keep).sum()),
                                     positives=int(labels.sum()), lost=int(lost.sum()),
                                     affected=int(lost.any(1).sum()), top_lost=int((base & ~keep).sum()),
                                     hit_lost=int((base & lost).sum()), hit_added=int((chosen & ~base & labels).sum()),
                                     recall=float(recall(chosen))))
        times.extend(bench(te, x, cp, rp, groups, gates, basis))
        print("Completed fold", f)
    summary = []
    for key in dict.fromkeys((r["method"], r["order"], r["veto"], r["direction"]) for r in rows):
        selected = [r for r in rows if (r["method"], r["order"], r["veto"], r["direction"]) == key]
        assert len(selected) == 5 and sum(r["positives"] for r in selected) == 3843
        totals = {k: sum(r[k] for r in selected)
                  for k in ("n_query", "candidates", "excluded", "positives", "lost", "affected",
                            "top_lost", "hit_lost", "hit_added")}
        summary.append(dict(zip(("method", "order", "veto", "direction"), key), **totals,
                            reduction=totals["excluded"]/totals["candidates"],
                            retention=1-totals["lost"]/totals["positives"],
                            recall=np.mean([r["recall"] for r in selected])))
    speed = []
    for method in dict.fromkeys(r[1] for r in times):
        items = np.array([r[2:] for r in times if r[1] == method])
        assert len(items) == 5 * 207
        speed.append(dict(method=method, measurements=len(items), screen_median_us=np.median(items[:, 0]),
                          total_median_us=np.median(items[:, 1]), total_p95_us=np.percentile(items[:, 1], 95)))
    out.mkdir(parents=True, exist_ok=True)
    for name, table in (("folds", rows), ("summary", summary), ("speed", speed), ("losses", losses)):
        write_csv(out/f"{name}.csv", table)
    write_json(out/"check.json", dict(job=os.getenv("JOB_ID"), host=platform.node(), numpy=np.__version__,
                                      source_hash=sha(__file__), data_hash=sha(ROOT/"data/SMRTnet_data.txt")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT)
    with threadpool_limits(limits=1):
        run(parser.parse_args().out)
