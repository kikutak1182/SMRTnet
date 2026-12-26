"""Cross-fitted RNA-side surrogates for pre-encoding candidate selection."""
import csv
from copy import deepcopy
from itertools import islice
import os
import platform
from statistics import mean
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from experiments.riboprint_prefilter import cheap_query as query
from experiments.riboprint_prefilter import scale_data as scale
from retrieval import dual_inductive as enc
from retrieval.retrieval_validation_audit import ROOT, catalogue, read_json, sha, write_csv, write_json

OUTPUT = ROOT / "results/riboprint_prefilter/cheap_bank"
METHODS = ("zero", "mean", "ridge", "ridge_pos")
WIDTH, K, N, SAMPLE = 4096, 100, 100_000, 1024
BUDGETS = (100, 128, 150, 200, 300, 500, 1000, 2000, 4000)


def features(pairs, positional=False):
    if not positional:
        return F.normalize(enc.rna_inputs(pairs), dim=1)
    # Position-wise one-hot representations, normalized separately from the sketch.
    def block(column, alphabet):
        idx = torch.tensor([[alphabet.index(c) for c in pair[column]] for pair in pairs])
        return F.one_hot(idx, len(alphabet)).flatten(1).float()
    return F.normalize(torch.cat([block(0, "AUCG"), block(1, ".()")], 1), dim=1)


def surrogate(teacher, method, x, z):
    """Fold a linear predictor of normalized frozen features into RNA tower weights."""
    if method in ("mean", "zero"):
        matrix = torch.zeros(x.shape[1], z.shape[1])
        intercept = z.mean(0) if method == "mean" else torch.zeros(z.shape[1])
    else:
        matrix, intercept = query.solve_affine(x, z, penalty=0.1)
    proxy = deepcopy(teacher)
    for head in proxy.heads:
        layer = head.rna[1]
        wx, wz = layer.weight.split((WIDTH, z.shape[1]), 1)
        new = torch.nn.Linear(matrix.shape[0], wx.shape[0])
        adjusted = wz @ matrix.T
        adjusted[:, :WIDTH] += wx
        new.weight.copy_(adjusted * (16 / query.SQRT2))
        new.bias.copy_(layer.bias + (wz @ intercept) * (16 / query.SQRT2))
        head.rna[1] = new
    proxy.eval()
    control = x[:32]
    ref = torch.cat([control[:, :WIDTH], control @ matrix + intercept], 1)
    expected = teacher.encode_rna({"both": ref * (16 / query.SQRT2)})
    actual = proxy.encode_rna({"both": control})
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=0)
    return proxy


def evaluate(fold, baseline, scores, truth=None, seen=None):
    """Keep highest proxy scores, then select K by exact RiboPrint score, ID ascending."""
    n = baseline.shape[1]
    budgets = set(BUDGETS)
    if truth is None:
        budgets.update(round(n * b / 6129) for b in (200, 500, 1000, 2000))
    full = np.argsort(-baseline, axis=1, kind="stable")
    top_ids = full[:, :K]
    base = np.zeros_like(baseline, dtype=bool)
    np.put_along_axis(base, top_ids, True, axis=1)
    for name, s in scores.items():
        rank = query.rank(s)
        needed = np.take_along_axis(rank, top_ids, 1).max(1)
        for size in sorted(budgets):
            mask = rank <= size
            overlap = np.sum(mask & base, 1)
            distinct = np.logical_or.accumulate(mask, axis=0).sum(1)
            # If all queries arrive together, every shortlisted RNA can be
            # reused by every query at the same exact RNA encoding cost.
            union = np.broadcast_to(mask.any(0), mask.shape)
            shared = np.sum(base & union, 1)
            assert (shared >= overlap).all() and union[0].sum() == distinct[-1]
            result = dict(fold=fold, method=name, budget=size, queries=len(s), bank_size=n,
                          common_top=int(overlap.sum()), min_common=int(overlap.min()),
                          identical=int((overlap == K).sum()), max_needed=int(needed.max()),
                          unique_5=int(distinct[4]), unique_10=int(distinct[9]),
                          unique_all=int(distinct[-1]), top_fraction=float(overlap.mean()/K),
                          shared_top=int(shared.sum()), shared_min=int(shared.min()),
                          shared_identical=int((shared == K).sum()),
                          shared_fraction=float(shared.mean()/K))
            if truth is not None:
                result.update(positives=int(truth.sum()), unseen=int(truth[:, ~seen].sum()),
                              baseline_hits=int((truth & base).sum()),
                              baseline_recall=float(((base & truth).sum(1)/truth.sum(1)).mean()))
                for prefix, allowed in [("", mask), ("shared_", union)]:
                    eligible = np.take_along_axis(allowed, full, 1)
                    final = np.zeros_like(base)
                    np.put_along_axis(final, full, eligible & (eligible.cumsum(1) <= K), axis=1)
                    assert np.all(final.sum(1) == K) and np.array_equal(final & base, allowed & base)
                    lost = truth & ~allowed
                    result[prefix + "lost"] = int(lost.sum())
                    result[prefix + "lost_unseen"] = int(lost[:, ~seen].sum())
                    result[prefix + "dropped"] = int((base & lost).sum())
                    result[prefix + "gained"] = int((final & truth & ~base).sum())
                    result[prefix + "recall"] = float(((final & truth).sum(1)/truth.sum(1)).mean())
            yield result


def public(data, fold, split, x, augmented, groups):
    models, vectors, _ = query.load(fold, split)
    cp, rp = vectors["masked"]
    test = split["test"]
    labels = np.zeros((len(cp), len(rp)), dtype=bool)
    for cid, pos in data["positive"].items():
        labels[cid, sorted(pos)] = True
    seen = labels[split["train"]].any(0)
    with np.load(enc.DEFAULT / f"public{fold}.npz") as bank:
        z = F.normalize(torch.from_numpy(bank["rna"]), dim=1)
    teacher = models["masked"]
    encoded = teacher.encode_rna({"both": torch.cat([x, z], 1) * (16/query.SQRT2)})
    np.testing.assert_allclose(encoded.numpy(), rp*query.SQRT2, atol=2e-6, rtol=0)
    baseline = cp[test] @ rp.T
    cr, rr = vectors["raw"]
    predictions = {"raw": cr[test] @ rr.T}
    for name in METHODS:
        features_in = augmented if name == "ridge_pos" else x
        bank = np.empty_like(rp)
        for group in range(3):
            ids = np.flatnonzero(seen & (groups != group))
            train = np.random.default_rng(42 + group).choice(ids, SAMPLE, replace=False)
            holdout = np.flatnonzero(groups == group)
            assert not np.intersect1d(train, holdout).size
            proxy = surrogate(teacher, name, features_in[train], z[train])
            bank[holdout] = proxy.encode_rna({"both": features_in[holdout]}).numpy()
        predictions[name] = cp[test] @ bank.T
    rows = list(evaluate(fold, baseline, predictions, labels[test], seen))
    with (query.SOURCE / "folds.csv").open() as f:
        original = {row["method"]: float(row["compound_recall100"])
                    for row in csv.DictReader(f) if int(row["fold"]) == fold}
    np.testing.assert_allclose(rows[0]["baseline_recall"], original["masked"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(rows[0]["recall"], original["raw"], rtol=0, atol=1e-12)
    return rows, (test, teacher, cp, z, seen)


def large(data, inputs, x, augmented):
    """Out-of-catalogue RNA fidelity with exact CV1 compound query vectors."""
    test, teacher, cp, z, seen = inputs
    meta = read_json(scale.REPORT)
    assert sha(scale.OUTPUT) == meta["sha256"] and meta["fold"] == 1
    source = scale.SOURCE / "data/windows.tsv"
    assert sha(source) == meta["input_sha256"][str(source.relative_to(ROOT))]
    with source.open() as stream:
        pairs = [(r["sequence"], r["structure"]) for r in
                 islice(csv.DictReader(stream, delimiter="\t"), N)]
    assert len(pairs) == N
    seqs = {s for s, _ in pairs}
    pool = [i for i, (s, _) in enumerate(data["rnas"]) if seen[i] and s not in seqs]
    train = np.random.default_rng(42).choice(pool, SAMPLE, replace=False)
    timings, proxies = {}, {}
    for name in METHODS:
        now = perf_counter()
        fit_x = augmented if name == "ridge_pos" else x
        proxies[name] = surrogate(teacher, name, fit_x[train], z[train])
        timings["fit_" + name] = perf_counter() - now
    reference = np.load(scale.OUTPUT, mmap_mode="r")[:N]
    full = cp[test] @ reference.T
    predictions = {key: np.empty_like(full) for key in METHODS}
    times = dict.fromkeys(["kmer", "position", *METHODS], 0.)
    for first in range(0, N, 2000):
        batch = pairs[first:first+2000]
        now = perf_counter()
        bx = features(batch)
        times["kmer"] += perf_counter() - now
        now = perf_counter()
        bx_aug = torch.cat([bx, features(batch, True)], dim=1)
        times["position"] += perf_counter() - now
        for key in np.roll(METHODS, first // 2000 % len(METHODS)):
            now = perf_counter()
            bank = proxies[key].encode_rna({"both": bx_aug if key == "ridge_pos" else bx}).numpy()
            times[key] += perf_counter() - now
            predictions[key][:, first:first+len(batch)] = cp[test] @ bank.T
    timings.update(times)
    return list(evaluate(1, full, predictions)), timings


def summary(rows):
    for method in ("raw", *METHODS):
        for budget in BUDGETS:
            group = [v for v in rows if (v["method"], v["budget"]) == (method, budget)]
            assert len(group) == 5
            sums = {k: sum(v[k] for v in group) for k in (
                "queries", "bank_size", "common_top", "identical", "unique_5", "unique_10",
                "unique_all", "positives", "lost", "unseen", "lost_unseen",
                "baseline_hits", "dropped", "gained", "shared_top", "shared_identical",
                "shared_lost", "shared_lost_unseen", "shared_dropped", "shared_gained")}
            assert sums["positives"] == 3843 and sums["queries"] == 207
            yield dict(method=method, budget=budget, **sums,
                       max_needed=max(r["max_needed"] for r in group),
                       min_common=min(r["min_common"] for r in group),
                       top_fraction=sums["common_top"] / (K * sums["queries"]),
                       hits_retained=1-sums["dropped"]/sums["baseline_hits"],
                       positives_retained=1-sums["lost"]/sums["positives"],
                       unique_fraction=sums["unique_all"]/sums["bank_size"],
                       baseline_recall=mean(r["baseline_recall"] for r in group),
                       shared_min=min(r["shared_min"] for r in group),
                       shared_fraction=sums["shared_top"] / (K * sums["queries"]),
                       shared_recall=mean(r["shared_recall"] for r in group),
                       recall=mean(r["recall"] for r in group))


@torch.inference_mode()
def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    data = catalogue()
    rnas = data["rnas"]
    x = features(rnas)
    augmented = torch.cat([x, features(rnas, True)], dim=1)
    # All structures of a sequence share a proxy holdout assignment.
    seqs = sorted({s for s, _ in rnas})
    assignment = dict(zip(seqs, np.random.default_rng(42).permutation(len(seqs)) % 3))
    groups = np.array([assignment[s] for s, _ in rnas])
    rows = []
    for f, split in data["splits"].items():
        fold_rows, inputs = public(data, f, split, x, augmented, groups)
        if f == 1:
            fold1 = inputs
        rows.extend(fold_rows)
        print("Public", f, flush=True)
    write_csv(OUTPUT / "folds.csv", rows)
    write_csv(OUTPUT / "summary.csv", summary(rows))
    large_rows, times = large(data, fold1, x, augmented)
    write_csv(OUTPUT / "large.csv", large_rows)
    write_json(OUTPUT / "checks.json", dict(
        script=sha(__file__), cheap_query=sha(query.__file__), scale_data=sha(scale.REPORT),
        job=os.getenv("JOB_ID"), host=platform.node(), torch=str(torch.__version__),
        numpy=np.__version__, group_sizes=np.bincount(groups).tolist(), fit_size=SAMPLE,
        large_candidate_count=N, cpu_seconds=times, seed=42))
    print("Done", times)


if __name__ == "__main__":
    main()
