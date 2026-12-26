"""SMILES-side proxies for frozen RiboPrint. See results/riboprint_prefilter/cheap_query/."""
import argparse
import csv
import math
import os
import platform
from pathlib import Path
from statistics import mean
from time import perf_counter_ns

import numpy as np
import torch
from torch.nn import functional as F

from retrieval import dual_inductive as enc
from retrieval.retrieval_validation_audit import (
    ROOT, LOCAL, catalogue, read_json, sha, write_csv, write_json,
)

SOURCE = ROOT / "runs/smrtnet4_20261224"
OUTPUT = ROOT / "results/riboprint_prefilter/cheap_query"
SQRT2 = math.sqrt(2)
K = 100


def load(fold, split):
    """Recover both teacher and separately trained raw heads, including fold 5."""
    directory = SOURCE / f"fold{fold}"
    checkpoint = enc.OUTPUT / f"fold{fold}.pt"
    info = read_json(checkpoint.with_suffix(".json"))
    assert info["split"] == split
    for path, digest in info["sources"].items():
        assert sha(ROOT / path) == digest
    assert sha(checkpoint) == info["checkpoint_sha256"]
    assert sha(checkpoint.with_suffix(".npz")) == info["embeddings_sha256"]
    archive = torch.load(checkpoint, weights_only=True, map_location="cpu")
    assert archive["recipes"] == info["selected"]
    models, vectors = {}, {}
    for name in ["masked", "raw"]:
        if name in archive["recipes"]:
            block = archive["recipes"].index(name)
            members = archive["members"][2 * block:2 * block + 2]
            with np.load(checkpoint.with_suffix(".npz")) as z:
                pair = tuple(z[field][:, 256 * block:256 * block + 256].copy()
                             for field in ("compound", "rna"))
        else:
            assert name == "raw" and fold == 5
            meta = read_json(directory / "done.json")
            assert meta["split"] == split
            assert sha(directory / "raw.pt") == meta["stats"]["raw"]["checkpoint"]
            assert sha(directory / "raw.npz") == meta["stats"]["raw"]["vectors"]
            members = torch.load(directory / "raw.pt", weights_only=True,
                                 map_location="cpu")["members"]
            with np.load(directory / "raw.npz") as z:
                pair = (z["compound"], z["rna"])
        assert [m["seed"] for m in members] == list(enc.SEEDS)
        models[name] = enc.Ensemble(members)
        vectors[name] = pair
    with np.load(enc.DEFAULT / f"public{fold}.npz") as z:
        frozen = F.normalize(torch.from_numpy(z["compound"]), dim=1)
    return models, vectors, frozen


def solve_affine(x, z, penalty=0.1):
    """Regress normalized frozen inputs on normalized Morgan. Pass training rows only."""
    x, z = x.double(), z.double()
    xm, zm = x.mean(0), z.mean(0)
    a = x - xm
    weights = a.T @ torch.linalg.solve(a @ a.T + penalty * torch.eye(len(a)), z - zm)
    return weights.float(), (zm - xm @ weights).float()


def fused_heads(teacher, weights, bias):
    """Compose z_hat=xB+b with each first linear layer. Input is just unit Morgan."""
    from copy import deepcopy
    proxy = deepcopy(teacher)
    for tower in proxy.heads:
        layer = tower.chemical[1]
        wx, wz = layer.weight.split((weights.shape[0], weights.shape[1]), dim=1)
        compressed = torch.nn.Linear(wx.size(1), wx.size(0))
        scale = 16 / SQRT2
        with torch.no_grad():
            compressed.weight.copy_((wx + wz @ weights.T) * scale)
            compressed.bias.copy_(layer.bias + (wz @ bias) * scale)
        tower.chemical[1] = compressed
    return proxy.eval()


def references(data, split, models, vectors, frozen, x):
    train = split["train"]
    teacher = models["masked"]
    cp, rp = vectors["masked"]
    cr, rr = vectors["raw"]
    # Saved two-recipe blocks have norm 1/sqrt(2), while the separate raw fold 5 is unit.
    unit_c = F.normalize(torch.from_numpy(cr), dim=1).numpy()
    unit_r = F.normalize(torch.from_numpy(rr), dim=1).numpy()
    def encode(z):
        return teacher.encode_compound({"both": torch.cat((x, z), 1) * (16 / SQRT2)})
    np.testing.assert_allclose(encode(frozen).numpy(), cp * SQRT2, atol=2e-6)
    np.testing.assert_allclose(models["raw"].encode_compound({"raw": x * 16}).numpy(),
                               unit_c, atol=2e-6)
    weights, bias = solve_affine(x[train], frozen[train])
    proxy = fused_heads(teacher, weights, bias)
    approx = proxy.encode_compound({"both": x})
    error = float((approx - encode(x @ weights + bias)).abs().max())
    assert error < 2e-6
    # Reproduce public single-model rankings on original saved vectors, and scale
    # inner products to the same unit convention for the equal-weight mixture.
    scale = 2 if np.linalg.norm(cr[0]) < 0.9 else 1
    scores = {
        "teacher": (cp @ rp.T) * 2,
        "raw": (cr @ rr.T) * scale,
        "zero": encode(torch.zeros_like(frozen)).numpy() @ rp.T * SQRT2,
        "mean": encode(frozen[train].mean(0).expand_as(frozen)).numpy() @ rp.T * SQRT2,
        "ridge": approx.numpy() @ rp.T * SQRT2,
    }
    scores["blend"] = (scores["ridge"] + scores["raw"]) / 2
    assert all(np.isfinite(s).all() for s in scores.values())
    return scores, proxy, unit_r, error


def rank(scores):
    return np.argsort(np.argsort(-scores, axis=1, kind="stable"), axis=1) + 1


def evaluate(fold, split, labels, scores, x):
    te, va = split["test"], split["validation"]
    similarities = (x @ x[split["train"]].T).amax(1).numpy()
    for direction, k in (("c2r", K), ("r2c", 5)):
        def orient(v, ids):
            s = v[ids]
            return s if direction == "c2r" else s.T[labels[ids].any(0)]

        y = orient(labels, te)
        base_rank = rank(orient(scores["teacher"], te))
        base = base_rank <= k
        for name, s in scores.items():
            if name == "teacher":
                policies = {"direct": base}
            else:
                cheap = rank(orient(s, te))
                policies = {"direct": cheap <= k}
                budgets = (128, 200, 300, 600, 1200, 3000) if direction == "c2r" else (8, 10, 15, 20)
                for size in budgets:
                    policies[f"top{size}"] = cheap <= size
                # Calibrate only on validation rows. Reverse candidate pool size varies by
                # fold and split, so use a fraction of the candidate count, rounded up.
                vr = rank(orient(s, va))
                for cal, target in (("all", orient(labels, va)),
                                    ("hits", orient(labels, va) &
                                     (rank(orient(scores["teacher"], va)) <= k))):
                    size = math.ceil(int(vr[target].max()) * cheap.shape[1] / vr.shape[1])
                    policies[f"val_{cal}"] = cheap <= max(size, k)
                if direction == "c2r" and name in ("ridge", "blend"):
                    for fraction in (0.25, 0.5, 0.75):
                        floor = np.quantile(similarities[va], 1 - fraction)
                        exit_early = similarities[te] >= floor
                        policies[f"exit{int(100 * fraction)}"] = np.where(
                            exit_early[:, None], cheap <= k, np.ones_like(y))
            for policy, mask in policies.items():
                # Simulate exact teacher reranking by scanning the full teacher order.
                # This preserves tie order by original candidate ID.
                order = np.argsort(base_rank, axis=1)
                keep = np.take_along_axis(mask, order, axis=1)
                final = np.zeros_like(y)
                np.put_along_axis(final, order, keep & (keep.cumsum(1) <= k), axis=1)
                assert np.all(final.sum(1) == k)
                assert np.array_equal(base & mask, base & final)
                early = mask.sum(1) == k
                yield dict(fold=fold, direction=direction, method=name, policy=policy,
                           queries=len(y), candidates=y.size, kept=int(mask.sum()),
                           skipped_teacher=int(early.sum()) if direction == "c2r" and name != "teacher" else 0,
                           positives=int(y.sum()), lost=int((y & ~mask).sum()),
                           no_positive_left=int((~(y & mask).any(1)).sum()),
                           baseline_top=int(base.sum()), common_top=int((base & final).sum()),
                           identical_queries=int((base == final).all(1).sum()),
                           baseline_hits=int((base & y).sum()), dropped=int((base & y & ~final).sum()),
                           gained=int((final & y & ~base).sum()),
                           recall=float(((final & y).sum(1) / y.sum(1)).mean()))


def summarize(rows):
    records = []
    for key in dict.fromkeys((r["direction"], r["method"], r["policy"]) for r in rows):
        group = [r for r in rows if (r["direction"], r["method"], r["policy"]) == key]
        assert len(group) == 5
        totals = {field: sum(r[field] for r in group) for field in group[0]
                  if field not in ("fold", "direction", "method", "policy", "recall")}
        assert totals["positives"] == 3843
        records.append(dict(direction=key[0], method=key[1], policy=key[2], **totals,
                            reduction=1 - totals["kept"] / totals["candidates"],
                            retention=1 - totals["lost"] / totals["positives"],
                            top_retention=totals["common_top"] / totals["baseline_top"],
                            hit_retention=1 - totals["dropped"] / totals["baseline_hits"],
                            recall=mean(r["recall"] for r in group)))
    return records


def benchmark(fold, split, data, models, vectors, proxy, unit_r, scores, live):
    # Time one query at a time on warm, loaded models, with the RNA index in memory.
    if live:
        from retrieval.local_inference import LocalRetrievalModel
        checkpoint = LOCAL / f"fold{fold}/C_seed42/best.pt"
        assert sha(checkpoint) == read_json(
            ROOT / f"runs/dual_search_20261218/fold{fold}/export.json")["base_checkpoint"]
        backend = LocalRetrievalModel(checkpoint, device="cpu").backend
    rows = []
    methods = ["ridge", "raw", "blend"] + (["teacher"] if live else [])
    rp = vectors["masked"][1] * SQRT2
    for i, cid in enumerate([*split["test"][:2], *split["test"]]):
        smi = data["compounds"][cid]
        for method in methods[i % len(methods):] + methods[:i % len(methods)]:
            start = perf_counter_ns()
            fp = F.normalize(enc.chemical_inputs([smi]), dim=1)
            fp_end = perf_counter_ns()
            if method == "teacher":
                frozen = F.normalize(backend._encode_compound_one(smi), dim=1)
                q = models["masked"].encode_compound(
                    {"both": torch.cat((fp, frozen), 1) * (16 / SQRT2)}).numpy()[0]
            if method in ("ridge", "blend"):
                q = proxy.encode_compound({"both": fp}).numpy()[0]
            if method in ("raw", "blend"):
                qr = models["raw"].encode_compound({"raw": fp * 16}).numpy()[0]
            encoded = perf_counter_ns()
            if method == "raw":
                s = unit_r @ qr
            elif method == "blend":
                s = (rp @ q + unit_r @ qr) / 2
            else:
                s = rp @ q
            ids = np.argsort(-s, kind="stable")[:K]
            end = perf_counter_ns()
            ref = scores[method][cid]
            error = float(np.max(np.abs(s - ref)))
            assert error < 1e-5
            common = len(set(ids) & set(np.argsort(-ref, kind="stable")[:K]))
            if i >= 2:
                rows.append(dict(fold=fold, compound_id=cid, method=method,
                                 fingerprint_ms=(fp_end-start)*1e-6,
                                 encode_ms=(encoded-start)*1e-6, total_ms=(end-start)*1e-6,
                                 top100_common=common, score_max_error=error))
    return rows


@torch.inference_mode()
def run(live, output):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    output.mkdir(exist_ok=True, parents=True)
    meta = dict(job=os.getenv("JOB_ID"), host=platform.node(), script=sha(__file__),
                cpu=next(line.split(":", 1)[1].strip() for line in
                         Path("/proc/cpuinfo").read_text().splitlines() if "model name" in line),
                torch=str(torch.__version__), numpy=np.__version__, live_teacher=live,
                fusion_errors=[])
    data = catalogue()
    x = F.normalize(enc.chemical_inputs(data["compounds"]), dim=1)
    labels = np.zeros((len(data["compounds"]), len(data["rnas"])), bool)
    for cid, target in data["positive"].items():
        labels[cid, sorted(target)] = True
    rows, timing = [], []
    with (SOURCE / "folds.csv").open() as stream:
        expected = {(int(r["fold"]), r["method"]): r for r in csv.DictReader(stream)}
    for fold, split in data["splits"].items():
        models, vectors, frozen = load(fold, split)
        scores, proxy, unit_r, error = references(data, split, models, vectors, frozen, x)
        meta["fusion_errors"].append(error)
        fold_rows = list(evaluate(fold, split, labels, scores, x))
        for r in fold_rows:
            if r["method"] in ("teacher", "raw") and r["policy"] == "direct":
                key = "masked" if r["method"] == "teacher" else "raw"
                metric = "compound_recall100" if r["direction"] == "c2r" else "rna_recall5"
                np.testing.assert_allclose(r["recall"], float(expected[fold, key][metric]), atol=1e-12, rtol=0)
        rows.extend(fold_rows)
        print("Evaluated", fold, flush=True)
        timing.extend(benchmark(fold, split, data, models, vectors, proxy, unit_r, scores, live))
        print("Timed", fold, flush=True)
    summary = summarize(rows)
    write_csv(output / "folds.csv", rows)
    write_csv(output / "summary.csv", summary)
    write_csv(output / "timing.csv", timing)
    times = []
    for method in dict.fromkeys(r["method"] for r in timing):
        sample = [r for r in timing if r["method"] == method]
        assert len(sample) == 207
        for metric in ("fingerprint_ms", "encode_ms", "total_ms"):
            t = [r[metric] for r in sample]
            times.append(dict(method=method, metric=metric, median=float(np.median(t)),
                              p95=float(np.percentile(t, 95)), mean=mean(t),
                              min_top100_common=min(r["top100_common"] for r in sample),
                              max_score_error=max(r["score_max_error"] for r in sample)))
    write_csv(output / "times.csv", times)
    write_json(output / "checks.json", meta)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live-teacher", action="store_true")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    run(args.live_teacher, args.output)
