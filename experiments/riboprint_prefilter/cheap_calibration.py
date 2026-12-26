"""Separate two-way cross-calibration of the shortlist needed for teacher top-100.

The locked teacher and Morgan proxy are independent of the fold's test subset.
No interaction labels enter this diagnostic. Never use its budgets on the main test.
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.riboprint_prefilter.cheap_query import (
    K, OUTPUT, catalogue, enc, fused_heads, load, rank, solve_affine,
)
from retrieval.retrieval_validation_audit import write_csv

SEED = 20261225


def cutoff(max_ranks, coverage_percent, size):
    """Exact ceil((n+1)*p) using integer arithmetic, including the infinity case."""
    n = len(max_ranks)
    if not n or not 0 < coverage_percent <= 100:
        raise ValueError("Need calibration queries and a coverage in 1..100")
    j = ((n + 1) * coverage_percent + 99) // 100
    return int(np.sort(max_ranks)[j - 1]) if j <= n else size


@torch.inference_mode()
def run(output):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    data = catalogue()
    x = F.normalize(enc.chemical_inputs(data["compounds"]), dim=1)
    details, rows = [], []
    size = len(data["rnas"])
    for fold, split in data["splits"].items():
        tr, te = split["train"], split["test"]
        models, vectors, frozen = load(fold, split)
        teacher, bank = vectors["masked"]
        proxy = fused_heads(models["masked"], *solve_affine(x[tr], frozen[tr]))
        proxy_q = proxy.encode_compound({"both": x[te]}).numpy()
        cheap = rank(proxy_q @ bank.T)
        full = rank(teacher[te] @ bank.T)
        needed = np.where(full <= K, cheap, 0).max(1)
        halves = np.array_split(np.random.default_rng([SEED, fold]).permutation(len(te)), 2)
        for part, test in enumerate(halves):
            cal = halves[1 - part]
            assert not np.intersect1d(test, cal).size
            for i in test:
                details.append(dict(fold=fold, half=part, compound_id=te[i],
                                    max_proxy_rank=int(needed[i]),
                                    overlap100=int(((full[i] <= K) & (cheap[i] <= K)).sum())))
            for p in (90, 95, 99):
                limit = cutoff(needed[cal], p, size)
                covered = int((needed[test] <= limit).sum())
                retained = int(((cheap[test] <= limit) & (full[test] <= K)).sum())
                rows.append(dict(fold=fold, holdout=part, target_pct=p,
                                 calibration=len(cal), queries=len(test), budget=limit,
                                 covered_queries=covered, top100_retained=retained))
    summary = []
    assert len({r["compound_id"] for r in details}) == len(details) == 207
    for p in (90, 95, 99):
        group = [r for r in rows if r["target_pct"] == p]
        n = sum(r["queries"] for r in group)
        total = sum(r["budget"] * r["queries"] for r in group)
        cover = sum(r["covered_queries"] for r in group)
        kept = sum(r["top100_retained"] for r in group)
        summary.append(dict(target_pct=p, queries=n, mean_budget=total / n,
                            reduction=1 - total / (n * size), covered_queries=cover,
                            complete_fraction=cover / n, top_retention=kept / (n * K)))
    output.mkdir(exist_ok=True, parents=True)
    write_csv(output / "teacher_ranks.csv", details)
    write_csv(output / "cross_calibration.csv", rows)
    write_csv(output / "cross_summary.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    run(parser.parse_args().output)
