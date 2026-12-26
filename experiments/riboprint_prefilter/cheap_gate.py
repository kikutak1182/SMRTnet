"""Paired timing of full RiboPrint and train-affinity routing before SMRTnet."""
import argparse
import os
import platform
from pathlib import Path
from statistics import mean
from time import perf_counter_ns

import numpy as np
import torch
from torch.nn import functional as F

from experiments.riboprint_prefilter.cheap_query import (
    K, OUTPUT, SQRT2, catalogue, enc, fused_heads, load, solve_affine,
)
from retrieval.local_inference import LocalRetrievalModel
from retrieval.retrieval_validation_audit import (
    ROOT, LOCAL, read_json, sha, write_csv, write_json,
)


def one_fold(data, fold, split):
    """Select route from Morgan alone, sharing the fingerprint with the chosen model."""
    train, valid, test = (split[key] for key in ("train", "validation", "test"))
    models, vectors, frozen = load(fold, split)
    x = F.normalize(enc.chemical_inputs(data["compounds"]), dim=1)
    tr = x[train]
    proxy = fused_heads(models["masked"], *solve_affine(tr, frozen[train]))
    rp = vectors["masked"][1] * SQRT2
    threshold = float(np.median((x[valid] @ tr.T).amax(1).numpy()))
    checkpoint = LOCAL / f"fold{fold}/C_seed42/best.pt"
    assert sha(checkpoint) == read_json(
        ROOT / f"runs/dual_search_20261218/fold{fold}/export.json")["base_checkpoint"]
    backend = LocalRetrievalModel(checkpoint, device="cpu").backend

    def search(smiles, use_gate):
        start = perf_counter_ns()
        fp = F.normalize(enc.chemical_inputs([smiles]), dim=1)
        before_gate = perf_counter_ns()
        affinity = float((tr @ fp[0]).max()) if use_gate else None
        early = use_gate and affinity >= threshold
        gate_ms = (perf_counter_ns() - before_gate) * 1e-6
        if early:
            q = proxy.encode_compound({"both": fp})
        else:
            z = F.normalize(backend._encode_compound_one(smiles), dim=1)
            q = models["masked"].encode_compound({"both": torch.cat((fp, z), 1) * (16 / SQRT2)})
        ids = np.argsort(-(rp @ q.numpy()[0]), kind="stable")[:K]
        return (perf_counter_ns() - start) * 1e-6, ids, early, affinity, gate_ms

    rows = []
    batch_cheap = proxy.encode_compound({"both": x[test]}).numpy() @ rp.T
    batch_exact = vectors["masked"][0][test] @ rp.T
    for i, cid in enumerate([*test[:2], *test]):
        calls = [True, False] if i % 2 else [False, True]
        results = {gate: search(data["compounds"][cid], gate) for gate in calls}
        if i < 2:
            continue
        exact_ms, full, *_ = results[False]
        routed_ms, out, early, affinity, gate_ms = results[True]
        checked = batch_cheap[i-2] if early else batch_exact[i-2]
        assert set(full) == set(np.argsort(-batch_exact[i-2], kind="stable")[:K])
        assert set(out) == set(np.argsort(-checked, kind="stable")[:K])
        y = data["positive"][cid]
        a, b = set(full), set(out)
        rows.append(dict(fold=fold, compound_id=cid, threshold=threshold,
                         max_cosine=affinity, proxy=int(early), gate_ms=gate_ms,
                         full_ms=exact_ms, routed_ms=routed_ms, shared_top=len(a & b),
                         positives=len(y), full_hits=len(y & a), routed_hits=len(y & b),
                         dropped=len((y & a) - b), gained=len((y & b) - a)))
    return rows


@torch.inference_mode()
def run(output):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    data = catalogue()
    output.mkdir(exist_ok=True, parents=True)
    meta = dict(job=os.getenv("JOB_ID"), host=platform.node(), script=sha(__file__),
                proxy_script=sha(Path(__file__).with_name("cheap_query.py")),
                cpu=next(line.split(":", 1)[1].strip() for line in
                         Path("/proc/cpuinfo").read_text().splitlines() if "model name" in line))
    rows = []
    for fold, split in data["splits"].items():
        rows.extend(one_fold(data, fold, split))
        print("Timed", fold, len(rows), flush=True)
    assert len(rows) == 207 and sum(r["positives"] for r in rows) == 3843
    for key in ["full_ms", "routed_ms", "gate_ms"]:
        t = [r[key] for r in rows]
        meta[key] = dict(median=float(np.median(t)), p95=float(np.percentile(t, 95)), mean=mean(t))
    for key in ["full_hits", "routed_hits"]:
        meta[key] = dict(hits=sum(r[key] for r in rows),
                         recall=mean(mean(r[key] / r["positives"] for r in rows if r["fold"] == f)
                                     for f in data["splits"]))
    for key in ["proxy", "dropped", "gained", "shared_top"]:
        meta[key] = sum(r[key] for r in rows)
    meta["faster_queries"] = sum(r["routed_ms"] < r["full_ms"] for r in rows)
    meta["total_speedup"] = meta["full_ms"]["mean"] / meta["routed_ms"]["mean"]
    write_csv(output / "gate_queries.csv", rows)
    write_json(output / "gate.json", meta)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    run(parser.parse_args().output)
