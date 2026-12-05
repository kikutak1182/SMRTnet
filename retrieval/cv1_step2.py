"""Controlled CV1 comparison: positive-mass/per-positive loss x 1/4 positives."""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from retrieval import cv1_baseline
from retrieval.compare_epochs import sha256

CONDITIONS = (
    ("mass_p1", "positive_mass", 1),
    ("per_positive_p1", "per_positive", 1),
    ("mass_p4", "positive_mass", 4),
    ("per_positive_p4", "per_positive", 4),
)
METRICS = ("recall@100", "hit_rate@100", "recall@500", "mrr@500")


def write_tsv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def selected_row(run):
    summary = json.loads((run / "summary.json").read_text())
    return next(row for row in summary["rows"] if row["epoch"] == summary["best_epoch"])


def verify_control_replay(original, replay):
    before = json.loads((original / "summary.json").read_text())["rows"]
    after = json.loads((replay / "summary.json").read_text())["rows"]
    if len(before) != len(after):
        raise ValueError("Baseline replay has a different epoch count")
    for left, right in zip(before, after):
        for key in left:
            if left[key] is None:
                if right[key] is not None:
                    raise ValueError(f"Baseline replay differs at {key}")
            elif not np.isclose(left[key], right[key], rtol=0, atol=1e-8):
                raise ValueError(f"Baseline replay differs at epoch {left['epoch']}, {key}")


def verify_same_initialization(reference, candidate):
    checkpoints = [torch.load(run / "checkpoints/projection_epoch0.pt", map_location="cpu", weights_only=False)
                   for run in (reference, candidate)]
    for name in ("rna_projection", "compound_projection"):
        left, right = checkpoints[0][name], checkpoints[1][name]
        if left.keys() != right.keys() or any(not torch.equal(left[key], right[key]) for key in left):
            raise ValueError("Controlled conditions do not share the same initial projection weights")


def compare_queries(reference, candidate):
    base_epoch, new_epoch = selected_row(reference)["epoch"], selected_row(candidate)["epoch"]
    reports = [json.loads((run / "validation" / f"epoch{epoch}_queries.json").read_text())
               for run, epoch in ((reference, base_epoch), (candidate, new_epoch))]
    if [row["compound_id"] for row in reports[0]] != [row["compound_id"] for row in reports[1]]:
        raise ValueError("Validation query order differs")
    deltas = []
    for left, right in zip(*reports):
        if left["num_known_positives"] != right["num_known_positives"]:
            raise ValueError("Validation positive labels differ")
        deltas.append({"compound_id": left["compound_id"], "num_known_positives": left["num_known_positives"],
                       "baseline_recall@100": left["recall@100"], "candidate_recall@100": right["recall@100"],
                       "delta": right["recall@100"] - left["recall@100"]})
    return {"improved_queries": sum(row["delta"] > 1e-12 for row in deltas),
            "worsened_queries": sum(row["delta"] < -1e-12 for row in deltas),
            "unchanged_queries": sum(abs(row["delta"]) <= 1e-12 for row in deltas), "queries": deltas}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feature-run", type=Path, default=REPO_ROOT / "retrieval/runs/cv1_baseline_seed42")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "retrieval/runs/cv1_step2")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--epochs", type=int, default=20)
    if (args := parser.parse_args(argv)).epochs < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("epochs must be positive and seeds must be unique")
    args.feature_run = args.feature_run.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()
    return args


def main(argv=None):
    args = parse_args(argv)
    source = json.loads((args.feature_run / "run_manifest.json").read_text())
    if source["status"] != "completed" or source["test_evaluated"]:
        raise ValueError("Use a completed validation-only feature source")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    metadata = {"experiment": "cv1_loss_positive_count_factorial", "seeds": args.seeds,
                "epochs": args.epochs, "conditions": CONDITIONS, "feature_source": str(args.feature_run),
                "feature_cache_sha256": source["feature_cache_sha256"], "split_sha256": source["split_sha256"],
                "source_sha256": source["source_sha256"], "backbone_sha256": source["base_checkpoint_sha256"],
                "selection_metric": "recall@100", "test_evaluated": False,
                "job_id": os.environ.get("JOB_ID"), "device": args.device,
                "orchestrator_sha256": sha256(Path(__file__))}
    cv1_baseline.write_json(args.output_dir / "suite_manifest.json", {**metadata, "status": "running"})
    seed_rows = []
    query_reports = {}
    baseline_replayed = False
    for seed in args.seeds:
        reference = args.output_dir / f"mass_p1_seed{seed}"
        for condition, loss, count in CONDITIONS:
            run = args.output_dir / f"{condition}_seed{seed}"
            if args.device.startswith("cuda"):
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            cv1_baseline.main([
                "--feature-run", str(args.feature_run), "--output-dir", str(run), "--device", args.device,
                "--seed", str(seed), "--epochs", str(args.epochs), "--loss", loss,
                "--positives-per-compound", str(count),
            ])
            gc.collect()
            if condition == "mass_p1" and seed == 42 and args.epochs == source["hyperparameters"]["epochs"]:
                if source["training_seed"] == 42 and source["loss"] == "masked_multi_positive_info_nce_original_label0_weight1":
                    verify_control_replay(args.feature_run, run)
                    baseline_replayed = True
                    print("Seed 42 baseline replay matches all original epoch metrics/losses", flush=True)
            verify_same_initialization(reference, run)
            row = selected_row(run)
            baseline = selected_row(reference)
            change = compare_queries(reference, run)
            query_reports[f"{condition}_seed{seed}"] = change
            seed_rows.append({"condition": condition, "loss": loss, "positives_per_compound": count,
                              "seed": seed, "best_epoch": row["epoch"],
                              **{key: row[key] for key in METRICS},
                              "delta_recall@100": row["recall@100"] - baseline["recall@100"],
                              **{key: change[key] for key in ("improved_queries", "worsened_queries", "unchanged_queries")},
                              "run_dir": str(run)})
            write_tsv(args.output_dir / "seed_results.tsv", seed_rows)
            print(f"Selected {condition} seed={seed} epoch={row['epoch']} Recall@100={row['recall@100']:.6f}", flush=True)
    aggregate = []
    for condition, loss, count in CONDITIONS:
        values = [row for row in seed_rows if row["condition"] == condition]
        row = {"condition": condition, "loss": loss, "positives_per_compound": count, "num_seeds": len(values)}
        for key in METRICS:
            row[f"mean_{key}"] = float(np.mean([item[key] for item in values]))
            row[f"std_{key}"] = float(np.std([item[key] for item in values], ddof=1)) if len(values) > 1 else 0.0
        row["mean_delta_recall@100"] = float(np.mean([item["delta_recall@100"] for item in values]))
        row["seeds_better_than_baseline"] = sum(item["delta_recall@100"] > 1e-12 for item in values)
        aggregate.append(row)
    best = max(aggregate, key=lambda row: row["mean_recall@100"])
    summary = {**metadata, "status": "completed", "baseline_seed42_reproduced": baseline_replayed,
               "same_initialization_verified": True, "best_mean_condition": best["condition"],
               "rows": aggregate, "seed_rows": seed_rows, "elapsed_seconds": time.monotonic() - started}
    write_tsv(args.output_dir / "summary.tsv", aggregate)
    cv1_baseline.write_json(args.output_dir / "summary.json", summary)
    cv1_baseline.write_json(args.output_dir / "query_comparisons.json", query_reports)
    cv1_baseline.write_json(args.output_dir / "suite_manifest.json", summary)
    print(f"Completed comparison: {args.output_dir}; best mean condition={best['condition']}; test withheld", flush=True)


if __name__ == "__main__":
    main()
