"""CV1 Top-500 reranking with the original classifier and cached features."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rna_retrieval import ModelBundle
from rna_retrieval.metrics import recall_at_k, hit_rate_at_k, mean_reciprocal_rank
from rna_retrieval.index.brute_force import BruteForceIndex
from rna_model_runtime.runtime import _ProjectionHead

from retrieval import cv1_baseline
from retrieval.compare_epochs import project_features, sha256
from retrieval.cv1_step2 import write_tsv
from retrieval.dataset import read_interactions, prepare_interaction_dataset, released_cv_split
from retrieval.reranker import SMRTnetFusionHead, score_catalog, rerank_candidates

KS = (1, 10, 100, 500)


def ranking_metrics(indices, rna_ids, labels):
    ranked = [[rna_ids[int(index)] for index in row] for row in indices]
    positives = [row.positive_rna_ids for row in labels]
    result = {f"recall@{k}": recall_at_k(ranked, positives, k) for k in KS}
    result.update({f"hit_rate@{k}": hit_rate_at_k(ranked, positives, k) for k in KS})
    result.update({"mrr@500": mean_reciprocal_rank(ranked, positives),
                   "num_queries": len(labels), "num_candidates": len(rna_ids)})
    return result


def oracle_top100(indices, rna_ids, labels):
    """Diagnostic upper bound; ground truth never selects real candidates."""
    recalls = []
    for row, truth in zip(indices, labels):
        count = sum(rna_ids[int(index)] in truth.positive_rna_ids for index in row)
        recalls.append(min(100, count) / len(truth.positive_rna_ids))
    return float(np.mean(recalls))


def verify_full_forward(backend, head, validation, rna_features, compound_features, compound_positions,
                        atol=1e-3, rtol=1e-4):
    """Independent reference: original forward recomputes all four encoders."""
    unique = validation.drop_duplicates("CompoundID")
    ordered = unique.sort_values("SMILES", key=lambda values: values.str.len())
    chosen = ordered.iloc[sorted(set([0, len(ordered) // 2, len(ordered) - 1]))].CompoundID.tolist()
    pairs, references, cached = [], [], []
    backbone = backend._backbone
    device = next(head.parameters()).device
    with torch.inference_mode():
        for cid in chosen:
            rows = validation[validation.CompoundID == cid]
            # Cover positive and original label-0 pairs, not just one easy pair.
            for label in ("1", "0"):
                row = rows[rows.Label == label].iloc[0]
                graph, compound_ids, compound_mask = backend._compound_inputs(row.SMILES)
                local, rna_ids, rna_mask = backend._rna_inputs(row.Sequence, row.Structure)
                reference = backbone(graph.to(device), compound_ids.to(device), compound_mask.to(device),
                                     local.to(device), rna_ids.to(device), rna_mask.to(device)).reshape(-1)
                rna = torch.from_numpy(rna_features[int(row.RNAID):int(row.RNAID) + 1]).to(device)
                compound = torch.from_numpy(compound_features[compound_positions[int(cid)]:compound_positions[int(cid)] + 1]).to(device)
                value = head(rna, compound)
                pairs.append({"compound_id": int(cid), "rna_id": int(row.RNAID), "label": label})
                references.append(reference.item())
                cached.append(value.item())
        rna = torch.from_numpy(np.stack([rna_features[row["rna_id"]] for row in pairs])).to(device)
        compound = torch.from_numpy(np.stack([compound_features[compound_positions[row["compound_id"]]] for row in pairs])).to(device)
        batched = head(rna, compound).cpu().numpy()
    if not np.allclose(references, cached, atol=atol, rtol=rtol):
        raise ValueError(f"Cached fusion differs from original full forward: {references} vs {cached}")
    if not np.allclose(cached, batched, atol=atol, rtol=rtol):
        raise ValueError("Classifier singleton/batch mismatch")
    # Batch order must not influence paired scores.
    with torch.inference_mode():
        reversed_values = head(rna.flip(0), compound.flip(0)).cpu().numpy()[::-1]
        repeated = head(rna, compound).cpu().numpy()
    if not np.allclose(batched, reversed_values, atol=atol, rtol=rtol) or not np.array_equal(batched, repeated):
        raise ValueError("Classifier order/repeatability check failed")
    return {"status": "passed", "num_pairs": len(pairs), "pairs": pairs,
            "full_forward_logits": references, "cached_singleton_logits": cached,
            "cached_batch_logits": batched.tolist(), "atol": atol, "rtol": rtol,
            "max_abs_error_full_vs_cached": float(np.max(np.abs(np.asarray(references) - cached))),
            "max_abs_error_single_vs_batch": float(np.max(np.abs(np.asarray(cached) - batched))),
            "row_order": True, "repeatability": True}


def query_reports(before, after, teacher, rna_ids, labels):
    result = []
    for query, (first, second, truth) in enumerate(zip(before, after, labels)):
        positives = truth.positive_rna_ids
        baseline_count = sum(rna_ids[int(index)] in positives for index in first[:100])
        reranked_count = sum(rna_ids[int(index)] in positives for index in second[:100])
        available = sum(rna_ids[int(index)] in positives for index in first)
        result.append({"compound_id": truth.compound_id, "num_known_positives": len(positives),
            "positives_in_top500": available, "baseline_positives_in_top100": baseline_count,
            "reranked_positives_in_top100": reranked_count,
            "delta_recall@100": (reranked_count - baseline_count) / len(positives),
            "oracle_recall@100_within_top500": min(100, available) / len(positives),
            "reranked_top100": [{"rna_id": rna_ids[int(index)], "classifier_logit": float(teacher[query, index])}
                                for index in second[:100]]})
    return result


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feature-run", type=Path, default=REPO_ROOT / "retrieval/runs/cv1_baseline_seed42")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "retrieval/runs/cv1_step3")
    parser.add_argument("--model", type=Path, default=REPO_ROOT / "model_distribution/rna_compound_model_epoch20_v1_r2")
    parser.add_argument("--retrieval-runs", type=Path, nargs="+", default=[
        REPO_ROOT / f"retrieval/runs/cv1_step2/{condition}_seed{seed}"
        for condition in ("mass_p1", "per_positive_p4") for seed in (42, 43, 44)])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("batch size must be positive")
    for name in ("feature_run", "output_dir", "model"):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    args.retrieval_runs = [path.expanduser().resolve() for path in args.retrieval_runs]
    if len(set(args.retrieval_runs)) != len(args.retrieval_runs):
        parser.error("retrieval runs must be unique")
    return args


def main(argv=None):
    args = parse_args(argv)
    source = read_interactions(REPO_ROOT / "data/SMRTnet_data.txt")
    prepared = prepare_interaction_dataset(source)
    splits = released_cv_split(source)
    expected = cv1_baseline.make_manifest(cv1_baseline.parse_args(["--model", str(args.model)]), splits)
    rna_rows = prepared.drop_duplicates("RNAID").sort_values("RNAID")
    active = set(splits.train.CompoundID) | set(splits.validation.CompoundID)
    compound_rows = prepared[prepared.CompoundID.isin(active)].drop_duplicates("CompoundID").sort_values("CompoundID")
    rna_features, compound_features, _, _ = cv1_baseline.load_feature_cache(
        args.feature_run, expected, rna_rows.RNAID.to_numpy(), compound_rows.CompoundID.to_numpy())
    compound_positions = {int(cid): i for i, cid in enumerate(compound_rows.CompoundID)}
    query_ids, labels = cv1_baseline.validation_relevance(splits.validation)
    query_features = compound_features[[compound_positions[cid] for cid in query_ids]]
    rna_ids = [f"rna_{int(rid):06d}" for rid in rna_rows.RNAID]
    runs = []
    for run in args.retrieval_runs:
        manifest = json.loads((run / "run_manifest.json").read_text())
        if manifest["status"] != "completed":
            raise ValueError(f"Incomplete retrieval run: {run}")
        for key in ("split_sha256", "source_sha256", "base_checkpoint_sha256", "feature_policy",
                    "feature_runtime_fingerprint", "test_evaluated"):
            if manifest[key] != expected[key]:
                raise ValueError(f"Incompatible {key} in {run}")
        if manifest["feature_cache_sha256"] != sha256(args.feature_run / "features.npz"):
            raise ValueError("Retrieval projection was trained on another feature cache")
        path = run / "checkpoints/projection_best.pt"
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if payload["split_sha256"] != manifest["split_sha256"] or payload["base_checkpoint_sha256"] != expected["base_checkpoint_sha256"]:
            raise ValueError("Projection checkpoint provenance mismatch")
        runs.append((run, manifest, path, payload))
    args.output_dir.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    metadata = {"experiment": "cv1_original_smrtnet_top500_reranking", "device": args.device,
        "candidate_k": 500, "num_queries": len(labels), "num_catalog_rna": len(rna_ids),
        "feature_source": str(args.feature_run), "feature_cache_sha256": sha256(args.feature_run / "features.npz"),
        "source_sha256": expected["source_sha256"], "split_sha256": expected["split_sha256"],
        "classifier_backbone_sha256": expected["base_checkpoint_sha256"], "classifier_cv_fold": 1,
        "classifier_score": "raw_logit", "batch_size": args.batch_size,
        "full_catalog_diagnostic": True, "test_evaluated": False, "job_id": os.environ.get("JOB_ID"),
        "code_sha256": {name: sha256(REPO_ROOT / "retrieval" / name) for name in (
            "cv1_step3.py", "reranker.py", "cv1_baseline.py", "compare_epochs.py")}}
    cv1_baseline.write_json(args.output_dir / "run_manifest.json", {**metadata, "status": "running"})
    model = ModelBundle.load(args.model, device=args.device)
    cv1_baseline.write_json(args.output_dir / "runtime_verification.json", model.verify())
    head = SMRTnetFusionHead(model._backend._backbone).to(args.device).eval()
    verification = verify_full_forward(model._backend, head, splits.validation, rna_features, compound_features, compound_positions)
    cv1_baseline.write_json(args.output_dir / "fusion_verification.json", verification)
    print(f"Original full forward vs cached fusion passed: {verification}", flush=True)
    scoring_started = time.monotonic()
    teacher = score_catalog(head, rna_features, query_features, args.batch_size)
    query_positions = {cid: index for index, cid in enumerate(query_ids)}
    scored_reference = [teacher[query_positions[pair["compound_id"]], pair["rna_id"]]
                        for pair in verification["pairs"]]
    if not np.allclose(scored_reference, verification["full_forward_logits"],
                       atol=verification["atol"], rtol=verification["rtol"]):
        raise ValueError("Catalog scoring batches differ from original full forward")
    verification["catalog_batch_matches_full_forward"] = True
    verification["max_abs_error_full_vs_catalog"] = float(np.max(np.abs(
        np.asarray(scored_reference) - verification["full_forward_logits"])))
    cv1_baseline.write_json(args.output_dir / "fusion_verification.json", verification)
    np.savez(args.output_dir / "validation_classifier_scores.npz", logits=teacher,
             compound_ids=np.array(query_ids), rna_ids=rna_rows.RNAID.to_numpy())
    metadata["classifier_scoring_seconds"] = time.monotonic() - scoring_started
    metadata["classifier_scores_sha256"] = sha256(args.output_dir / "validation_classifier_scores.npz")
    full_ranks = np.stack([np.lexsort((np.arange(len(rna_ids)), -row))[:500] for row in teacher])
    full_metrics = ranking_metrics(full_ranks, rna_ids, labels)
    cv1_baseline.write_json(args.output_dir / "full_catalog_classifier_metrics.json", full_metrics)
    rows, reports = [], {}
    for run, manifest, path, payload in runs:
        heads = [_ProjectionHead(256, payload["projection_hidden_dim"], payload["projection_dim"]).to(args.device).eval()
                 for _ in range(2)]
        for projection, name in zip(heads, ("rna_projection", "compound_projection")):
            projection.load_state_dict(payload[name], strict=True)
        rna = project_features(heads[0], rna_features, payload["projection_dim"])
        queries = project_features(heads[1], query_features, payload["projection_dim"])
        candidates, _ = BruteForceIndex(metric="inner_product").build(rna).search(queries, 500)
        before = ranking_metrics(candidates, rna_ids, labels)
        for key, value in payload["validation_metrics"].items():
            if not np.isclose(before[key], value, rtol=0, atol=1e-8):
                raise ValueError(f"First-stage baseline failed to reproduce {key} for {run}")
        reranked = rerank_candidates(candidates, teacher)
        after = ranking_metrics(reranked, rna_ids, labels)
        if before["recall@500"] != after["recall@500"] or before["hit_rate@500"] != after["hit_rate@500"]:
            raise ValueError("Reranking changed the candidate set")
        loss_short = "mass" if manifest["loss_name"] == "positive_mass" else "per_positive"
        condition = f"{loss_short}_p{manifest['hyperparameters']['positives_per_compound']}"
        report = query_reports(candidates, reranked, teacher, rna_ids, labels)
        reports[run.name] = report
        np.savez(args.output_dir / f"{run.name}_rankings.npz", first_stage=candidates, reranked=reranked)
        rows.append({"condition": condition, "seed": manifest["training_seed"], "projection_epoch": payload["epoch"],
            "baseline_recall@100": before["recall@100"], "reranked_recall@100": after["recall@100"],
            "delta_recall@100": after["recall@100"] - before["recall@100"],
            "baseline_hit_rate@100": before["hit_rate@100"], "reranked_hit_rate@100": after["hit_rate@100"],
            "recall@500_ceiling": before["recall@500"], "oracle_recall@100_within500": oracle_top100(candidates, rna_ids, labels),
            "baseline_mrr@500": before["mrr@500"], "reranked_mrr@500": after["mrr@500"],
            "improved_queries": sum(row["delta_recall@100"] > 0 for row in report),
            "worsened_queries": sum(row["delta_recall@100"] < 0 for row in report),
            "unchanged_queries": sum(row["delta_recall@100"] == 0 for row in report),
            "projection_sha256": sha256(path)})
        write_tsv(args.output_dir / "seed_results.tsv", rows)
        print(f"{run.name}: Recall@100 {before['recall@100']:.6f} -> {after['recall@100']:.6f}, "
              f"HitRate@100 {before['hit_rate@100']:.6f} -> {after['hit_rate@100']:.6f}", flush=True)
    aggregates = []
    for condition in dict.fromkeys(row["condition"] for row in rows):
        selected = [row for row in rows if row["condition"] == condition]
        aggregate = {"condition": condition, "num_seeds": len(selected)}
        for key in ("baseline_recall@100", "reranked_recall@100", "delta_recall@100", "baseline_hit_rate@100",
                    "reranked_hit_rate@100", "recall@500_ceiling", "oracle_recall@100_within500",
                    "baseline_mrr@500", "reranked_mrr@500"):
            aggregate[f"mean_{key}"] = float(np.mean([row[key] for row in selected]))
        aggregate["seeds_improved"] = sum(row["delta_recall@100"] > 0 for row in selected)
        aggregates.append(aggregate)
    write_tsv(args.output_dir / "summary.tsv", aggregates)
    summary = {**metadata, "status": "completed", "rows": aggregates, "seed_rows": rows,
               "full_catalog_classifier_metrics": full_metrics, "elapsed_seconds": time.monotonic() - started,
               "baseline_metrics_reproduced": True, "candidate_sets_preserved": True}
    cv1_baseline.write_json(args.output_dir / "summary.json", summary)
    cv1_baseline.write_json(args.output_dir / "query_results.json", reports)
    cv1_baseline.write_json(args.output_dir / "run_manifest.json", summary)
    print(f"Completed reranking: {args.output_dir}; full classifier Recall@100={full_metrics['recall@100']:.6f}; test withheld", flush=True)


if __name__ == "__main__":
    main()
