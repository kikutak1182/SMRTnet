"""Train fresh projections on the released CV1 split and validate every epoch.

The released inference runtime supplies frozen features. Only train labels enter
the optimizer; validation uses the entire RNA catalog, and test is not scored.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rna_retrieval import ModelBundle
from rna_retrieval.config import ModelConfig
from rna_retrieval.evaluation import QueryRelevance
from rna_retrieval.records import RNARecord

from retrieval.compare_epochs import collect_features, evaluate_embeddings, project_features, sha256
from retrieval.dataset import (
    CompoundBalancedBatchSampler, InteractionIndex, prepare_interaction_dataset,
    read_interactions, released_cv_split, write_splits,
)
from retrieval.train import first_unique, masked_multi_positive_info_nce
from retrieval.losses import masked_per_positive_info_nce

LOSSES = {"positive_mass": masked_multi_positive_info_nce,
          "per_positive": masked_per_positive_info_nce}


class CachedProjectionModel(nn.Module):
    """The existing projection architecture and temperature, freshly initialized."""

    def __init__(self, rna_head: nn.Module, compound_head: nn.Module, temperature: float):
        super().__init__()
        self.rna_projection = rna_head
        self.compound_projection = compound_head
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / temperature)))

    def scores(self, compound: torch.Tensor, rna: torch.Tensor) -> torch.Tensor:
        compound = F.normalize(compound, dim=-1, eps=1e-12)
        rna = F.normalize(rna, dim=-1, eps=1e-12)
        return self.logit_scale.exp().clamp(max=100.0) * (compound @ rna.T)


def cached_loss_step(model, train, indices, rna_features, compound_features,
                     compound_positions, interaction_index, loss_name="positive_mass"):
    """Preserve pair sampling, dropout and duplicate handling from train.py."""
    rows = train.iloc[indices]
    device = rna_features.device
    rna_ids = torch.tensor(rows.RNAID.to_numpy(), dtype=torch.long)
    compound_ids = torch.tensor(rows.CompoundID.to_numpy(), dtype=torch.long)
    positions = compound_positions[compound_ids.to(device)]
    if bool((positions < 0).any().item()):
        raise ValueError("Sampled a compound outside the train/validation feature cache")
    compound_ids, compound = first_unique(
        compound_ids, model.compound_projection(compound_features[positions])
    )
    rna_ids, rna = first_unique(
        rna_ids, model.rna_projection(rna_features[rna_ids.to(device)])
    )
    logits = model.scores(compound, rna)
    positives = interaction_index.positive_mask(compound_ids, rna_ids, device=device)
    negatives = interaction_index.negative_mask(compound_ids, rna_ids, device=device)
    return LOSSES[loss_name](logits, positives, negatives)


def validation_relevance(frame):
    """Keep all known positives per compound; never turn unlabelled pairs negative."""
    labels = []
    compound_ids = []
    for cid, rows in frame.groupby("CompoundID", sort=True):
        positives = frozenset(f"rna_{int(rid):06d}" for rid in rows.loc[rows.Label == "1", "RNAID"])
        negatives = frozenset(f"rna_{int(rid):06d}" for rid in rows.loc[rows.Label == "0", "RNAID"])
        if not positives:
            raise ValueError(f"Validation compound {cid} has no positive labels")
        labels.append(QueryRelevance(f"compound_{int(cid):06d}", positives, negatives))
        compound_ids.append(int(cid))
    return compound_ids, labels


def make_manifest(args, splits):
    split_files = {name: args.split_dir / f"smi_{suffix}1.txt"
                   for name, suffix in (("train", "train"), ("validation", "valid"), ("test", "test"))}
    model_manifest = json.loads((args.model / "manifest.json").read_text())
    expected_base = REPO_ROOT / "results/SMRTnet_model/SMRTnet_cv1.pth"
    backbone_sha = sha256(expected_base)
    if model_manifest["artifacts"]["base_model"]["sha256"] != backbone_sha:
        raise ValueError("The runtime bundle does not use the released CV1 backbone")
    return {
        "experiment": "released_cv1_fresh_projection_baseline",
        "split_policy": "released_cv1_compound_lists",
        "backbone_cv_fold": 1,
        "base_checkpoint": str(expected_base),
        "base_checkpoint_sha256": backbone_sha,
        "source_path": str(args.data), "source_sha256": sha256(args.data),
        "split_sha256": {name: sha256(path) for name, path in split_files.items()},
        "split_paths": {name: str(path) for name, path in split_files.items()},
        "split_counts": {name: {
            "compounds": int(frame.CompoundID.nunique()), "pairs": len(frame),
            "positive_pairs": int(frame.Label.eq("1").sum()),
            "original_label0_pairs": int(frame.Label.eq("0").sum()),
        } for name, frame in splits.as_dict().items()},
        "backbone_provenance": "released CV1 filename and repository split lists; original training log not available",
        "feature_runtime_fingerprint": ModelConfig.from_dict(model_manifest).fingerprint,
        "feature_policy": "released_runtime_singleton_fixed_random_map_seed42",
        "candidate_scope": "all_rna", "test_evaluated": False,
        "fresh_projection_initialization": True,
        "loss": ("masked_multi_positive_info_nce_original_label0_weight1" if args.loss == "positive_mass"
                 else "masked_per_positive_info_nce_original_label0_weight1"),
        "loss_name": args.loss,
        "training_seed": args.seed,
        "hyperparameters": {key: getattr(args, key) for key in (
            "epochs", "compounds_per_batch", "positives_per_compound", "negatives_per_compound",
            "learning_rate", "weight_decay", "temperature", "max_grad_norm",
        )},
        "device": args.device,
        "job_id": os.environ.get("JOB_ID"),
        "code_sha256": {name: sha256(REPO_ROOT / "retrieval" / name) for name in (
            "cv1_baseline.py", "dataset.py", "train.py", "compare_epochs.py", "losses.py",
        )},
    }


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def load_feature_cache(run_dir, expected_manifest, rna_ids, compound_ids):
    """Reject another split/backbone/cache, including misaligned record IDs."""
    previous = json.loads((run_dir / "run_manifest.json").read_text())
    if previous.get("status") != "completed" or previous.get("runtime_verification_status") != "passed":
        raise ValueError("Feature source must be a completed, verified experiment")
    for key in ("source_sha256", "split_sha256", "base_checkpoint_sha256", "backbone_cv_fold",
                "feature_runtime_fingerprint", "feature_policy", "candidate_scope", "test_evaluated"):
        if previous.get(key) != expected_manifest[key]:
            raise ValueError(f"Feature source has incompatible {key}")
    path = run_dir / "features.npz"
    if sha256(path) != previous["feature_cache_sha256"]:
        raise ValueError("Feature cache SHA-256 mismatch")
    with np.load(path, allow_pickle=False) as archive:
        if not np.array_equal(archive["rna_ids"], rna_ids) or not np.array_equal(archive["compound_ids"], compound_ids):
            raise ValueError("Feature cache ID order does not match the current input catalog")
        rna = archive["rna"].copy()
        compound = archive["compound"].copy()
    for name, values, ids in (("RNA", rna, rna_ids), ("compound", compound, compound_ids)):
        if values.shape != (len(ids), 256) or values.dtype != np.float32 or not np.isfinite(values).all():
            raise ValueError(f"Invalid {name} cached features")
    checkpoint = torch.load(run_dir / "checkpoints/projection_epoch0.pt", map_location="cpu", weights_only=False)
    if checkpoint["base_checkpoint_sha256"] != expected_manifest["base_checkpoint_sha256"]:
        raise ValueError("Feature source architecture uses a different backbone")
    return rna, compound, int(checkpoint["projection_hidden_dim"]), int(checkpoint["projection_dim"])


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=REPO_ROOT / "data/SMRTnet_data.txt")
    parser.add_argument("--split-dir", type=Path, default=REPO_ROOT / "dataset_cv_best")
    parser.add_argument("--model", type=Path, default=REPO_ROOT / "model_distribution/rna_compound_model_epoch20_v1_r2")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "retrieval/runs/cv1_baseline_seed42")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--compounds-per-batch", type=int, default=2)
    parser.add_argument("--positives-per-compound", type=int, default=1)
    parser.add_argument("--negatives-per-compound", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--temperature", type=float, default=0.07)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--loss", choices=tuple(LOSSES), default="positive_mass")
    parser.add_argument("--feature-run", type=Path, help="Reuse verified raw features from a completed CV1 run")
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args(argv)
    for name in ("epochs", "compounds_per_batch", "positives_per_compound", "negatives_per_compound",
                 "learning_rate", "temperature", "max_grad_norm"):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.weight_decay < 0:
        parser.error("--weight-decay must be nonnegative")
    for name in ("data", "split_dir", "model", "output_dir"):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    if args.feature_run is not None:
        args.feature_run = args.feature_run.expanduser().resolve()
    return args


def main(argv=None):
    args = parse_args(argv)
    source = read_interactions(args.data)
    prepared = prepare_interaction_dataset(source)
    splits = released_cv_split(source, args.split_dir, fold=1)
    manifest = make_manifest(args, splits)
    if args.audit_only:
        print(json.dumps(manifest, indent=2, ensure_ascii=False))
        return
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; run through the GPU qsub wrapper")
    # Never overwrite a completed or partial experiment with a second submission.
    args.output_dir.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    write_json(args.output_dir / "run_manifest.json", {**manifest, "status": "running"})
    write_splits(splits, args.output_dir / "prepared")
    for name in ("checkpoints", "validation"):
        (args.output_dir / name).mkdir()
    print(f"CV1 split: {manifest['split_counts']}; test performance withheld", flush=True)
    rna_rows = prepared.drop_duplicates("RNAID").sort_values("RNAID")
    if rna_rows.RNAID.tolist() != list(range(len(rna_rows))):
        raise ValueError("RNA IDs must align with the full feature catalog")
    records = [RNARecord(f"rna_{int(rid):06d}", seq, struct)
               for rid, seq, struct in rna_rows[["RNAID", "Sequence", "Structure"]].itertuples(index=False, name=None)]
    # Test compound features are not needed, even though all catalog RNA inputs are.
    active_compounds = set(splits.train.CompoundID) | set(splits.validation.CompoundID)
    compound_rows = prepared[prepared.CompoundID.isin(active_compounds)].drop_duplicates("CompoundID").sort_values("CompoundID")
    compound_ids = compound_rows.CompoundID.to_numpy(dtype=np.int64)
    if args.feature_run is None:
        model_bundle = ModelBundle.load(args.model, device=args.device)
        verification = model_bundle.verify()
        backbone = model_bundle._backend._backbone
        for parameter in backbone.parameters():
            parameter.requires_grad_(False)
        runtime_heads = (model_bundle._backend._rna_projection, model_bundle._backend._compound_projection)
        rna_features = collect_features(runtime_heads[0], model_bundle.rna_encoder.encode, records, 32, "RNA features")
        compound_features = collect_features(runtime_heads[1], model_bundle.compound_encoder.encode,
                                             compound_rows.SMILES.tolist(), 32, "Train/validation compound features")
        hidden = runtime_heads[0].layers[0].out_features
        dimension = model_bundle.config.dimension
        head_types = [type(head) for head in runtime_heads]
        np.savez(args.output_dir / "features.npz", rna=rna_features, compound=compound_features,
                 compound_ids=compound_ids, rna_ids=rna_rows.RNAID.to_numpy(dtype=np.int64))
    else:
        from rna_model_runtime.runtime import _ProjectionHead
        rna_features, compound_features, hidden, dimension = load_feature_cache(
            args.feature_run, manifest, rna_rows.RNAID.to_numpy(dtype=np.int64), compound_ids)
        head_types = [_ProjectionHead, _ProjectionHead]
        verification = json.loads((args.feature_run / "runtime_verification.json").read_text())
        shutil.copy2(args.feature_run / "features.npz", args.output_dir / "features.npz")
        manifest["feature_source_run"] = str(args.feature_run)
        print(f"Reused verified features from {args.feature_run}", flush=True)
    write_json(args.output_dir / "runtime_verification.json", verification)
    manifest["feature_cache_sha256"] = sha256(args.output_dir / "features.npz")
    manifest["num_candidates"] = len(records)
    manifest["runtime_verification_status"] = verification["status"]
    # Encoding/runtime loading consume RNG state. Explicitly reseed immediately
    # before constructing new heads so initialization depends only on train seed.
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    fresh_heads = [head_type(256, hidden, dimension) for head_type in head_types]
    model = CachedProjectionModel(*fresh_heads, args.temperature).to(device)
    rna_tensor = torch.from_numpy(rna_features).to(device)
    compound_tensor = torch.from_numpy(compound_features).to(device)
    positions = torch.full((int(prepared.CompoundID.max()) + 1,), -1, dtype=torch.long, device=device)
    positions[torch.tensor(compound_ids, device=device)] = torch.arange(len(compound_ids), device=device)
    validation_ids, labels = validation_relevance(splits.validation)
    query_positions = [int(positions[cid].item()) for cid in validation_ids]
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    sampler = CompoundBalancedBatchSampler(splits.train, compounds_per_batch=args.compounds_per_batch,
        positives_per_compound=args.positives_per_compound, negatives_per_compound=args.negatives_per_compound,
        seed=args.seed)
    interaction_index = InteractionIndex(splits.train)
    rows = []
    global_step = 0
    best = None

    def record_epoch(epoch, mean_loss):
        nonlocal best
        model.eval()
        # Singleton projection and the same exact search/metrics as deployment.
        rna = project_features(model.rna_projection, rna_features, dimension)
        compound = project_features(model.compound_projection, compound_features[query_positions], dimension)
        metrics, queries = evaluate_embeddings(rna, compound, [r.rna_id for r in records], labels)
        row = {"epoch": epoch, "steps": global_step, "train_loss": mean_loss, **metrics}
        rows.append(row)
        payload = {
            "rna_projection": {key: value.detach().cpu() for key, value in model.rna_projection.state_dict().items()},
            "compound_projection": {key: value.detach().cpu() for key, value in model.compound_projection.state_dict().items()},
            "logit_scale": model.logit_scale.detach().cpu(),
            "projection_dim": dimension, "projection_hidden_dim": hidden,
            "base_checkpoint": manifest["base_checkpoint"],
            "base_checkpoint_sha256": manifest["base_checkpoint_sha256"],
            "split_policy": manifest["split_policy"], "split_sha256": manifest["split_sha256"],
            "backbone_cv_fold": 1, "seed": args.seed, "training_seed": args.seed,
            "feature_policy": manifest["feature_policy"],
            "feature_runtime_fingerprint": manifest["feature_runtime_fingerprint"],
            "feature_cache_sha256": manifest["feature_cache_sha256"],
            "source_sha256": manifest["source_sha256"],
            "loss_name": args.loss, "hyperparameters": manifest["hyperparameters"],
            "epoch": epoch, "steps": global_step, "validation_metrics": metrics,
        }
        path = args.output_dir / "checkpoints" / f"projection_epoch{epoch}.pt"
        torch.save(payload, path)
        write_json(args.output_dir / "validation" / f"epoch{epoch}_queries.json", queries)
        if epoch > 0 and (best is None or metrics["recall@100"] > best["recall@100"]):
            best = row
            shutil.copy2(path, args.output_dir / "checkpoints/projection_best.pt")
        summary = {"split": "validation", "candidate_scope": "all_rna", "test_evaluated": False,
                   "selection_metric": "recall@100", "best_epoch": None if best is None else best["epoch"],
                   "rows": rows, "elapsed_seconds": time.monotonic() - started}
        write_json(args.output_dir / "summary.json", summary)
        with (args.output_dir / "summary.tsv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row), delimiter="\t")
            writer.writeheader()
            writer.writerows(rows)
        print(f"epoch={epoch} steps={global_step} loss={mean_loss} "
              f"recall@100={metrics['recall@100']:.6f} hit_rate@100={metrics['hit_rate@100']:.6f} "
              f"recall@500={metrics['recall@500']:.6f}", flush=True)

    # Validation should not change the training RNG stream (including dropout).
    with torch.random.fork_rng(devices=[device.index or 0] if device.type == "cuda" else []):
        record_epoch(0, None)
    for epoch in range(1, args.epochs + 1):
        model.train()
        sampler.set_epoch(epoch - 1)
        losses = []
        for indices in sampler:
            optimizer.zero_grad(set_to_none=True)
            loss = cached_loss_step(model, splits.train, indices, rna_tensor, compound_tensor,
                                    positions, interaction_index, loss_name=args.loss)
            if not bool(torch.isfinite(loss).item()):
                raise RuntimeError(f"Nonfinite loss at epoch {epoch}, step {global_step + 1}")
            loss.backward()
            gradient_norm = nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm, error_if_nonfinite=True)
            optimizer.step()
            losses.append(float(loss.item()))
            global_step += 1
            if global_step == 1 or global_step % 100 == 0:
                print(f"epoch={epoch} step={global_step} loss={losses[-1]:.6f} grad_norm={float(gradient_norm):.4f}", flush=True)
        with torch.random.fork_rng(devices=[device.index or 0] if device.type == "cuda" else []):
            record_epoch(epoch, sum(losses) / len(losses))
    write_json(args.output_dir / "run_manifest.json", {**manifest, "status": "completed",
        "elapsed_seconds": time.monotonic() - started, "best_epoch": best["epoch"],
        "best_validation_metrics": {key: value for key, value in best.items() if key not in ("epoch", "steps", "train_loss")},
        "torch_version": str(torch.__version__),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
    })
    print(f"Completed: {args.output_dir}; selected epoch={best['epoch']}; test not evaluated", flush=True)


if __name__ == "__main__":
    main()
