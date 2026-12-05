"""Controlled CV1 fine-tuning of the four released encoder terminal layers."""

from __future__ import annotations

import argparse
import copy
import gc
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rna_retrieval import ModelBundle
from rna_retrieval.records import RNARecord
from rna_model_runtime.runtime import _ProjectionHead

from retrieval import cv1_baseline
from retrieval.compare_epochs import evaluate_embeddings, project_features, sha256
from retrieval.cv1_step2 import (METRICS, compare_queries, selected_row, verify_control_replay, write_tsv)
from retrieval.dataset import (CompoundBalancedBatchSampler, InteractionIndex,
    read_interactions, prepare_interaction_dataset, released_cv_split)
from retrieval.terminal_encoders import (BRANCHES, CHECKPOINT_FORMAT, TerminalEncoder,
    TerminalBiEncoder, capture_terminal_inputs, terminal_loss_step, load_terminal_checkpoint)


def raw_singletons(module, inputs):
    device = next(module.parameters()).device
    values = torch.as_tensor(inputs, dtype=torch.float32, device=device)
    with torch.inference_mode():
        return torch.cat([module(row[None, :]) for row in values]).cpu().numpy()


def train_condition(args, run, seed, encoder_lr, context, *, warm_start=None,
                    projection_lr=.001, freeze_terminal=False):
    train, template, inputs, positions, labels, query_positions, rna_ids, expected = context
    run.mkdir()
    (run / "checkpoints").mkdir()
    (run / "validation").mkdir()
    started = time.monotonic()
    rna_terminal, compound_terminal = [copy.deepcopy(module).requires_grad_(not freeze_terminal) for module in template]
    # Only projection construction consumes random numbers. Match the control.
    torch.manual_seed(seed)
    if args.device.startswith("cuda"):
        torch.cuda.manual_seed_all(seed)
    model = TerminalBiEncoder(rna_terminal, compound_terminal,
        _ProjectionHead(256, 256, 128), _ProjectionHead(256, 256, 128), .07).to(args.device)
    warm_payload = None
    if warm_start is not None:
        warm_payload = torch.load(warm_start, map_location="cpu", weights_only=False)
        for name in ("rna_projection", "compound_projection"):
            getattr(model, name).load_state_dict(warm_payload[name], strict=True)
        with torch.no_grad():
            model.logit_scale.copy_(warm_payload["logit_scale"])
    terminal_parameters = list(model.rna_terminal.parameters()) + list(model.compound_terminal.parameters())
    projection_parameters = list(model.rna_projection.parameters()) + list(model.compound_projection.parameters()) + [model.logit_scale]
    groups = [{"params": projection_parameters, "lr": projection_lr}]
    if not freeze_terminal:
        groups.append({"params": terminal_parameters, "lr": encoder_lr})
    optimizer = torch.optim.AdamW(groups, weight_decay=.0001)
    metadata = {**expected, "experiment": "cv1_terminal_encoder_finetuning", "training_seed": seed,
        "encoder_mode": "frozen" if freeze_terminal else "terminal_layers_and_layernorms", "encoder_learning_rate": encoder_lr,
        "projection_learning_rate": projection_lr, "upstream_cache": str(args.output_dir / "upstream_inputs.npz"),
        "upstream_cache_sha256": sha256(args.output_dir / "upstream_inputs.npz"),
        "updated_backbone_modules": [] if freeze_terminal else [name for pairs in BRANCHES.values() for pair in pairs for name in pair],
        "trainable_terminal_parameters": 0 if freeze_terminal else sum(p.numel() for p in terminal_parameters),
        "upstream_eval_mode": True, "terminal_dropout": 0., "projection_dropout": .1,
        "checkpoint_format": CHECKPOINT_FORMAT, "device": args.device, "job_id": os.environ.get("JOB_ID"),
        "fresh_projection_initialization": warm_start is None,
        "warm_start_checkpoint": None if warm_start is None else str(warm_start),
        "warm_start_sha256": None if warm_start is None else sha256(warm_start),
        "warm_start_epoch": None if warm_payload is None else warm_payload["epoch"],
        "optimizer_restarted": warm_start is not None,
        "hyperparameters": {**expected["hyperparameters"], "epochs": args.epochs, "learning_rate": projection_lr}}
    cv1_baseline.write_json(run / "run_manifest.json", {**metadata, "status": "running"})
    sampler = CompoundBalancedBatchSampler(train, compounds_per_batch=2,
        positives_per_compound=1, negatives_per_compound=2, seed=seed)
    interaction_index = InteractionIndex(train)
    rows, steps, best = [], 0, None
    initial_terminal = {name: {key: value.detach().cpu().clone() for key, value in getattr(model, name).state_dict().items()}
                        for name in ("rna_terminal", "compound_terminal")}

    def record_epoch(epoch, mean_loss):
        nonlocal best
        model.eval()
        rna = project_features(model.rna_pipeline(), inputs[0], 128)
        compound = project_features(model.compound_pipeline(), inputs[1][query_positions], 128)
        metrics, queries = evaluate_embeddings(rna, compound, rna_ids, labels)
        row = {"epoch": epoch, "steps": steps, "train_loss": mean_loss, **metrics}
        rows.append(row)
        cv1_baseline.write_json(run / "validation" / f"epoch{epoch}_queries.json", queries)
        is_best = (epoch > 0 or warm_start is not None) and (best is None or metrics["recall@100"] > best["recall@100"])
        if epoch == 0 or is_best:
            payload = {**metadata, "epoch": epoch, "steps": steps, "validation_metrics": metrics,
                "projection_hidden_dim": 256, "projection_dim": 128,
                "terminal_specifications": {name: getattr(model, f"{name}_terminal").specification()
                                            for name in ("rna", "compound")},
                "logit_scale": model.logit_scale.detach().cpu(),
                **{name: {key: value.detach().cpu() for key, value in getattr(model, name).state_dict().items()}
                   for name in ("rna_terminal", "compound_terminal", "rna_projection", "compound_projection")}}
            name = "terminal_epoch0.pt" if epoch == 0 else "terminal_best.pt"
            torch.save(payload, run / "checkpoints" / name)
            if epoch == 0 and is_best:
                torch.save(payload, run / "checkpoints/terminal_best.pt")
        if is_best:
            best = row
        cv1_baseline.write_json(run / "summary.json", {"rows": rows, "best_epoch": None if best is None else best["epoch"],
            "test_evaluated": False, "selection_metric": "recall@100"})
        write_tsv(run / "summary.tsv", rows)
        print(f"{run.name} epoch={epoch} steps={steps} loss={mean_loss} "
              f"Recall@100={metrics['recall@100']:.6f} HitRate@100={metrics['hit_rate@100']:.6f}", flush=True)

    rna_tensor = torch.from_numpy(inputs[0]).to(args.device)
    compound_tensor = torch.from_numpy(inputs[1]).to(args.device)
    rng_devices = [torch.device(args.device).index or 0] if args.device.startswith("cuda") else []
    with torch.random.fork_rng(devices=rng_devices):
        record_epoch(0, None)
    reference = warm_payload if warm_start is not None else torch.load(
        args.output_dir / f"head_only_seed{seed}/checkpoints/projection_epoch0.pt", map_location="cpu", weights_only=False)
    initial = torch.load(run / "checkpoints/terminal_epoch0.pt", map_location="cpu", weights_only=False)
    for name in ("rna_projection", "compound_projection"):
        if any(not torch.equal(reference[name][key], initial[name][key]) for key in reference[name]):
            raise ValueError("Fine-tuning and control do not share projection initialization")
    for key, value in reference["validation_metrics"].items():
        if not np.isclose(value, initial["validation_metrics"][key], rtol=0, atol=1e-8):
            raise ValueError(f"Fine-tuning initial validation differs from the control at {key}")
    for epoch in range(1, args.epochs + 1):
        model.train()
        sampler.set_epoch((0 if warm_payload is None else warm_payload["epoch"]) + epoch - 1)
        losses = []
        for indices in sampler:
            optimizer.zero_grad(set_to_none=True)
            loss = terminal_loss_step(model, train, indices, rna_tensor, compound_tensor, positions, interaction_index)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite fine-tuning loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            losses.append(loss.item())
            steps += 1
        with torch.random.fork_rng(devices=rng_devices):
            record_epoch(epoch, float(np.mean(losses)))
    selected = torch.load(run / "checkpoints/terminal_best.pt", map_location="cpu", weights_only=False)
    deltas = {name: {key: float((selected[name][key] - value).norm())
                     for key, value in initial_terminal[name].items()}
              for name in initial_terminal}
    training_deltas = {name: {key: float((getattr(model, name).state_dict()[key].detach().cpu() - value).norm())
                             for key, value in initial_terminal[name].items()} for name in initial_terminal}
    if freeze_terminal and any(delta != 0 for values in training_deltas.values() for delta in values.values()):
        raise ValueError("The frozen continuation control changed encoder parameters")
    if not freeze_terminal and any(delta == 0 for values in training_deltas.values() for delta in values.values()):
        raise ValueError("A selected terminal parameter did not change")
    cv1_baseline.write_json(run / "terminal_parameter_deltas.json", deltas)
    cv1_baseline.write_json(run / "training_parameter_deltas.json", training_deltas)
    cv1_baseline.write_json(run / "run_manifest.json", {**metadata, "status": "completed",
        "elapsed_seconds": time.monotonic() - started, "best_epoch": best["epoch"],
        "best_validation_metrics": selected["validation_metrics"], "initialization_matches_control": True,
        "initial_metrics_match_control": True, "terminal_parameters_changed": any(
            delta != 0 for values in deltas.values() for delta in values.values()),
        "checkpoint_sha256": sha256(run / "checkpoints/terminal_best.pt")})


def verify_learned_inference(run, backend, inputs, rna_rows, compound_rows, query_positions, labels, rna_ids):
    path = run / "checkpoints/terminal_best.pt"
    cpu, payload = load_terminal_checkpoint(path, device="cpu")
    rna = project_features(cpu.rna_pipeline(), inputs[0], 128)
    compound = project_features(cpu.compound_pipeline(), inputs[1][query_positions], 128)
    metrics, _ = evaluate_embeddings(rna, compound, rna_ids, labels)
    if any(not np.isclose(metrics[key], value, rtol=0, atol=1e-8)
           for key, value in payload["validation_metrics"].items()):
        raise ValueError("CPU reload of complete terminal checkpoint failed to reproduce validation metrics")
    device = backend._device
    learned, _ = load_terminal_checkpoint(path, device=device)
    # This changes only the temporary Python runtime. The bundle on disk stays
    # intact, and its old fingerprint is not presented as the learned model ID.
    learned.rna_terminal.install_on(backend._backbone)
    learned.compound_terminal.install_on(backend._backbone)
    backend._rna_projection.load_state_dict(learned.rna_projection.state_dict(), strict=True)
    backend._compound_projection.load_state_dict(learned.compound_projection.state_dict(), strict=True)
    backend._backbone.eval()
    backend._rna_projection.eval()
    backend._compound_projection.eval()
    # Three validation SMILES lengths plus six distinct RNA inputs.
    selected_compounds = compound_rows.iloc[query_positions].sort_values("SMILES", key=lambda s: s.str.len())
    selected_compounds = selected_compounds.iloc[[0, len(selected_compounds)//2, -1]]
    selected_rnas = rna_rows.iloc[np.linspace(0, len(rna_rows)-1, 6, dtype=int)]
    records = [RNARecord(f"rna_{int(row.RNAID):06d}", row.Sequence, row.Structure)
               for row in selected_rnas.itertuples()]
    direct_rna = backend.encode_rna([row.sequence for row in records], [row.structure for row in records])
    direct_compound = backend.encode_compound(selected_compounds.SMILES.tolist())
    cached_rna = raw_singletons(learned.rna_pipeline(), inputs[0][selected_rnas.RNAID.to_numpy()])
    positions = {int(cid): index for index, cid in enumerate(compound_rows.CompoundID)}
    cached_compound = raw_singletons(learned.compound_pipeline(),
        inputs[1][[positions[int(cid)] for cid in selected_compounds.CompoundID]])
    checks = {}
    for name, direct, cached in (("rna", direct_rna, cached_rna), ("compound", direct_compound, cached_compound)):
        if not np.allclose(direct, cached, atol=.001, rtol=.0001):
            raise ValueError(f"Learned {name} full upstream inference differs from the cached pipeline")
        checks[name] = {"count": len(direct), "max_abs_error": float(np.max(np.abs(direct-cached)))}
    report = {"status": "passed", "checkpoint": str(path), "checkpoint_sha256": sha256(path),
        "cpu_reload_validation_metrics_match": True, "cpu_metrics": metrics,
        "learned_full_runtime_matches_cache": checks, "atol": .001, "rtol": .0001,
        "test_evaluated": False, "deployment_bundle_written": False}
    cv1_baseline.write_json(run / "checkpoint_reload_verification.json", report)
    return report


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "retrieval/runs/cv1_step4")
    parser.add_argument("--feature-run", type=Path, default=REPO_ROOT / "retrieval/runs/cv1_baseline_seed42")
    parser.add_argument("--model", type=Path, default=REPO_ROOT / "model_distribution/rna_compound_model_epoch20_v1_r2")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--encoder-lrs", type=float, nargs="+", default=[1e-5, 1e-4])
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args(argv)
    if args.epochs < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("epochs must be positive and seeds unique")
    if any(not np.isfinite(lr) or lr <= 0 for lr in args.encoder_lrs) or len(set(args.encoder_lrs)) != len(args.encoder_lrs):
        parser.error("encoder learning rates must be finite, positive, and unique")
    for name in ("output_dir", "feature_run", "model"):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    return args


def main(argv=None):
    args = parse_args(argv)
    started = time.monotonic()
    prepared = prepare_interaction_dataset(read_interactions(REPO_ROOT / "data/SMRTnet_data.txt"))
    splits = released_cv_split(read_interactions(REPO_ROOT / "data/SMRTnet_data.txt"))
    baseline_args = cv1_baseline.parse_args(["--model", str(args.model), "--epochs", str(args.epochs)])
    expected = cv1_baseline.make_manifest(baseline_args, splits)
    rna_rows = prepared.drop_duplicates("RNAID").sort_values("RNAID")
    active = set(splits.train.CompoundID) | set(splits.validation.CompoundID)
    compound_rows = prepared[prepared.CompoundID.isin(active)].drop_duplicates("CompoundID").sort_values("CompoundID")
    frozen_features = cv1_baseline.load_feature_cache(args.feature_run, expected,
        rna_rows.RNAID.to_numpy(), compound_rows.CompoundID.to_numpy())[:2]
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; use the GPU submission wrapper")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    metadata = {**expected, "experiment": "cv1_encoder_terminal_learning_rate_comparison", "seeds": args.seeds,
        "encoder_lrs": args.encoder_lrs, "epochs": args.epochs, "job_id": os.environ.get("JOB_ID"),
        "feature_source": str(args.feature_run), "frozen_feature_cache_sha256": sha256(args.feature_run / "features.npz"),
        "code_sha256": {name: sha256(REPO_ROOT / "retrieval" / name) for name in (
            "cv1_step4.py", "terminal_encoders.py", "cv1_baseline.py", "dataset.py", "compare_epochs.py", "train.py")}}
    cv1_baseline.write_json(args.output_dir / "suite_manifest.json", {**metadata, "status": "running"})
    bundle = ModelBundle.load(args.model, device=args.device)
    cv1_baseline.write_json(args.output_dir / "runtime_verification.json", bundle.verify())
    backbone = bundle._backend._backbone
    backbone.requires_grad_(False).eval()
    templates = [TerminalEncoder.from_backbone(backbone, name).eval() for name in ("rna", "compound")]
    records = [RNARecord(f"rna_{int(row.RNAID):06d}", row.Sequence, row.Structure) for row in rna_rows.itertuples()]
    inputs = [capture_terminal_inputs(backbone, "rna", bundle.rna_encoder.encode, records),
              capture_terminal_inputs(backbone, "compound", bundle.compound_encoder.encode, compound_rows.SMILES.tolist())]
    cache_checks = {}
    for name, template, values, reference in zip(("rna", "compound"), templates, inputs, frozen_features):
        reconstructed = raw_singletons(template, values)
        if not np.allclose(reconstructed, reference, atol=.001, rtol=.0001):
            raise ValueError(f"Upstream {name} inputs do not reproduce frozen-runtime encoder features")
        cache_checks[name] = {"count": len(values), "input_width": values.shape[1],
                             "max_abs_error": float(np.max(np.abs(reconstructed-reference)))}
    np.savez(args.output_dir / "upstream_inputs.npz", rna=inputs[0], compound=inputs[1],
             rna_ids=rna_rows.RNAID.to_numpy(), compound_ids=compound_rows.CompoundID.to_numpy())
    metadata["upstream_cache_sha256"] = sha256(args.output_dir / "upstream_inputs.npz")
    cv1_baseline.write_json(args.output_dir / "upstream_verification.json", {"status": "passed", "modalities": cache_checks,
        "atol": .001, "rtol": .0001, "test_compounds_encoded": False})
    query_ids, labels = cv1_baseline.validation_relevance(splits.validation)
    positions = torch.full((int(prepared.CompoundID.max())+1,), -1, dtype=torch.long, device=args.device)
    positions[torch.tensor(compound_rows.CompoundID.to_numpy(), device=args.device)] = torch.arange(len(compound_rows), device=args.device)
    query_positions = [int(positions[cid].item()) for cid in query_ids]
    context = (splits.train, templates, inputs, positions, labels, query_positions, [row.rna_id for row in records], expected)
    conditions = [("head_only", None)] + [(f"terminal_lr{lr:g}", lr) for lr in args.encoder_lrs]
    seed_rows, query_reports = [], {}
    control_replays = []
    for seed in args.seeds:
        control = args.output_dir / f"head_only_seed{seed}"
        for condition, lr in conditions:
            run = args.output_dir / f"{condition}_seed{seed}"
            if lr is None:
                cv1_baseline.main(["--feature-run", str(args.feature_run), "--model", str(args.model), "--output-dir", str(run),
                    "--device", args.device, "--seed", str(seed), "--epochs", str(args.epochs)])
                old = REPO_ROOT / f"retrieval/runs/cv1_step2/mass_p1_seed{seed}"
                if old.exists() and args.epochs == 20:
                    verify_control_replay(old, run)
                    control_replays.append(seed)
            else:
                train_condition(args, run, seed, lr, context)
            row, baseline = selected_row(run), selected_row(control)
            change = compare_queries(control, run)
            query_reports[run.name] = change
            seed_rows.append({"condition": condition, "seed": seed, "encoder_lr": 0. if lr is None else lr,
                "best_epoch": row["epoch"], **{key: row[key] for key in METRICS},
                "delta_recall@100": row["recall@100"]-baseline["recall@100"],
                **{key: change[key] for key in ("improved_queries", "worsened_queries", "unchanged_queries")},
                "run_dir": str(run)})
            write_tsv(args.output_dir / "seed_results.tsv", seed_rows)
            print(f"Selected {run.name}: Recall@100={row['recall@100']:.6f}; delta={row['recall@100']-baseline['recall@100']:.6f}", flush=True)
            gc.collect()
    aggregates = []
    for condition, lr in conditions:
        values = [row for row in seed_rows if row["condition"] == condition]
        row = {"condition": condition, "encoder_lr": 0. if lr is None else lr, "num_seeds": len(values)}
        for key in METRICS:
            row[f"mean_{key}"] = float(np.mean([item[key] for item in values]))
            row[f"std_{key}"] = float(np.std([item[key] for item in values], ddof=1)) if len(values)>1 else 0.
        row["mean_delta_recall@100"] = float(np.mean([item["delta_recall@100"] for item in values]))
        row["seeds_improved"] = sum(item["delta_recall@100"] > 1e-12 for item in values)
        aggregates.append(row)
    best = max(aggregates, key=lambda row: row["mean_recall@100"])
    best_fine = max(aggregates[1:], key=lambda row: row["mean_recall@100"])
    verification_run = Path(max((row for row in seed_rows if row["condition"] == best_fine["condition"]),
                               key=lambda row: row["recall@100"])["run_dir"])
    verification = verify_learned_inference(verification_run, bundle._backend, inputs, rna_rows, compound_rows,
        query_positions, labels, context[6])
    summary = {**metadata, "status": "completed", "rows": aggregates, "seed_rows": seed_rows,
        "best_mean_condition": best["condition"], "control_replayed_seeds": control_replays,
        "same_initialization_verified": True, "learned_inference_verification": verification,
        "elapsed_seconds": time.monotonic()-started, "gpu_name": torch.cuda.get_device_name() if args.device.startswith("cuda") else None}
    write_tsv(args.output_dir / "summary.tsv", aggregates)
    cv1_baseline.write_json(args.output_dir / "summary.json", summary)
    cv1_baseline.write_json(args.output_dir / "query_comparisons.json", query_reports)
    cv1_baseline.write_json(args.output_dir / "suite_manifest.json", summary)
    print(f"Completed terminal encoder comparison: {args.output_dir}; best mean={best['condition']}; test withheld", flush=True)


if __name__ == "__main__":
    main()
