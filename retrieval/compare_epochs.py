"""Compare frozen-backbone projections through the deployed retrieval runtime.

Only validation queries are used. Encoder features are extracted once, before
the deployed runtime's projection heads, and reused for all checkpoints.
No model bundle or persistent index is modified.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from rna_retrieval import ModelBundle, Retriever
from rna_retrieval.encoders.base import validate_projected_embeddings
from rna_retrieval.evaluation import load_relevance, validate_relevance_candidates
from rna_retrieval.index.brute_force import BruteForceIndex
from rna_retrieval.io import load_ids, load_rna_records
from rna_retrieval.metrics import hit_rate_at_k, mean_reciprocal_rank, recall_at_k
from rna_retrieval.normalize import normalize_embeddings


REPO_ROOT = Path(__file__).resolve().parents[1]
KS = (1, 10, 100, 500)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def collect_features(head: torch.nn.Module, encode: Callable, items: list,
                     batch_size: int, label: str) -> np.ndarray:
    """Capture the head's actual inputs without changing runtime inference."""
    chunks = []

    def capture(_module, inputs):
        chunks.append(inputs[0].detach().float().cpu().numpy().copy())

    hook = head.register_forward_pre_hook(capture)
    try:
        for start in range(0, len(items), batch_size):
            batch = items[start:start + batch_size]
            encode(batch)
            if start == 0 or (start // batch_size + 1) % 16 == 0 or start + len(batch) == len(items):
                print(f"{label}: {start + len(batch)}/{len(items)}", flush=True)
    finally:
        hook.remove()
    values = np.concatenate(chunks)
    if values.ndim != 2 or values.shape[0] != len(items) or not np.isfinite(values).all():
        raise ValueError(f"Invalid {label} features: {values.shape}")
    return values


def project_features(head: torch.nn.Module, features: np.ndarray, dimension: int) -> np.ndarray:
    """Use singleton inference, matching the released runtime's computation."""
    device = next(head.parameters()).device
    values = torch.from_numpy(features).to(device)
    with torch.inference_mode():
        output = torch.cat([head(row[None, :]) for row in values]).float().cpu().numpy()
    output = validate_projected_embeddings(output, rows=len(features), dimension=dimension)
    return normalize_embeddings(output)


def evaluate_embeddings(rna_embeddings, compound_embeddings, rna_ids, relevance):
    validate_relevance_candidates(relevance, rna_ids)
    # Vectors are normalized exactly once, just as RetrievalPipeline does.
    index = BruteForceIndex(metric="inner_product").build(rna_embeddings)
    retriever = Retriever(index=index, ids=rna_ids)
    results = retriever.search(compound_embeddings, top_k=min(max(KS), len(rna_ids)))
    ranked_ids = [[item["rna_id"] for item in row] for row in results]
    positives = [row.positive_rna_ids for row in relevance]
    metrics = {f"recall@{k}": recall_at_k(ranked_ids, positives, k) for k in KS}
    metrics.update({f"hit_rate@{k}": hit_rate_at_k(ranked_ids, positives, k) for k in KS})
    metrics.update(num_queries=len(relevance), num_candidates=len(rna_ids),
                   **{"mrr@500": mean_reciprocal_rank(ranked_ids, positives)})
    per_query = []
    for labels, matches in zip(relevance, results):
        ranks = [rank for rank, item in enumerate(matches, 1) if item["rna_id"] in labels.positive_rna_ids]
        per_query.append({
            "compound_id": labels.compound_id,
            "num_known_positives": len(labels.positive_rna_ids),
            "positives_in_top100": sum(rank <= 100 for rank in ranks),
            "recall@100": sum(rank <= 100 for rank in ranks) / len(labels.positive_rna_ids),
            "hit_rate@100": int(any(rank <= 100 for rank in ranks)),
            "first_positive_rank_within500": ranks[0] if ranks else None,
            "top100": matches[:100],
        })
    return metrics, per_query


def load_checkpoint(path: Path, *, backbone_sha: str, reference: dict,
                    base_cache: dict[str, str]) -> dict:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise ValueError(f"Checkpoint must be a dictionary: {path}")
    required = {"rna_projection", "compound_projection", "projection_dim",
                "projection_hidden_dim", "base_checkpoint", "seed", "train_fraction", "validation_fraction"}
    if missing := required - payload.keys():
        raise ValueError(f"Missing checkpoint keys in {path}: {sorted(missing)}")
    trained_base = Path(payload["base_checkpoint"]).expanduser().resolve()
    key = str(trained_base)
    if key not in base_cache:
        base_cache[key] = sha256(trained_base)
    if base_cache[key] != backbone_sha:
        raise ValueError(f"Checkpoint uses a different backbone: {path}")
    for name, expected in reference.items():
        if payload[name] != expected:
            raise ValueError(f"Incompatible {name} in {path}: {payload[name]} != {expected}")
    return payload


def check_baseline(metrics: dict, path: Path) -> None:
    reference = json.loads(path.read_text())
    for key, expected in reference.items():
        if key not in metrics or not np.isclose(metrics[key], expected, rtol=0, atol=1e-8):
            raise ValueError(f"Epoch 20 baseline differs at {key}: {metrics.get(key)} != {expected}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retrieval-repo", type=Path, default=REPO_ROOT.parent / "rna-retrieval")
    parser.add_argument("--model", type=Path, default=REPO_ROOT / "model_distribution/rna_compound_model_epoch20_v1_r2")
    parser.add_argument("--epochs", type=int, nargs="+", default=[1, 3, 5, 10, 20])
    parser.add_argument("--checkpoint-dir", type=Path, default=REPO_ROOT / "retrieval/checkpoints")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "retrieval/evaluation/epoch_comparison")
    parser.add_argument("--selection-metric", choices=["recall@100", "hit_rate@100"], default="recall@100")
    parser.add_argument("--baseline-metrics", type=Path,
                        help="Existing epoch 20 validation JSON; assert matching metrics before publishing results")
    args = parser.parse_args(argv)
    if args.batch_size < 1 or len(set(args.epochs)) != len(args.epochs) or any(epoch < 1 for epoch in args.epochs):
        parser.error("batch size and epochs must be positive, and epochs must be unique")
    if args.baseline_metrics and 20 not in args.epochs:
        parser.error("--baseline-metrics requires epoch 20")
    return args


def main(argv=None):
    args = parse_args(argv)
    prepared = args.retrieval_repo.resolve() / "data/search_validation/prepared"
    paths = {"rnas": prepared / "rnas.tsv", "queries": prepared / "validation/queries.smi",
             "query_ids": prepared / "validation/query_ids.txt", "relevance": prepared / "validation/relevance.jsonl"}
    records = load_rna_records(paths["rnas"])
    smiles = load_ids(paths["queries"], require_unique=False)
    query_ids = load_ids(paths["query_ids"])
    relevance = load_relevance(paths["relevance"], query_ids)
    if len(smiles) != len(query_ids):
        raise ValueError("SMILES and query ID counts differ")
    validate_relevance_candidates(relevance, [record.rna_id for record in records])
    model = ModelBundle.load(args.model, device=args.device)
    if model.config.normalization != "l2" or model.config.similarity != "cosine":
        raise ValueError("This comparison requires the released L2/cosine model")
    backend = model._backend
    heads = (backend._rna_projection, backend._compound_projection)
    # Check every checkpoint before spending time on encoder inference.
    metadata = json.loads((args.model / "manifest.json").read_text())
    base_cache = {}
    checkpoints = []
    reference = {"projection_dim": model.config.dimension,
                 "projection_hidden_dim": heads[0].layers[0].out_features,
                 "seed": 42, "train_fraction": 0.8, "validation_fraction": 0.1}
    for epoch in args.epochs:
        path = args.checkpoint_dir / f"projection_epoch{epoch}.pt"
        payload = load_checkpoint(path, backbone_sha=metadata["artifacts"]["base_model"]["sha256"],
                                  reference=reference, base_cache=base_cache)
        if epoch == 20:
            for head, name in zip(heads, ("rna_projection", "compound_projection")):
                original = head.state_dict()
                if original.keys() != payload[name].keys() or any(
                    not torch.equal(tensor.detach().cpu(), payload[name][key]) for key, tensor in original.items()
                ):
                    raise ValueError("Epoch 20 checkpoint differs from the deployed baseline")
        # Strict architecture checks apply to every candidate before encoding.
        for head, name in zip(heads, ("rna_projection", "compound_projection")):
            candidate = copy.deepcopy(head).cpu()
            candidate.load_state_dict(payload[name], strict=True)
        checkpoints.append((epoch, path, payload))
    model.verify()
    print(f"Validated runtime; comparing {args.epochs} on {len(records)} RNAs / {len(smiles)} validation queries", flush=True)
    rna_features = collect_features(heads[0], model.rna_encoder.encode, records, args.batch_size, "RNA")
    compound_features = collect_features(heads[1], model.compound_encoder.encode, smiles, args.batch_size, "Compound")
    rows, query_reports = [], {}
    for epoch, path, payload in checkpoints:
        candidate_heads = [copy.deepcopy(head).eval() for head in heads]
        for head, name in zip(candidate_heads, ("rna_projection", "compound_projection")):
            head.load_state_dict(payload[name], strict=True)
        rna = project_features(candidate_heads[0], rna_features, model.config.dimension)
        compounds = project_features(candidate_heads[1], compound_features, model.config.dimension)
        metrics, per_query = evaluate_embeddings(rna, compounds, [record.rna_id for record in records], relevance)
        if epoch == 20 and args.baseline_metrics:
            check_baseline(metrics, args.baseline_metrics)
            print("Epoch 20 matches the existing retrieval evaluation", flush=True)
        rows.append({"epoch": epoch, **metrics, "checkpoint_sha256": sha256(path), "training_steps": payload.get("steps")})
        query_reports[epoch] = per_query
        print(f"epoch {epoch:2d}: Recall@100={metrics['recall@100']:.6f}  Hit@100={metrics['hit_rate@100']:.6f}  MRR@500={metrics['mrr@500']:.6f}", flush=True)
    rows.sort(key=lambda row: (-row[args.selection_metric], -row["mrr@500"], row["epoch"]))
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    report = {"split": "validation", "candidate_scope": "all_rna", "device": args.device,
              "selection_metric": args.selection_metric, "best_epoch": rows[0]["epoch"],
              "model_fingerprint": model.fingerprint, "input_sha256": {key: sha256(path) for key, path in paths.items()},
              "baseline_checked": bool(args.baseline_metrics), "rows": rows,
              "unlabelled_pairs": "unknown", "test_used": False}
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    with (output / "summary.tsv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    for epoch, per_query in query_reports.items():
        (output / f"epoch{epoch}_queries.json").write_text(json.dumps(per_query, indent=2) + "\n")
    print(f"Best epoch by {args.selection_metric}: {rows[0]['epoch']}\nResults: {output / 'summary.tsv'}", flush=True)


if __name__ == "__main__":
    main()
