"""Evaluate compound-to-RNA retrieval on compound-disjoint splits.

For each compound query, only RNA pairs explicitly labelled 0 or 1 in the
released SMRTnet data are ranked. Unknown cross-combinations are not silently
treated as negatives. Metrics are macro-averaged over compounds.

The expensive frozen SMRTnet encoder features are computed once and reused
when comparing the untrained, 10-step, and one-epoch projection heads.
"""

from __future__ import annotations

import argparse
import math
import pickle
import sys
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch import Tensor
from torch.utils.data import DataLoader


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from retrieval.dataset import (  # noqa: E402
    SMRTnetPairDataset,
    compound_disjoint_split,
    read_interactions,
    retrieval_collate,
)
from retrieval.model import SMRTnetBiEncoder  # noqa: E402


DEFAULT_CHECKPOINTS = (
    ("10_steps", REPO_ROOT / "retrieval/checkpoints/projection_trial.pt"),
    ("1_epoch", REPO_ROOT / "retrieval/checkpoints/projection_epoch1.pt"),
)


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare untrained and trained retrieval projections with "
            "compound-disjoint Recall@K and MRR."
        )
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=REPO_ROOT / "data/SMRTnet_data.txt",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "results/SMRTnet_model/config.pkl",
    )
    parser.add_argument(
        "--projection-checkpoint",
        action="append",
        default=None,
        metavar="NAME=PATH",
        help=(
            "Projection checkpoint to compare. Repeat this option for multiple "
            "checkpoints. Defaults to 10_steps and 1_epoch."
        ),
    )
    parser.add_argument(
        "--base-checkpoint",
        type=Path,
        default=None,
        help=(
            "Override the original SMRTnet checkpoint recorded in the "
            "projection checkpoints."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "retrieval/evaluation/retrieval_metrics.tsv",
    )
    parser.add_argument("--cuda", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-fraction", type=float, default=0.8)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=("validation", "test"),
        default=("validation", "test"),
    )
    parser.add_argument(
        "--candidate-policies",
        nargs="+",
        choices=("known", "all_rna"),
        default=("known", "all_rna"),
        help=(
            "known ranks explicit 0/1 pairs only; all_rna searches every RNA "
            "window and counts known label-1 pairs as relevant."
        ),
    )
    parser.add_argument(
        "--ks",
        nargs="+",
        type=int,
        default=(1, 10, 50, 100, 500, 1000, 2000),
        help="Recall cutoffs (default: 1 10 50 100 500 1000 2000).",
    )
    parser.add_argument("--rna-batch-size", type=int, default=8)
    parser.add_argument(
        "--compound-batch-size",
        type=int,
        default=1,
        help=(
            "Keep at 1 to match future single-compound query encoding and the "
            "released MolFormer reduction layout."
        ),
    )
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def _parse_checkpoint_specs(values: Optional[Sequence[str]]) -> List[Tuple[str, Path]]:
    if values is None:
        specs = [(name, path.resolve()) for name, path in DEFAULT_CHECKPOINTS]
    else:
        specs = []
        for value in values:
            if "=" not in value:
                raise ValueError(
                    "--projection-checkpoint must use NAME=PATH, "
                    f"got {value!r}"
                )
            name, raw_path = value.split("=", 1)
            name = name.strip()
            raw_path = raw_path.strip()
            if not name or not raw_path:
                raise ValueError(
                    "Checkpoint NAME and PATH must both be non-empty"
                )
            if name == "untrained":
                raise ValueError(
                    "The checkpoint name 'untrained' is reserved for the baseline"
                )
            specs.append((name, Path(raw_path).expanduser().resolve()))

    names = [name for name, _ in specs]
    if len(set(names)) != len(names):
        raise ValueError("Projection checkpoint names must be unique")
    if not specs:
        raise ValueError("At least one trained projection checkpoint is required")
    for name, path in specs:
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint {name!r} not found: {path}")
    return specs


def _load_checkpoint(path: Path) -> dict:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise TypeError(f"Checkpoint must contain a dictionary: {path}")
    required = {
        "rna_projection",
        "compound_projection",
        "logit_scale",
        "projection_dim",
        "projection_hidden_dim",
        "base_checkpoint",
        "seed",
        "train_fraction",
        "validation_fraction",
    }
    missing = sorted(required.difference(payload))
    if missing:
        raise KeyError(f"Checkpoint {path} is missing keys: {missing}")
    return payload


def _validate_checkpoint_compatibility(
    checkpoints: Sequence[Tuple[str, Path, dict]],
    seed: int,
    train_fraction: float,
    validation_fraction: float,
) -> Tuple[int, int]:
    dimensions = {
        (
            int(payload["projection_dim"]),
            int(payload["projection_hidden_dim"]),
        )
        for _, _, payload in checkpoints
    }
    if len(dimensions) != 1:
        raise ValueError(
            "All compared checkpoints must use the same projection dimensions"
        )

    base_checkpoints = {
        str(Path(payload["base_checkpoint"]).expanduser().resolve())
        for _, _, payload in checkpoints
    }
    if len(base_checkpoints) != 1:
        raise ValueError(
            "All compared projections must have been trained from the same "
            "original SMRTnet checkpoint"
        )

    for name, path, payload in checkpoints:
        if int(payload["seed"]) != seed:
            raise ValueError(
                f"Checkpoint {name!r} ({path}) used seed={payload['seed']}, "
                f"but evaluation requested seed={seed}"
            )
        if not math.isclose(
            float(payload["train_fraction"]), train_fraction
        ) or not math.isclose(
            float(payload["validation_fraction"]), validation_fraction
        ):
            raise ValueError(
                f"Checkpoint {name!r} used split fractions "
                f"train={payload['train_fraction']}, "
                f"validation={payload['validation_fraction']}; evaluation "
                f"requested train={train_fraction}, "
                f"validation={validation_fraction}"
            )
        tensors = [
            *payload["rna_projection"].values(),
            *payload["compound_projection"].values(),
            torch.as_tensor(payload["logit_scale"]),
        ]
        if not all(torch.isfinite(value).all().item() for value in tensors):
            raise ValueError(
                f"Checkpoint {name!r} ({path}) contains NaN or Inf"
            )
    return next(iter(dimensions))


def _representative_rows(
    evaluation_frames: Mapping[str, pd.DataFrame],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    combined = pd.concat(evaluation_frames.values(), ignore_index=True)
    rnas = (
        combined.sort_values("RNAID")
        .drop_duplicates("RNAID", keep="first")
        .sort_values("RNAID")
        .reset_index(drop=True)
    )
    compounds = (
        combined.sort_values("CompoundID")
        .drop_duplicates("CompoundID", keep="first")
        .sort_values("CompoundID")
        .reset_index(drop=True)
    )
    return rnas, compounds


def _rna_features(
    model: SMRTnetBiEncoder,
    frame: pd.DataFrame,
    loader_config: object,
    device: torch.device,
    batch_size: int,
    log_every: int,
) -> Tensor:
    loader = DataLoader(
        SMRTnetPairDataset(frame, loader_config),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=retrieval_collate,
    )
    chunks: List[Tensor] = []
    completed = 0
    with torch.inference_mode():
        for batch in loader:
            components = model.encoders.encode_rna(
                batch.rna_local.to(device),
                batch.rna_input_ids.to(device),
                batch.rna_attention_mask.to(device),
            )
            chunks.append(components.concatenated.detach().float().cpu())
            completed += components.concatenated.shape[0]
            if completed == len(frame) or completed % log_every == 0:
                print(f"RNA encoder features: {completed}/{len(frame)}")
    values = torch.cat(chunks, dim=0)
    if values.shape != (len(frame), model.rna_input_dim):
        raise RuntimeError(f"Unexpected RNA feature shape: {tuple(values.shape)}")
    if not torch.isfinite(values).all():
        raise RuntimeError("RNA encoder features contain NaN or Inf")
    return values


def _compound_features(
    model: SMRTnetBiEncoder,
    frame: pd.DataFrame,
    loader_config: object,
    device: torch.device,
    batch_size: int,
    log_every: int,
) -> Tensor:
    loader = DataLoader(
        SMRTnetPairDataset(frame, loader_config),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=retrieval_collate,
    )
    chunks: List[Tensor] = []
    completed = 0
    with torch.inference_mode():
        for batch in loader:
            components = model.encoders.encode_compound(
                batch.graph.to(device),
                batch.compound_input_ids.to(device),
                batch.compound_attention_mask.to(device),
            )
            chunks.append(components.concatenated.detach().float().cpu())
            completed += components.concatenated.shape[0]
            if completed == len(frame) or completed % log_every == 0:
                print(f"Compound encoder features: {completed}/{len(frame)}")
    values = torch.cat(chunks, dim=0)
    if values.shape != (len(frame), model.compound_input_dim):
        raise RuntimeError(
            f"Unexpected compound feature shape: {tuple(values.shape)}"
        )
    if not torch.isfinite(values).all():
        raise RuntimeError("Compound encoder features contain NaN or Inf")
    return values


def _clone_state(module: torch.nn.Module) -> Dict[str, Tensor]:
    return {
        key: value.detach().cpu().clone()
        for key, value in module.state_dict().items()
    }


def _project_features(
    model: SMRTnetBiEncoder,
    rna_features: Tensor,
    compound_features: Tensor,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """Project and L2-normalize cached features for cosine ranking."""
    model.eval()
    with torch.inference_mode():
        rna_embeddings = model.rna_projection(
            rna_features.to(device)
        ).float().cpu().numpy()
        compound_embeddings = model.compound_projection(
            compound_features.to(device)
        ).float().cpu().numpy()
    for name, values in (
        ("RNA embeddings", rna_embeddings),
        ("compound embeddings", compound_embeddings),
    ):
        if not np.isfinite(values).all():
            raise RuntimeError(f"{name} contain NaN or Inf")
        norms = np.linalg.norm(values, axis=1)
        if not np.allclose(norms, 1.0, atol=1e-5):
            raise RuntimeError(f"{name} are not L2-normalized")
    return rna_embeddings, compound_embeddings


def compute_retrieval_metrics(
    frame: pd.DataFrame,
    rna_embeddings: np.ndarray,
    compound_embeddings: np.ndarray,
    rna_row_by_id: Mapping[int, int],
    compound_row_by_id: Mapping[int, int],
    ks: Sequence[int],
    candidate_policy: str = "known",
) -> Dict[str, float]:
    """Return macro Recall@K and MRR over compound queries.

    With ``known``, each compound ranks exactly its explicit label-0/label-1
    pairs. With ``all_rna``, it ranks the entire supplied RNA catalogue and
    only known label-1 pairs count as relevant. A compound's Recall@K is
    positives in its top K divided by all its positives. MRR uses the rank of
    its first positive.
    """
    if not ks or any(k <= 0 for k in ks):
        raise ValueError("Every K must be a positive integer")
    if candidate_policy not in {"known", "all_rna"}:
        raise ValueError(
            "candidate_policy must be either 'known' or 'all_rna'"
        )

    recalls = {int(k): [] for k in sorted(set(ks))}
    reciprocal_ranks: List[float] = []
    candidate_counts: List[int] = []
    positive_counts: List[int] = []
    all_rna_ids = np.asarray(sorted(rna_row_by_id), dtype=np.int64)

    for compound_id, group in frame.groupby("CompoundID", sort=True):
        group = group.sort_values("RNAID").drop_duplicates("RNAID")
        if candidate_policy == "known":
            labels = group["Label"].astype(int).to_numpy()
            candidate_rna_ids = group["RNAID"].astype(int).to_numpy()
        else:
            positive_rna_ids = set(
                group.loc[group["Label"] == "1", "RNAID"].astype(int)
            )
            candidate_rna_ids = all_rna_ids
            labels = np.asarray(
                [int(value in positive_rna_ids) for value in candidate_rna_ids],
                dtype=np.int64,
            )
        positive_count = int(labels.sum())
        negative_count = int((labels == 0).sum())
        if positive_count == 0 or negative_count == 0:
            raise ValueError(
                f"CompoundID {compound_id} must have both positive and "
                "negative evaluation candidates"
            )

        compound_row = compound_row_by_id[int(compound_id)]
        rna_rows = np.asarray(
            [rna_row_by_id[int(value)] for value in candidate_rna_ids],
            dtype=np.int64,
        )
        scores = rna_embeddings[rna_rows] @ compound_embeddings[compound_row]
        # RNAID is the deterministic tie breaker because group is RNAID-sorted
        # and mergesort is stable.
        order = np.argsort(-scores, kind="mergesort")
        ranked_labels = labels[order]

        positive_ranks = np.flatnonzero(ranked_labels == 1) + 1
        reciprocal_ranks.append(1.0 / float(positive_ranks[0]))
        for k in recalls:
            recalls[k].append(
                float(ranked_labels[:k].sum()) / float(positive_count)
            )
        candidate_counts.append(len(labels))
        positive_counts.append(positive_count)

    if not reciprocal_ranks:
        raise ValueError("Evaluation split contains no compound queries")

    result: Dict[str, float] = {
        "queries": float(len(reciprocal_ranks)),
        "mean_candidates": float(np.mean(candidate_counts)),
        "mean_positives": float(np.mean(positive_counts)),
        "MRR": float(np.mean(reciprocal_ranks)),
    }
    result.update(
        {
            f"Recall@{k}": float(np.mean(values))
            for k, values in recalls.items()
        }
    )
    return result


def _evaluate_model(
    model_name: str,
    model: SMRTnetBiEncoder,
    evaluation_frames: Mapping[str, pd.DataFrame],
    rna_features: Tensor,
    compound_features: Tensor,
    rna_row_by_id: Mapping[int, int],
    compound_row_by_id: Mapping[int, int],
    ks: Sequence[int],
    candidate_policies: Sequence[str],
    device: torch.device,
) -> List[Dict[str, object]]:
    rna_embeddings, compound_embeddings = _project_features(
        model, rna_features, compound_features, device
    )
    records: List[Dict[str, object]] = []
    for split_name, frame in evaluation_frames.items():
        for candidate_policy in candidate_policies:
            metrics = compute_retrieval_metrics(
                frame,
                rna_embeddings,
                compound_embeddings,
                rna_row_by_id,
                compound_row_by_id,
                ks,
                candidate_policy=candidate_policy,
            )
            records.append(
                {
                    "model": model_name,
                    "split": split_name,
                    "candidate_policy": candidate_policy,
                    **metrics,
                }
            )
    return records


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = _parse_args(argv)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required; run inside a GPU qlogin/qsub job")
    if args.cuda < 0 or args.cuda >= torch.cuda.device_count():
        raise ValueError(
            f"--cuda {args.cuda} was requested, but only "
            f"{torch.cuda.device_count()} logical GPU(s) are visible"
        )
    for name, value in (
        ("rna-batch-size", args.rna_batch_size),
        ("compound-batch-size", args.compound_batch_size),
        ("log-every", args.log_every),
    ):
        if value <= 0:
            raise ValueError(f"--{name} must be positive")
    ks = tuple(sorted(set(args.ks)))
    if not ks or any(k <= 0 for k in ks):
        raise ValueError("--ks values must all be positive")

    output_path = args.output.expanduser().resolve()
    if output_path.exists() and not args.overwrite:
        raise FileExistsError(
            f"Evaluation output already exists: {output_path}. "
            "Pass --overwrite to replace it."
        )

    specs = _parse_checkpoint_specs(args.projection_checkpoint)
    checkpoints = [
        (name, path, _load_checkpoint(path)) for name, path in specs
    ]
    projection_dim, projection_hidden_dim = (
        _validate_checkpoint_compatibility(
            checkpoints,
            args.seed,
            args.train_fraction,
            args.validation_fraction,
        )
    )
    base_checkpoint = (
        args.base_checkpoint.expanduser().resolve()
        if args.base_checkpoint is not None
        else Path(checkpoints[0][2]["base_checkpoint"]).expanduser().resolve()
    )
    if not base_checkpoint.is_file():
        raise FileNotFoundError(
            f"Original SMRTnet checkpoint not found: {base_checkpoint}. "
            "Pass its current location with --base-checkpoint."
        )

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.cuda.set_device(args.cuda)
    device = torch.device(f"cuda:{args.cuda}")

    source = read_interactions(args.data)
    all_splits = compound_disjoint_split(
        source,
        train_fraction=args.train_fraction,
        validation_fraction=args.validation_fraction,
        seed=args.seed,
    ).as_dict()
    evaluation_frames = {name: all_splits[name] for name in args.splits}
    if "all_rna" in args.candidate_policies:
        rna_frame, _ = _representative_rows(all_splits)
    else:
        rna_frame, _ = _representative_rows(evaluation_frames)
    _, compound_frame = _representative_rows(evaluation_frames)

    print("Compound-disjoint evaluation protocol")
    for split_name, frame in evaluation_frames.items():
        print(
            f"  {split_name}: compounds={frame['CompoundID'].nunique()}, "
            f"known pairs={len(frame)}, positives="
            f"{int((frame['Label'] == '1').sum())}, negatives="
            f"{int((frame['Label'] == '0').sum())}"
        )
    print(
        "  Candidate policy: rank only original known label-0/label-1 pairs; "
        "unknown pairs are excluded."
    )
    if "all_rna" in args.candidate_policies:
        print(
            f"  Large-search policy: rank all {len(rna_frame)} RNA windows; "
            "known label-1 pairs are relevant and unmeasured pairs are "
            "unjudged/non-relevant for metric calculation."
        )

    with args.config.expanduser().resolve().open("rb") as handle:
        loader_config = pickle.load(handle)
    loader_config.mode = "SPU"

    model = SMRTnetBiEncoder.from_smrtnet_checkpoint(
        config_path=args.config,
        checkpoint_path=base_checkpoint,
        cuda=args.cuda,
        projection_dim=projection_dim,
        projection_hidden_dim=projection_hidden_dim,
        freeze_encoders=True,
    )
    model.eval()
    untrained_rna_state = _clone_state(model.rna_projection)
    untrained_compound_state = _clone_state(model.compound_projection)

    print(
        f"Caching frozen encoder features for {len(rna_frame)} unique RNAs "
        f"and {len(compound_frame)} unique compounds."
    )
    rna_features = _rna_features(
        model,
        rna_frame,
        loader_config,
        device,
        args.rna_batch_size,
        args.log_every,
    )
    compound_features = _compound_features(
        model,
        compound_frame,
        loader_config,
        device,
        args.compound_batch_size,
        args.log_every,
    )
    rna_row_by_id = {
        int(value): row for row, value in enumerate(rna_frame["RNAID"])
    }
    compound_row_by_id = {
        int(value): row
        for row, value in enumerate(compound_frame["CompoundID"])
    }

    records: List[Dict[str, object]] = []
    model.rna_projection.load_state_dict(untrained_rna_state, strict=True)
    model.compound_projection.load_state_dict(
        untrained_compound_state, strict=True
    )
    records.extend(
        _evaluate_model(
            "untrained",
            model,
            evaluation_frames,
            rna_features,
            compound_features,
            rna_row_by_id,
            compound_row_by_id,
            ks,
            args.candidate_policies,
            device,
        )
    )

    for name, path, _ in checkpoints:
        model.load_projection_checkpoint(path, map_location=device)
        records.extend(
            _evaluate_model(
                name,
                model,
                evaluation_frames,
                rna_features,
                compound_features,
                rna_row_by_id,
                compound_row_by_id,
                ks,
                args.candidate_policies,
                device,
            )
        )

    columns = [
        "model",
        "split",
        "candidate_policy",
        "queries",
        "mean_candidates",
        "mean_positives",
        "MRR",
        *[f"Recall@{k}" for k in ks],
    ]
    result = pd.DataFrame.from_records(records).loc[:, columns]
    result["queries"] = result["queries"].astype(int)

    display = result.copy()
    numeric_metrics = ["MRR", *[f"Recall@{k}" for k in ks]]
    for column in numeric_metrics:
        display[column] = display[column].map(lambda value: f"{value:.6f}")
    for column in ("mean_candidates", "mean_positives"):
        display[column] = display[column].map(lambda value: f"{value:.2f}")

    print("\nRetrieval metrics (macro average over compound queries)")
    print(display.to_string(index=False))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, sep="\t", index=False)
    print(f"\nSaved evaluation metrics: {output_path}")
    print("RETRIEVAL EVALUATION PASSED")


if __name__ == "__main__":
    main()
