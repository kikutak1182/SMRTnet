"""Export trained SMRTnet retrieval embeddings as numeric NumPy arrays.

The primary files follow ``embedding_specification.md``:

* ``rna_embeddings.npy``: float32, shape [number of RNAs, embedding dim]
* ``rna_ids.txt``: one RNA ID per embedding row
* ``compound_embedding.npy``: float32, shape [number of compounds, embedding dim]

The saved vectors are the projection-head outputs before L2 normalization.
Cosine-search code should normalize both arrays when loading them.
"""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from retrieval.dataset import (  # noqa: E402
    SMRTnetPairDataset,
    prepare_interaction_dataset,
    read_interactions,
    retrieval_collate,
)
from retrieval.model import SMRTnetBiEncoder  # noqa: E402


RNA_EMBEDDING_NAME = "rna_embeddings.npy"
RNA_ID_NAME = "rna_ids.txt"
COMPOUND_EMBEDDING_NAME = "compound_embedding.npy"
COMPOUND_ID_NAME = "compound_ids.txt"
RNA_METADATA_NAME = "rna_metadata.tsv"
COMPOUND_METADATA_NAME = "compound_metadata.tsv"


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Export RNA and compound embeddings from a trained SMRTnet "
            "retrieval checkpoint."
        )
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=REPO_ROOT / "data" / "SMRTnet_data.txt",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "results" / "SMRTnet_model" / "config.pkl",
    )
    parser.add_argument(
        "--projection-checkpoint",
        type=Path,
        required=True,
        help="Projection checkpoint produced by retrieval/train.py.",
    )
    parser.add_argument(
        "--base-checkpoint",
        type=Path,
        default=None,
        help=(
            "Override the original SMRTnet checkpoint path recorded in the "
            "projection checkpoint."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "retrieval" / "embeddings",
    )
    parser.add_argument("--cuda", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rna-batch-size", type=int, default=8)
    parser.add_argument(
        "--compound-batch-size",
        type=int,
        default=1,
        help=(
            "Defaults to 1 so each compound is encoded in the same layout "
            "as a future single-compound query."
        ),
    )
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument(
        "--rna-limit",
        type=int,
        default=0,
        help="Diagnostic only: export the first N RNAs; 0 exports all.",
    )
    parser.add_argument(
        "--compound-limit",
        type=int,
        default=0,
        help="Diagnostic only: export the first N compounds; 0 exports all.",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def _load_checkpoint_metadata(path: Path) -> dict:
    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Projection checkpoint not found: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise TypeError("Projection checkpoint must contain a dictionary.")
    required = {
        "projection_dim",
        "projection_hidden_dim",
        "base_checkpoint",
    }
    missing = sorted(required.difference(payload))
    if missing:
        raise KeyError(f"Projection checkpoint is missing keys: {missing}")
    return payload


def _representative_rows(prepared: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Select one complete source row for each stable RNA/compound ID."""
    rnas = (
        prepared.sort_values("RNAID")
        .drop_duplicates("RNAID", keep="first")
        .sort_values("RNAID")
        .reset_index(drop=True)
    )
    compounds = (
        prepared.sort_values("CompoundID")
        .drop_duplicates("CompoundID", keep="first")
        .sort_values("CompoundID")
        .reset_index(drop=True)
    )
    return rnas, compounds


def _apply_limit(frame: pd.DataFrame, limit: int, name: str) -> pd.DataFrame:
    if limit < 0:
        raise ValueError(f"--{name}-limit cannot be negative")
    if limit == 0:
        return frame
    return frame.iloc[:limit].reset_index(drop=True)


def _encode_rnas(
    model: SMRTnetBiEncoder,
    frame: pd.DataFrame,
    loader_config: object,
    device: torch.device,
    batch_size: int,
    log_every: int,
) -> np.ndarray:
    dataset = SMRTnetPairDataset(frame, loader_config)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=retrieval_collate,
    )
    chunks: List[np.ndarray] = []
    completed = 0
    with torch.inference_mode():
        for batch in loader:
            embedding = model.encode_rna(
                batch.rna_local.to(device),
                batch.rna_input_ids.to(device),
                batch.rna_attention_mask.to(device),
                normalize=False,
            )
            chunks.append(embedding.detach().float().cpu().numpy())
            completed += embedding.shape[0]
            if completed == len(frame) or completed % log_every == 0:
                print(f"RNA embeddings: {completed}/{len(frame)}")
    return np.concatenate(chunks, axis=0).astype(np.float32, copy=False)


def _encode_compounds(
    model: SMRTnetBiEncoder,
    frame: pd.DataFrame,
    loader_config: object,
    device: torch.device,
    batch_size: int,
    log_every: int,
) -> np.ndarray:
    dataset = SMRTnetPairDataset(frame, loader_config)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=retrieval_collate,
    )
    chunks: List[np.ndarray] = []
    completed = 0
    with torch.inference_mode():
        for batch in loader:
            embedding = model.encode_compound(
                batch.graph.to(device),
                batch.compound_input_ids.to(device),
                batch.compound_attention_mask.to(device),
                normalize=False,
            )
            chunks.append(embedding.detach().float().cpu().numpy())
            completed += embedding.shape[0]
            if completed == len(frame) or completed % log_every == 0:
                print(f"Compound embeddings: {completed}/{len(frame)}")
    return np.concatenate(chunks, axis=0).astype(np.float32, copy=False)


def validate_embedding_array(
    name: str,
    values: np.ndarray,
    expected_rows: int,
    expected_dim: int,
) -> None:
    """Enforce the numeric requirements from embedding_specification.md."""
    if not isinstance(values, np.ndarray):
        raise TypeError(f"{name} must be a NumPy array")
    if values.dtype != np.float32:
        raise TypeError(f"{name} must be float32, got {values.dtype}")
    if values.shape != (expected_rows, expected_dim):
        raise ValueError(
            f"{name} must have shape {(expected_rows, expected_dim)}, "
            f"got {values.shape}"
        )
    if not np.isfinite(values).all():
        raise ValueError(f"{name} contains NaN or Inf")
    norms = np.linalg.norm(values, axis=1)
    if np.any(norms <= 0.0):
        bad = np.flatnonzero(norms <= 0.0).tolist()
        raise ValueError(f"{name} contains zero vectors at rows {bad[:10]}")


def _validate_ids(name: str, ids: Sequence[str], expected_rows: int) -> None:
    if len(ids) != expected_rows:
        raise ValueError(
            f"{name} contains {len(ids)} IDs for {expected_rows} embeddings"
        )
    if any(not value or not value.strip() for value in ids):
        raise ValueError(f"{name} contains an empty ID")
    if len(set(ids)) != len(ids):
        raise ValueError(f"{name} contains duplicate IDs")


def _output_paths(output_dir: Path) -> List[Path]:
    return [
        output_dir / RNA_EMBEDDING_NAME,
        output_dir / RNA_ID_NAME,
        output_dir / COMPOUND_EMBEDDING_NAME,
        output_dir / COMPOUND_ID_NAME,
        output_dir / RNA_METADATA_NAME,
        output_dir / COMPOUND_METADATA_NAME,
    ]


def _write_ids(path: Path, ids: Sequence[str]) -> None:
    path.write_text("\n".join(ids) + "\n", encoding="utf-8")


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

    output_dir = args.output_dir.expanduser().resolve()
    paths = _output_paths(output_dir)
    existing = [path for path in paths if path.exists()]
    if existing and not args.overwrite:
        raise FileExistsError(
            "Embedding output already exists: "
            + ", ".join(str(path) for path in existing)
            + ". Pass --overwrite to replace it."
        )

    projection_path = args.projection_checkpoint.expanduser().resolve()
    checkpoint = _load_checkpoint_metadata(projection_path)
    base_checkpoint = (
        args.base_checkpoint.expanduser().resolve()
        if args.base_checkpoint is not None
        else Path(checkpoint["base_checkpoint"]).expanduser().resolve()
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
    prepared = prepare_interaction_dataset(source)
    rna_frame, compound_frame = _representative_rows(prepared)
    rna_frame = _apply_limit(rna_frame, args.rna_limit, "rna")
    compound_frame = _apply_limit(
        compound_frame, args.compound_limit, "compound"
    )
    if rna_frame.empty or compound_frame.empty:
        raise ValueError("At least one RNA and one compound must be exported")

    with args.config.expanduser().resolve().open("rb") as handle:
        loader_config = pickle.load(handle)
    loader_config.mode = "SPU"

    model = SMRTnetBiEncoder.from_smrtnet_checkpoint(
        config_path=args.config,
        checkpoint_path=base_checkpoint,
        cuda=args.cuda,
        projection_dim=int(checkpoint["projection_dim"]),
        projection_hidden_dim=int(checkpoint["projection_hidden_dim"]),
        freeze_encoders=True,
    )
    model.load_projection_checkpoint(projection_path, map_location=device)
    model.eval()

    print(
        f"Loaded projection checkpoint: {projection_path} "
        f"(steps={checkpoint.get('steps', 'unknown')})"
    )
    print(
        f"Exporting {len(rna_frame)} RNAs and {len(compound_frame)} compounds "
        f"with dimension {model.embedding_dim}."
    )

    rna_embeddings = _encode_rnas(
        model,
        rna_frame,
        loader_config,
        device,
        args.rna_batch_size,
        args.log_every,
    )
    compound_embeddings = _encode_compounds(
        model,
        compound_frame,
        loader_config,
        device,
        args.compound_batch_size,
        args.log_every,
    )

    rna_ids = [f"rna_{int(value):06d}" for value in rna_frame["RNAID"]]
    compound_ids = [
        f"compound_{int(value):06d}" for value in compound_frame["CompoundID"]
    ]
    validate_embedding_array(
        RNA_EMBEDDING_NAME,
        rna_embeddings,
        len(rna_ids),
        model.embedding_dim,
    )
    validate_embedding_array(
        COMPOUND_EMBEDDING_NAME,
        compound_embeddings,
        len(compound_ids),
        model.embedding_dim,
    )
    _validate_ids(RNA_ID_NAME, rna_ids, len(rna_embeddings))
    _validate_ids(COMPOUND_ID_NAME, compound_ids, len(compound_embeddings))
    if rna_embeddings.shape[1] != compound_embeddings.shape[1]:
        raise ValueError("RNA and compound embedding dimensions differ")

    output_dir.mkdir(parents=True, exist_ok=True)
    np.save(output_dir / RNA_EMBEDDING_NAME, rna_embeddings, allow_pickle=False)
    np.save(
        output_dir / COMPOUND_EMBEDDING_NAME,
        compound_embeddings,
        allow_pickle=False,
    )
    _write_ids(output_dir / RNA_ID_NAME, rna_ids)
    _write_ids(output_dir / COMPOUND_ID_NAME, compound_ids)

    rna_metadata = rna_frame.loc[:, ["RNAID", "Sequence", "Structure"]].copy()
    rna_metadata.insert(0, "ID", rna_ids)
    rna_metadata.to_csv(
        output_dir / RNA_METADATA_NAME, sep="\t", index=False
    )
    compound_metadata = compound_frame.loc[:, ["CompoundID", "SMILES"]].copy()
    compound_metadata.insert(0, "ID", compound_ids)
    compound_metadata.to_csv(
        output_dir / COMPOUND_METADATA_NAME, sep="\t", index=False
    )

    rna_norms = np.linalg.norm(rna_embeddings, axis=1)
    compound_norms = np.linalg.norm(compound_embeddings, axis=1)
    print("EMBEDDING EXPORT PASSED")
    print(
        f"rna_embeddings: shape={rna_embeddings.shape}, "
        f"dtype={rna_embeddings.dtype}, "
        f"norm=[{rna_norms.min():.6f}, {rna_norms.max():.6f}]"
    )
    print(
        f"compound_embedding: shape={compound_embeddings.shape}, "
        f"dtype={compound_embeddings.dtype}, "
        f"norm=[{compound_norms.min():.6f}, {compound_norms.max():.6f}]"
    )
    print(f"Saved to: {output_dir}")


if __name__ == "__main__":
    main()
