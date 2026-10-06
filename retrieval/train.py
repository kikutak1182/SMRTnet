"""Train the provisional SMRTnet bi-encoder projection heads.

The initial training stage freezes all four released SMRTnet encoders. The
loss operates in the compound-to-RNA direction because that is the intended
retrieval direction. Only relationships explicitly labelled in the original
SMRTnet data enter the denominator; unknown cross-combinations are ignored.
"""

from __future__ import annotations

import argparse
import pickle
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence, Tuple

import torch
from torch import Tensor
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from retrieval.dataset import (  # noqa: E402
    CompoundBalancedBatchSampler,
    InteractionIndex,
    RetrievalBatch,
    SMRTnetPairDataset,
    compound_disjoint_split,
    read_interactions,
    retrieval_collate,
)
from retrieval.model import SMRTnetBiEncoder  # noqa: E402


@dataclass(frozen=True)
class RetrievalLossOutput:
    """Loss inputs after duplicate compound/RNA representations are removed."""

    loss: Tensor
    logits: Tensor
    positive_mask: Tensor
    negative_mask: Tensor
    compound_ids: Tensor
    rna_ids: Tensor


def first_unique(
    ids: Tensor,
    embeddings: Tensor,
) -> Tuple[Tensor, Tensor]:
    """Keep the first embedding for each ID while preserving batch order."""
    if ids.ndim != 1:
        raise ValueError(f"IDs must be one-dimensional, got {tuple(ids.shape)}")
    if embeddings.ndim != 2 or embeddings.shape[0] != ids.shape[0]:
        raise ValueError(
            "Embeddings must have shape [len(ids), dim], got "
            f"{tuple(embeddings.shape)} for {len(ids)} IDs"
        )

    seen = set()
    unique_ids = []
    first_indices = []
    for index, value in enumerate(ids.detach().cpu().tolist()):
        value = int(value)
        if value not in seen:
            seen.add(value)
            unique_ids.append(value)
            first_indices.append(index)

    indices = torch.tensor(
        first_indices, dtype=torch.long, device=embeddings.device
    )
    return (
        torch.tensor(unique_ids, dtype=torch.long),
        embeddings.index_select(0, indices),
    )


def masked_multi_positive_info_nce(
    logits: Tensor,
    positive_mask: Tensor,
    negative_mask: Tensor,
) -> Tensor:
    """Compute multi-positive InfoNCE over explicitly known relationships.

    For each compound row, the numerator is the summed softmax mass of every
    known positive RNA. The denominator contains known positives and original
    SMRTnet negatives. Unknown compound-RNA cross-combinations are excluded.
    Rows without at least one positive and one negative are skipped.
    """
    if logits.ndim != 2:
        raise ValueError("logits must be a two-dimensional score matrix")
    if positive_mask.shape != logits.shape or negative_mask.shape != logits.shape:
        raise ValueError("positive/negative masks must match logits shape")
    if positive_mask.dtype != torch.bool or negative_mask.dtype != torch.bool:
        raise TypeError("positive/negative masks must have dtype torch.bool")
    if bool((positive_mask & negative_mask).any().item()):
        raise ValueError("A relationship cannot be both positive and negative")

    eligible = positive_mask.any(dim=1) & negative_mask.any(dim=1)
    if not bool(eligible.any().item()):
        raise ValueError(
            "No compound row has both a known positive and known negative RNA"
        )

    selected_logits = logits[eligible]
    selected_positive = positive_mask[eligible]
    selected_known = (positive_mask | negative_mask)[eligible]
    negative_infinity = torch.finfo(selected_logits.dtype).min

    log_positive_mass = torch.logsumexp(
        selected_logits.masked_fill(~selected_positive, negative_infinity),
        dim=1,
    )
    log_known_mass = torch.logsumexp(
        selected_logits.masked_fill(~selected_known, negative_infinity),
        dim=1,
    )
    return (log_known_mass - log_positive_mass).mean()


def retrieval_loss_step(
    model: SMRTnetBiEncoder,
    batch: RetrievalBatch,
    interaction_index: InteractionIndex,
) -> RetrievalLossOutput:
    """Encode a batch and compute compound-to-RNA masked contrastive loss."""
    compound_embeddings = model.encode_compound(
        batch.graph,
        batch.compound_input_ids,
        batch.compound_attention_mask,
    )
    rna_embeddings = model.encode_rna(
        batch.rna_local,
        batch.rna_input_ids,
        batch.rna_attention_mask,
    )

    compound_ids, compound_embeddings = first_unique(
        batch.compound_ids, compound_embeddings
    )
    rna_ids, rna_embeddings = first_unique(batch.rna_ids, rna_embeddings)
    logits = model.similarity(compound_embeddings, rna_embeddings)
    positive_mask = interaction_index.positive_mask(
        compound_ids, rna_ids, device=logits.device
    )
    negative_mask = interaction_index.negative_mask(
        compound_ids, rna_ids, device=logits.device
    )
    loss = masked_multi_positive_info_nce(
        logits, positive_mask, negative_mask
    )
    return RetrievalLossOutput(
        loss=loss,
        logits=logits,
        positive_mask=positive_mask,
        negative_mask=negative_mask,
        compound_ids=compound_ids,
        rna_ids=rna_ids,
    )


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train SMRTnet bi-encoder projections with masked InfoNCE."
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
        "--checkpoint",
        type=Path,
        default=(
            REPO_ROOT
            / "results"
            / "SMRTnet_model"
            / "SMRTnet_cv1.pth"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "retrieval" / "checkpoints" / "projection.pt",
    )
    parser.add_argument("--cuda", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-fraction", type=float, default=0.8)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument(
        "--max-steps",
        type=int,
        default=0,
        help="Stop after this many total steps; 0 runs all epoch batches.",
    )
    parser.add_argument("--compounds-per-batch", type=int, default=2)
    parser.add_argument("--positives-per-compound", type=int, default=1)
    parser.add_argument("--negatives-per-compound", type=int, default=2)
    parser.add_argument("--projection-dim", type=int, default=128)
    parser.add_argument("--projection-hidden-dim", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.07)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = _parse_args(argv)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required; run inside a GPU qlogin/qsub job")
    if args.cuda < 0 or args.cuda >= torch.cuda.device_count():
        raise ValueError(
            f"--cuda {args.cuda} was requested, but only "
            f"{torch.cuda.device_count()} logical GPU(s) are visible"
        )
    if args.epochs <= 0:
        raise ValueError("--epochs must be positive")
    if args.max_steps < 0:
        raise ValueError("--max-steps cannot be negative")
    if args.learning_rate <= 0.0:
        raise ValueError("--learning-rate must be positive")
    if args.max_grad_norm <= 0.0:
        raise ValueError("--max-grad-norm must be positive")
    if args.log_every <= 0:
        raise ValueError("--log-every must be positive")

    output_path = Path(args.output).expanduser().resolve()
    if output_path.exists() and not args.overwrite:
        raise FileExistsError(
            f"Output already exists: {output_path}. Pass --overwrite to replace it."
        )

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.cuda.set_device(args.cuda)
    device = torch.device(f"cuda:{args.cuda}")

    source = read_interactions(args.data)
    splits = compound_disjoint_split(
        source,
        train_fraction=args.train_fraction,
        validation_fraction=args.validation_fraction,
        seed=args.seed,
    )
    interaction_index = InteractionIndex(splits.train)

    with Path(args.config).expanduser().resolve().open("rb") as handle:
        loader_config = pickle.load(handle)
    loader_config.mode = "SPU"
    dataset = SMRTnetPairDataset(splits.train, loader_config)
    sampler = CompoundBalancedBatchSampler(
        splits.train,
        compounds_per_batch=args.compounds_per_batch,
        positives_per_compound=args.positives_per_compound,
        negatives_per_compound=args.negatives_per_compound,
        seed=args.seed,
    )
    loader = DataLoader(
        dataset,
        batch_sampler=sampler,
        num_workers=0,
        collate_fn=retrieval_collate,
    )

    model = SMRTnetBiEncoder.from_smrtnet_checkpoint(
        config_path=args.config,
        checkpoint_path=args.checkpoint,
        cuda=args.cuda,
        projection_dim=args.projection_dim,
        projection_hidden_dim=args.projection_hidden_dim,
        temperature=args.temperature,
        freeze_encoders=True,
    )
    model.train()
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable,
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    print("Original SMRTnet encoders frozen; training projection heads only.")
    print(
        f"train rows={len(splits.train)}, compounds={splits.train['CompoundID'].nunique()}, "
        f"batches/epoch={len(loader)}, sampler batch size={sampler.batch_size}"
    )

    global_step = 0
    stop = False
    for epoch in range(args.epochs):
        sampler.set_epoch(epoch)
        for batch in loader:
            batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            result = retrieval_loss_step(model, batch, interaction_index)
            result.loss.backward()
            gradient_norm = clip_grad_norm_(trainable, args.max_grad_norm)
            optimizer.step()
            global_step += 1

            if global_step == 1 or global_step % args.log_every == 0:
                print(
                    f"epoch={epoch + 1} step={global_step} "
                    f"loss={float(result.loss.item()):.6f} "
                    f"grad_norm={float(gradient_norm):.4f} "
                    f"scores={tuple(result.logits.shape)} "
                    f"positive={int(result.positive_mask.sum().item())} "
                    f"negative={int(result.negative_mask.sum().item())}"
                )

            if args.max_steps and global_step >= args.max_steps:
                stop = True
                break
        if stop:
            break

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "rna_projection": model.rna_projection.state_dict(),
            "compound_projection": model.compound_projection.state_dict(),
            "logit_scale": model.logit_scale.detach().cpu(),
            "projection_dim": args.projection_dim,
            "projection_hidden_dim": args.projection_hidden_dim,
            "base_checkpoint": str(Path(args.checkpoint).expanduser().resolve()),
            "seed": args.seed,
            "train_fraction": args.train_fraction,
            "validation_fraction": args.validation_fraction,
            "steps": global_step,
        },
        output_path,
    )
    print(f"Saved trainable retrieval weights: {output_path}")


if __name__ == "__main__":
    main()
