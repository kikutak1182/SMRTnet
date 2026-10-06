#!/usr/bin/env python3
"""Run one masked-contrastive optimizer step on the released SMRTnet data."""

import argparse
import math
import pickle
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def parse_args():
    parser = argparse.ArgumentParser(
        description="Smoke-test one frozen-encoder contrastive training step."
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
    parser.add_argument("--cuda", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    return parser.parse_args()


def main():
    args = parse_args()

    try:
        import torch
        from torch.utils.data import DataLoader

        from retrieval.dataset import (
            CompoundBalancedBatchSampler,
            InteractionIndex,
            SMRTnetPairDataset,
            compound_disjoint_split,
            read_interactions,
            retrieval_collate,
        )
        from retrieval.model import SMRTnetBiEncoder
        from retrieval.train import retrieval_loss_step
    except ImportError as error:
        raise RuntimeError(
            "Activate the 'smrtnet' Conda environment before running this "
            "script."
        ) from error

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required; run inside a GPU qlogin/qsub job")
    if args.cuda < 0 or args.cuda >= torch.cuda.device_count():
        raise ValueError(
            f"--cuda {args.cuda} was requested, but only "
            f"{torch.cuda.device_count()} logical GPU(s) are visible"
        )

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.cuda.set_device(args.cuda)
    device = torch.device(f"cuda:{args.cuda}")

    source = read_interactions(args.data)
    splits = compound_disjoint_split(source, seed=args.seed)
    interaction_index = InteractionIndex(splits.train)
    with Path(args.config).expanduser().resolve().open("rb") as handle:
        loader_config = pickle.load(handle)
    loader_config.mode = "SPU"

    dataset = SMRTnetPairDataset(splits.train, loader_config)
    sampler = CompoundBalancedBatchSampler(
        splits.train,
        compounds_per_batch=2,
        positives_per_compound=1,
        negatives_per_compound=2,
        seed=args.seed,
    )
    loader = DataLoader(
        dataset,
        batch_sampler=sampler,
        num_workers=0,
        collate_fn=retrieval_collate,
    )
    batch = next(iter(loader))

    print("=" * 72)
    print("SMRTnet masked-contrastive training smoke test")
    print("=" * 72)
    print(f"device             : {device} ({torch.cuda.get_device_name(args.cuda)})")
    print(f"pair rows          : {len(batch.labels)}")
    print(f"positive pair rows : {int((batch.labels == 1).sum().item())}")
    print(f"negative pair rows : {int((batch.labels == 0).sum().item())}")
    print(f"batch compounds    : {batch.compound_ids.unique().numel()}")
    print(f"batch RNA inputs   : {batch.rna_ids.unique().numel()}")

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    model = SMRTnetBiEncoder.from_smrtnet_checkpoint(
        config_path=args.config,
        checkpoint_path=args.checkpoint,
        cuda=args.cuda,
        projection_dim=128,
        projection_hidden_dim=256,
        temperature=0.07,
        freeze_encoders=True,
    )
    model.train()
    trainable = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]
    optimizer = torch.optim.AdamW(trainable, lr=args.learning_rate)
    batch = batch.to(device)

    before = next(model.rna_projection.parameters()).detach().clone()
    optimizer.zero_grad(set_to_none=True)
    result = retrieval_loss_step(model, batch, interaction_index)
    result.loss.backward()

    projection_gradients = [
        parameter.grad
        for parameter in (
            list(model.rna_projection.parameters())
            + list(model.compound_projection.parameters())
        )
        if parameter.grad is not None
    ]
    gradients_finite = bool(projection_gradients) and all(
        bool(gradient.isfinite().all().item())
        for gradient in projection_gradients
    )
    gradients_nonzero = any(
        bool((gradient != 0).any().item()) for gradient in projection_gradients
    )
    encoder_grads_absent = all(
        parameter.grad is None for parameter in model.encoders.parameters()
    )
    optimizer.step()
    after = next(model.rna_projection.parameters()).detach()
    projection_changed = not torch.equal(before, after)

    eligible_compounds = (
        result.positive_mask.any(dim=1)
        & result.negative_mask.any(dim=1)
    )
    peak_memory = torch.cuda.max_memory_allocated(device) / (1024**3)
    total_memory = torch.cuda.get_device_properties(device).total_memory / (
        1024**3
    )
    checks = {
        "sampler emitted two compounds": result.compound_ids.numel() == 2,
        "sampler emitted positive rows": bool((batch.labels == 1).any().item()),
        "sampler emitted original negative rows": bool(
            (batch.labels == 0).any().item()
        ),
        "score matrix is compound by RNA": result.logits.shape[0] == 2,
        "every compound has positive and negative candidates": bool(
            eligible_compounds.all().item()
        ),
        "positive and negative masks are disjoint": not bool(
            (result.positive_mask & result.negative_mask).any().item()
        ),
        "loss is finite": bool(result.loss.isfinite().item()),
        "loss is non-negative": float(result.loss.item()) >= 0.0,
        "projection gradients are finite": gradients_finite,
        "projection gradients are nonzero": gradients_nonzero,
        "encoder gradients are absent": encoder_grads_absent,
        "optimizer changed projection weights": projection_changed,
        "GPU memory within device": peak_memory <= total_memory,
    }

    print("\nLoss")
    print(f"  score matrix shape : {tuple(result.logits.shape)}")
    print(f"  known positives    : {int(result.positive_mask.sum().item())}")
    print(f"  known negatives    : {int(result.negative_mask.sum().item())}")
    print(f"  loss               : {float(result.loss.item()):.8f}")
    print(f"  peak GPU memory    : {peak_memory:.2f} GiB")

    print("\nChecks")
    for name, passed in checks.items():
        print(f"  {'PASS' if passed else 'FAIL':4s}  {name}")

    if not math.isfinite(peak_memory):
        raise RuntimeError("CUDA peak-memory measurement was not finite")
    if not all(checks.values()):
        failed = [name for name, passed in checks.items() if not passed]
        raise RuntimeError("Training smoke test failed: " + ", ".join(failed))

    print("\nTRAINING SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
