#!/usr/bin/env python3
"""Run one sample through the provisional SMRTnet bi-encoder."""

import argparse
import math
import os
import pickle
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Smoke-test concat, projection, normalization, and score."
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
    parser.add_argument("--row", type=int, default=0)
    parser.add_argument("--cuda", type=int, default=0)
    parser.add_argument("--projection-dim", type=int, default=128)
    parser.add_argument("--projection-hidden-dim", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.07)
    return parser.parse_args()


def require_file(path, description):
    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"{description} was not found: {path}")
    return path


def gibibytes(byte_count):
    return byte_count / (1024**3)


def main():
    args = parse_args()
    if args.row < 0:
        raise ValueError("--row must be zero or greater")

    os.chdir(REPO_ROOT)
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))

    try:
        import pandas as pd
        import torch
        from torch.utils.data import DataLoader

        from smrtnet.loader import data_process_loader
        from smrtnet.utils import dgl_collate_func_ds

        from retrieval.model import SMRTnetBiEncoder
    except ImportError as error:
        raise RuntimeError(
            "Activate the 'smrtnet' Conda environment before running this "
            "script."
        ) from error

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable. Run inside a GPU qlogin/qsub session."
        )
    if args.cuda < 0 or args.cuda >= torch.cuda.device_count():
        raise ValueError(
            f"--cuda {args.cuda} was requested, but only "
            f"{torch.cuda.device_count()} logical GPU(s) are visible"
        )

    torch.cuda.set_device(args.cuda)
    device = torch.device(f"cuda:{args.cuda}")
    data_path = require_file(args.data, "Input data")
    config_path = require_file(args.config, "Model config")
    checkpoint_path = require_file(args.checkpoint, "Model checkpoint")

    sample = pd.read_csv(
        data_path,
        sep="\t",
        header=None,
        names=["SMILES", "Sequence", "Structure", "Label"],
        dtype=str,
        skiprows=args.row,
        nrows=1,
    )
    if sample.empty:
        raise IndexError(f"Data row {args.row} does not exist")
    sample.reset_index(drop=True, inplace=True)

    with config_path.open("rb") as handle:
        loader_config = pickle.load(handle)
    loader_config.mode = "SPU"
    dataset = data_process_loader(
        sample.index.values,
        sample["Label"].values,
        sample,
        loader_config,
    )
    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        drop_last=False,
        collate_fn=dgl_collate_func_ds,
    )
    graph, smiles_tokens, rna_local, rna_tokens, _ = next(iter(loader))
    graph = graph.to(device)
    compound_ids = torch.as_tensor(
        smiles_tokens["input_ids"], device=device
    )
    compound_mask = torch.as_tensor(
        smiles_tokens["attention_mask"], device=device
    )
    rna_local = rna_local.float().to(device)
    rna_ids = rna_tokens["input_ids"].to(device)
    rna_mask = rna_tokens["attention_mask"].to(device)

    print("=" * 72)
    print("SMRTnet provisional bi-encoder smoke test")
    print("=" * 72)
    print(f"device           : {device} ({torch.cuda.get_device_name(args.cuda)})")
    print(f"checkpoint       : {checkpoint_path}")
    print(f"data row         : {args.row}")

    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    model = SMRTnetBiEncoder.from_smrtnet_checkpoint(
        config_path=config_path,
        checkpoint_path=checkpoint_path,
        cuda=args.cuda,
        projection_dim=args.projection_dim,
        projection_hidden_dim=args.projection_hidden_dim,
        temperature=args.temperature,
        freeze_encoders=True,
    )
    model.eval()

    with torch.inference_mode():
        output = model(
            graph,
            compound_ids,
            compound_mask,
            rna_local,
            rna_ids,
            rna_mask,
        )

    zr_norm = float(output.rna_embedding.norm(dim=-1).item())
    zc_norm = float(output.compound_embedding.norm(dim=-1).item())
    paired_logit = float(output.paired_logits.item())
    paired_probability = float(output.paired_probabilities.item())

    print("\nRepresentations")
    print(f"  concat(Er, Es) input : [1, {model.rna_input_dim}]")
    print(f"  concat(Em, Et) input : [1, {model.compound_input_dim}]")
    print(f"  Zr shape             : {output.rna_embedding.shape}")
    print(f"  Zc shape             : {output.compound_embedding.shape}")
    print(f"  ||Zr||               : {zr_norm:.8f}")
    print(f"  ||Zc||               : {zc_norm:.8f}")

    print("\nProvisional score (projection heads are still untrained)")
    print(f"  score matrix shape   : {output.similarity_matrix.shape}")
    print(f"  paired logit         : {paired_logit:.8f}")
    print(f"  sigmoid score        : {paired_probability:.8f}")
    print(f"  similarity scale     : {float(model.scale.item()):.8f}")

    # Test the intended first training stage: frozen SMRTnet encoders and
    # gradients only through the two projections plus logit scale.
    model.train()
    model.zero_grad(set_to_none=True)
    training_output = model(
        graph,
        compound_ids,
        compound_mask,
        rna_local,
        rna_ids,
        rna_mask,
    )
    training_loss = -training_output.paired_logits.mean()
    training_loss.backward()

    projection_parameters = list(model.rna_projection.parameters()) + list(
        model.compound_projection.parameters()
    )
    projection_gradients = [
        parameter.grad
        for parameter in projection_parameters
        if parameter.grad is not None
    ]
    projection_grads_ok = bool(projection_gradients) and all(
        bool(gradient.isfinite().all().item())
        for gradient in projection_gradients
    )
    encoder_grads_absent = all(
        parameter.grad is None for parameter in model.encoders.parameters()
    )
    encoder_frozen = all(
        not parameter.requires_grad
        for parameter in model.encoders.parameters()
    )
    encoder_eval_during_train = not model.encoders.training

    all_output_tensors = [
        output.rna_embedding,
        output.compound_embedding,
        output.similarity_matrix,
        output.paired_logits,
        output.paired_probabilities,
    ]
    all_finite = all(
        bool(tensor.isfinite().all().item())
        for tensor in all_output_tensors
    )
    probability_ok = 0.0 <= paired_probability <= 1.0
    zr_normalized = math.isclose(zr_norm, 1.0, rel_tol=1e-5, abs_tol=1e-6)
    zc_normalized = math.isclose(zc_norm, 1.0, rel_tol=1e-5, abs_tol=1e-6)
    peak_memory = gibibytes(torch.cuda.max_memory_allocated(device))
    total_memory = gibibytes(
        torch.cuda.get_device_properties(args.cuda).total_memory
    )

    checks = {
        "Zr shape [1, projection_dim]": tuple(output.rna_embedding.shape)
        == (1, args.projection_dim),
        "Zc shape [1, projection_dim]": tuple(
            output.compound_embedding.shape
        )
        == (1, args.projection_dim),
        "score matrix shape [1, 1]": tuple(
            output.similarity_matrix.shape
        )
        == (1, 1),
        "Zr is L2-normalized": zr_normalized,
        "Zc is L2-normalized": zc_normalized,
        "outputs are finite": all_finite,
        "sigmoid score is in [0, 1]": probability_ok,
        "SMRTnet encoders are frozen": encoder_frozen,
        "frozen encoders remain in eval mode": encoder_eval_during_train,
        "projection gradients are finite": projection_grads_ok,
        "encoder gradients are absent": encoder_grads_absent,
        "GPU memory within device": peak_memory <= total_memory,
    }

    print("\nChecks")
    for name, passed in checks.items():
        print(f"  {'PASS' if passed else 'FAIL':4s}  {name}")
    print(f"\npeak GPU memory: {peak_memory:.2f} GiB")

    if not all(checks.values()):
        failed = [name for name, passed in checks.items() if not passed]
        raise RuntimeError("Bi-encoder smoke test failed: " + ", ".join(failed))

    print("\nBI-ENCODER SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
