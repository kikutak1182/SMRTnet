#!/usr/bin/env python3
"""Verify independent extraction of SMRTnet's four pretrained encoders."""

import argparse
import math
import os
import sys
import time
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Extract Er/Es/Em/Et from a released SMRTnet checkpoint and "
            "verify their shapes, equivalence, and modality independence."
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
        "--row",
        type=int,
        default=0,
        help="Zero-based anchor row (default: 0).",
    )
    parser.add_argument(
        "--cuda",
        type=int,
        default=0,
        help="Logical CUDA device index (default: 0).",
    )
    parser.add_argument(
        "--atol",
        type=float,
        default=1e-6,
        help="Absolute tolerance for representation comparisons.",
    )
    parser.add_argument(
        "--rtol",
        type=float,
        default=1e-5,
        help="Relative tolerance for representation comparisons.",
    )
    return parser.parse_args()


def require_file(path, description):
    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"{description} was not found: {path}")
    return path


def gibibytes(byte_count):
    return byte_count / (1024**3)


def all_finite(tensors):
    return all(bool(tensor.isfinite().all().item()) for tensor in tensors)


def close(left, right, atol, rtol):
    import torch

    return bool(torch.allclose(left, right, atol=atol, rtol=rtol))


def make_capture(storage, name):
    def capture(module, inputs, output):
        storage[name] = output.detach()

    return capture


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

        from retrieval.encoders import SMRTnetEncoders
    except ImportError as error:
        raise RuntimeError(
            "SMRTnet dependencies are unavailable. Activate the 'smrtnet' "
            "Conda environment before running this script."
        ) from error

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available. Run inside a GPU qlogin/qsub session."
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

    frame = pd.read_csv(
        data_path,
        sep="\t",
        header=None,
        names=["SMILES", "Sequence", "Structure", "Label"],
        dtype=str,
    )
    if args.row >= len(frame):
        raise IndexError(f"Data row {args.row} does not exist")

    anchor = frame.iloc[args.row]
    candidates = frame[
        (frame["SMILES"] != anchor["SMILES"])
        & (frame["Sequence"] != anchor["Sequence"])
        & (frame["Sequence"].str.len() == 31)
        & (frame["Structure"].str.len() == 31)
    ]
    if candidates.empty:
        raise RuntimeError(
            "Could not find a row with a different compound and RNA"
        )
    other = candidates.iloc[0]

    # 0: anchor; 1: different compound/same RNA; 2: same compound/different RNA.
    # This lets us test both modality isolation and sensitivity in one batch.
    samples = pd.DataFrame(
        [
            anchor.to_dict(),
            {
                "SMILES": other["SMILES"],
                "Sequence": anchor["Sequence"],
                "Structure": anchor["Structure"],
                "Label": anchor["Label"],
            },
            {
                "SMILES": anchor["SMILES"],
                "Sequence": other["Sequence"],
                "Structure": other["Structure"],
                "Label": anchor["Label"],
            },
        ]
    )
    samples.reset_index(drop=True, inplace=True)

    print("=" * 76)
    print("SMRTnet independent-encoder smoke test")
    print("=" * 76)
    print(f"device     : {device} ({torch.cuda.get_device_name(args.cuda)})")
    print(f"checkpoint : {checkpoint_path}")
    print(f"anchor row : {args.row}")
    print(f"test batch : {len(samples)} synthetic pairs")

    # The loader needs only mode-related fields. The real config is loaded by
    # SMRTnetEncoders; use it here so preprocessing remains identical to SMRTnet.
    import pickle

    with config_path.open("rb") as handle:
        loader_config = pickle.load(handle)
    loader_config.mode = "SPU"

    dataset = data_process_loader(
        samples.index.values,
        samples["Label"].values,
        samples,
        loader_config,
    )
    loader = DataLoader(
        dataset,
        batch_size=len(samples),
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

    print("\n[1/4] Inputs prepared")
    print(f"  DGL graph device : {graph.device}")
    print(f"  compound tokens  : {tuple(compound_ids.shape)}")
    print(f"  RNA local tensor : {tuple(rna_local.shape)}")
    print(f"  RNA tokens       : {tuple(rna_ids.shape)}")

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    encoders = SMRTnetEncoders.from_checkpoint(
        config_path=config_path,
        checkpoint_path=checkpoint_path,
        cuda=args.cuda,
    )
    encoders.eval()
    torch.cuda.synchronize(device)

    print("\n[2/4] CV checkpoint loaded strictly")
    print(f"  load time        : {time.perf_counter() - started:.1f} s")
    print(
        "  parameters       : "
        f"{sum(parameter.numel() for parameter in encoders.parameters()):,}"
    )

    with torch.inference_mode():
        rna = encoders.encode_rna(rna_local, rna_ids, rna_mask)
        # MolFormer's linear attention redraws its random feature map on each
        # forward, including eval mode. Save the RNG states so the reference
        # full forward can make a numerically fair comparison.
        cpu_rng_state = torch.get_rng_state()
        cuda_rng_state = torch.cuda.get_rng_state(device)
        compound = encoders.encode_compound(
            graph, compound_ids, compound_mask
        )

    representations = {
        "Er / RNASwan-seq": rna.Er,
        "Es / RNA CNN": rna.Es,
        "Em / MolFormer": compound.Em,
        "Et / DGL-GAT": compound.Et,
    }

    print("\n[3/4] Independent representations extracted")
    for name, tensor in representations.items():
        print(f"  {name:19s}: {tuple(tensor.shape)}")
    print(f"  concat(Er, Es)     : {tuple(rna.concatenated.shape)}")
    print(f"  concat(Em, Et)     : {tuple(compound.concatenated.shape)}")

    # Verify that the independently reproduced arithmetic matches the exact
    # tensors seen by the original full forward immediately before MDF.
    captured = {}
    hooks = [
        encoders.backbone.LN1.register_forward_hook(
            make_capture(captured, "Er")
        ),
        encoders.backbone.LN3.register_forward_hook(
            make_capture(captured, "Es")
        ),
        encoders.backbone.LN2.register_forward_hook(
            make_capture(captured, "Em")
        ),
        encoders.backbone.LN4.register_forward_hook(
            make_capture(captured, "Et")
        ),
    ]
    try:
        torch.set_rng_state(cpu_rng_state)
        torch.cuda.set_rng_state(cuda_rng_state, device)
        with torch.inference_mode():
            original_logits = encoders.backbone(
                graph,
                compound_ids,
                compound_mask,
                rna_local,
                rna_ids,
                rna_mask,
            )
    finally:
        for hook in hooks:
            hook.remove()

    extracted = {
        "Er": rna.Er,
        "Es": rna.Es,
        "Em": compound.Em,
        "Et": compound.Et,
    }
    equivalence = {
        name: close(extracted[name], captured[name], args.atol, args.rtol)
        for name in extracted
    }

    # Rows 0/1 share RNA but have different compounds. Rows 0/2 share the
    # compound but have different RNAs.
    rna_independent = close(
        rna.concatenated[0], rna.concatenated[1], args.atol, args.rtol
    )
    compound_independent = close(
        compound.concatenated[0],
        compound.concatenated[2],
        args.atol,
        args.rtol,
    )
    rna_sensitive = not close(
        rna.concatenated[0], rna.concatenated[2], args.atol, args.rtol
    )
    compound_sensitive = not close(
        compound.concatenated[0],
        compound.concatenated[1],
        args.atol,
        args.rtol,
    )

    finite = all_finite(list(representations.values()))
    expected_shapes = all(
        tuple(tensor.shape) == (3, 128)
        for tensor in representations.values()
    )
    concat_shapes = (
        tuple(rna.concatenated.shape) == (3, 256)
        and tuple(compound.concatenated.shape) == (3, 256)
    )
    logits_ok = tuple(original_logits.shape) == (3, 1) and bool(
        original_logits.isfinite().all().item()
    )
    peak_memory = gibibytes(torch.cuda.max_memory_allocated(device))
    peak_reserved = gibibytes(torch.cuda.max_memory_reserved(device))
    total_memory = gibibytes(
        torch.cuda.get_device_properties(args.cuda).total_memory
    )

    checks = {
        "checkpoint strict load": True,
        "four shapes are [3, 128]": expected_shapes,
        "concatenated shapes are [3, 256]": concat_shapes,
        "all representations finite": finite,
        "Er matches original forward": equivalence["Er"],
        "Es matches original forward": equivalence["Es"],
        "Em matches original forward": equivalence["Em"],
        "Et matches original forward": equivalence["Et"],
        "RNA unaffected by compound change": rna_independent,
        "compound unaffected by RNA change": compound_independent,
        "RNA responds to RNA change": rna_sensitive,
        "compound responds to compound change": compound_sensitive,
        "original full forward remains valid": logits_ok,
        "GPU memory within device": peak_memory <= total_memory,
    }

    print("\n[4/4] Verification")
    for name, passed in checks.items():
        print(f"  {'PASS' if passed else 'FAIL':4s}  {name}")
    print(f"\n  peak GPU allocated: {peak_memory:.2f} GiB")
    print(f"  peak GPU reserved : {peak_reserved:.2f} GiB")

    if not math.isfinite(peak_memory):
        raise RuntimeError("CUDA peak-memory measurement was not finite")
    if not all(checks.values()):
        failed = [name for name, passed in checks.items() if not passed]
        raise RuntimeError("Encoder smoke test failed: " + ", ".join(failed))

    print("\nENCODER SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
