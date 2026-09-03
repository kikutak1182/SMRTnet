#!/usr/bin/env python3
"""Run one SMRTnet sample end to end on a GPU.

This script intentionally uses the installed ``smrtnet`` package for the
original model implementation. The PyPI package vendors the customized ESM
and fast-transformers code required by the released checkpoints.
"""

import argparse
import math
import os
import pickle
import sys
import time
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Load a released SMRTnet checkpoint and infer one row."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=REPO_ROOT / "data" / "SMRTnet_data.txt",
        help="Headerless tab-separated SMILES/Sequence/Structure/Label file.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "results" / "SMRTnet_model" / "config.pkl",
        help="Released SMRTnet config.pkl.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=REPO_ROOT
        / "results"
        / "SMRTnet_model"
        / "SMRTnet_cv1.pth",
        help="Released full-model checkpoint.",
    )
    parser.add_argument(
        "--row",
        type=int,
        default=0,
        help="Zero-based data row to run (default: 0).",
    )
    parser.add_argument(
        "--cuda",
        type=int,
        default=0,
        help="Logical CUDA device index (default: 0).",
    )
    return parser.parse_args()


def require_file(path, description):
    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"{description} was not found: {path}")
    return path


def resolve_config_paths(config):
    """Make paths stored in config.pkl independent of the launch directory."""
    for attribute in (
        "lm_rna_config",
        "lm_rna_model",
        "lm_mol_config",
        "lm_mol_model",
    ):
        value = Path(getattr(config, attribute)).expanduser()
        if not value.is_absolute():
            value = REPO_ROOT / value
        value = value.resolve()
        if not value.exists():
            raise FileNotFoundError(
                f"config.{attribute} points to a missing path: {value}"
            )
        setattr(config, attribute, str(value))


def gibibytes(byte_count):
    return byte_count / (1024**3)


def forward_marker(status, name):
    """Create a hook that records whether a named encoder was executed."""

    def mark_forward(module, inputs, output):
        status[name] = True

    return mark_forward


def main():
    args = parse_args()
    if args.row < 0:
        raise ValueError("--row must be zero or greater")

    # SMRTnet contains several relative resource paths, so use the repository
    # root as the working directory even when this script is launched elsewhere.
    # The released package also imports LM_RNA/LM_Mol as top-level modules.
    os.chdir(REPO_ROOT)
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))

    try:
        import pandas as pd
        import torch
        from torch.utils.data import DataLoader

        from smrtnet.loader import data_process_loader
        from smrtnet.model import SmrtNet
        from smrtnet.utils import dgl_collate_func_ds
    except ImportError as error:
        raise RuntimeError(
            "SMRTnet dependencies are unavailable. Activate the 'smrtnet' "
            "Conda environment before running this script."
        ) from error

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available. Run this script inside a GPU qlogin/qsub "
            "job after loading the CUDA module."
        )
    if args.cuda >= torch.cuda.device_count():
        raise ValueError(
            f"--cuda {args.cuda} was requested, but only "
            f"{torch.cuda.device_count()} logical GPU(s) are visible"
        )

    torch.cuda.set_device(args.cuda)
    device = torch.device(f"cuda:{args.cuda}")
    data_path = require_file(args.data, "Input data")
    config_path = require_file(args.config, "Model config")
    checkpoint_path = require_file(args.checkpoint, "Model checkpoint")

    print("=" * 72)
    print("SMRTnet one-sample smoke test")
    print("=" * 72)
    print(f"repository : {REPO_ROOT}")
    print(f"python     : {sys.version.split()[0]}")
    print(f"pytorch    : {torch.__version__}")
    print(f"cuda       : {torch.version.cuda}")
    print(f"device     : {device} ({torch.cuda.get_device_name(args.cuda)})")
    print(
        "device VRAM: "
        f"{gibibytes(torch.cuda.get_device_properties(args.cuda).total_memory):.2f} GiB"
    )
    print(f"config     : {config_path}")
    print(f"checkpoint : {checkpoint_path}")
    print(f"data row   : {data_path} (row {args.row})")

    with config_path.open("rb") as handle:
        config = pickle.load(handle)
    config.cuda = args.cuda
    config.mode = "SPU"
    resolve_config_paths(config)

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
        raise IndexError(f"Data row {args.row} does not exist in {data_path}")
    sample.reset_index(drop=True, inplace=True)

    sequence = sample.at[0, "Sequence"]
    structure = sample.at[0, "Structure"]
    smiles = sample.at[0, "SMILES"]
    if len(sequence) != len(structure):
        raise ValueError(
            "RNA sequence and structure lengths differ: "
            f"{len(sequence)} != {len(structure)}"
        )
    if len(sequence) != 31:
        raise ValueError(
            f"Released SMRTnet expects a 31-nt training window, got {len(sequence)}"
        )

    print("\n[1/4] Sample loaded")
    print(f"  SMILES length   : {len(smiles)}")
    print(f"  RNA length      : {len(sequence)}")
    print(f"  RNA sequence    : {sequence}")
    print(f"  RNA structure   : {structure}")
    print(f"  label           : {sample.at[0, 'Label']}")

    dataset = data_process_loader(
        sample.index.values,
        sample["Label"].values,
        sample,
        config,
    )
    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        drop_last=False,
        collate_fn=dgl_collate_func_ds,
    )
    graph, smiles_tokens, rna_local, rna_tokens, label = next(iter(loader))

    graph = graph.to(device)
    rna_local = rna_local.float().to(device)
    de_idx = torch.as_tensor(smiles_tokens["input_ids"], device=device)
    de_mask = torch.as_tensor(smiles_tokens["attention_mask"], device=device)
    re_input_ids = rna_tokens["input_ids"].to(device)
    re_attention_mask = rna_tokens["attention_mask"].to(device)

    print("\n[2/4] Preprocessing completed")
    print(f"  DGL graph device: {graph.device}")
    print(f"  graph nodes     : {graph.num_nodes()}")
    print(f"  graph edges     : {graph.num_edges()}")
    print(f"  SMILES IDs      : {tuple(de_idx.shape)}")
    print(f"  RNA local input : {tuple(rna_local.shape)}")
    print(f"  RNA token IDs   : {tuple(re_input_ids.shape)}")

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    load_started = time.perf_counter()

    print("\n[3/4] Loading model and CV checkpoint (this may take a while)")
    model = SmrtNet(config)
    state_dict = torch.load(checkpoint_path, map_location="cpu")
    if isinstance(state_dict, dict) and "state_dict" in state_dict:
        state_dict = state_dict["state_dict"]
    model.load_state_dict(state_dict, strict=True)
    del state_dict
    model = model.to(device)
    model.eval()
    torch.cuda.synchronize(device)
    print(f"  model loaded in : {time.perf_counter() - load_started:.1f} s")
    print(f"  parameters      : {sum(p.numel() for p in model.parameters()):,}")

    encoder_calls = {
        "MolFormer": False,
        "RNASwan-seq": False,
        "RNA sequence-structure CNN": False,
    }
    hook_handles = [
        model.blocks.register_forward_hook(
            forward_marker(encoder_calls, "MolFormer")
        ),
        model.pretrain_bert.register_forward_hook(
            forward_marker(encoder_calls, "RNASwan-seq")
        ),
        # fct is the final projection in the local RNA CNN branch.
        model.fct.register_forward_hook(
            forward_marker(encoder_calls, "RNA sequence-structure CNN")
        ),
    ]

    inference_started = time.perf_counter()
    try:
        with torch.inference_mode():
            logits = model(
                graph,
                de_idx,
                de_mask,
                rna_local,
                re_input_ids,
                re_attention_mask,
            )
            probability = torch.sigmoid(logits)
    finally:
        for handle in hook_handles:
            handle.remove()
    torch.cuda.synchronize(device)
    inference_seconds = time.perf_counter() - inference_started

    logit_finite = bool(torch.isfinite(logits).all().item())
    probability_finite = bool(torch.isfinite(probability).all().item())
    probability_value = float(probability.item())
    shape_ok = tuple(logits.shape) == (1, 1)
    probability_ok = probability_finite and 0.0 <= probability_value <= 1.0

    current_memory = gibibytes(torch.cuda.memory_allocated(device))
    peak_memory = gibibytes(torch.cuda.max_memory_allocated(device))
    peak_reserved = gibibytes(torch.cuda.max_memory_reserved(device))

    print("\n[4/4] Inference result")
    print(f"  logit shape       : {logits.shape}")
    print(f"  logit              : {float(logits.item()):.8f}")
    print(f"  probability        : {probability_value:.8f}")
    print(f"  finite             : {logit_finite and probability_finite}")
    print(f"  inference time     : {inference_seconds:.3f} s")
    print(f"  GPU allocated      : {current_memory:.2f} GiB")
    print(f"  peak GPU allocated : {peak_memory:.2f} GiB")
    print(f"  peak GPU reserved  : {peak_reserved:.2f} GiB")
    for encoder_name, called in encoder_calls.items():
        print(f"  {encoder_name:18s}: {'executed' if called else 'not executed'}")

    total_memory = gibibytes(
        torch.cuda.get_device_properties(args.cuda).total_memory
    )
    checks = {
        "checkpoint loaded": True,
        "DGL graph on CUDA": graph.device.type == "cuda",
        "RNA tokenization": (
            re_input_ids.shape[0] == 1 and re_input_ids.numel() > 0
        ),
        "MolFormer executed": encoder_calls["MolFormer"],
        "RNASwan-seq executed": encoder_calls["RNASwan-seq"],
        "RNA sequence-structure CNN executed": encoder_calls[
            "RNA sequence-structure CNN"
        ],
        "logit shape [1, 1]": shape_ok,
        "finite output": logit_finite and probability_finite,
        "probability in [0, 1]": probability_ok,
        "GPU memory within device": peak_memory <= total_memory,
    }
    print("\nChecks")
    for name, passed in checks.items():
        print(f"  {'PASS' if passed else 'FAIL':4s}  {name}")

    if not all(checks.values()):
        failed = [name for name, passed in checks.items() if not passed]
        raise RuntimeError("Smoke test failed: " + ", ".join(failed))

    if not math.isfinite(peak_memory):
        raise RuntimeError("CUDA peak-memory measurement was not finite")

    print("\nSMOKE TEST PASSED")


if __name__ == "__main__":
    main()
