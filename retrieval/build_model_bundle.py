"""Build the self-contained epoch-20 model distribution described in docs_model."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np
import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
RUNTIME_SOURCE = REPO_ROOT / "model_runtime"
ZERO_SHA256 = "0" * 64
MODEL_VERSION = "smrtnet_biencoder_epoch20_v1_r2"
RUNTIME_DISTRIBUTION = "rna-model-runtime"
RUNTIME_VERSION = "1.0.0"
RUNTIME_WHEEL = "rna_model_runtime-1.0.0-py3-none-any.whl"
VERIFICATION_ATOL = 1e-3
VERIFICATION_RTOL = 1e-4


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build and verify a complete epoch-20 inference bundle."
    )
    parser.add_argument(
        "--base-checkpoint",
        type=Path,
        default=REPO_ROOT / "results/SMRTnet_model/SMRTnet_cv1.pth",
    )
    parser.add_argument(
        "--projection-checkpoint",
        type=Path,
        default=REPO_ROOT / "retrieval/checkpoints/projection_epoch20.pt",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "results/SMRTnet_model/config.pkl",
    )
    parser.add_argument(
        "--verification-source",
        type=Path,
        default=REPO_ROOT / "retrieval/embeddings_smoke_epoch20",
        help="Directory whose metadata TSVs provide verification inputs.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "model_distribution/rna_compound_model_epoch20_v1_r2",
    )
    parser.add_argument(
        "--verification-device",
        default="cpu",
        help="Device used to generate and consistency-check expected outputs.",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _artifact(relative: str, root: Path) -> dict:
    path = root / relative
    if not path.is_file() or path.is_symlink():
        raise FileNotFoundError(f"Required distribution file is missing: {path}")
    return {"path": relative, "sha256": _sha256(path)}


def _copy_runtime_sources(stage: Path) -> None:
    package_source = RUNTIME_SOURCE / "rna_model_runtime"
    shutil.copytree(package_source, stage / "rna_model_runtime")
    shutil.copy2(RUNTIME_SOURCE / "setup.py", stage / "setup.py")
    shutil.copy2(REPO_ROOT / "LICENSE", stage / "LICENSE")

    spec = importlib.util.find_spec("smrtnet")
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError(
            "The installed smrtnet package is required to vendor its exact "
            "model implementation into the runtime wheel"
        )
    installed = Path(next(iter(spec.submodule_search_locations))).resolve()
    vendored = stage / "smrtnet"
    vendored.mkdir()
    (vendored / "__init__.py").write_text(
        '"""Minimal vendored SMRTnet inference implementation."""\n',
        encoding="utf-8",
    )
    shutil.copy2(installed / "model.py", vendored / "model.py")
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo", "*.so")
    for directory in ("LM_Mol", "fast_transformers", "transformers"):
        shutil.copytree(
            installed / directory,
            vendored / directory,
            ignore=ignore,
        )

    # The released class hardcodes CUDA while constructing fusion layers and
    # while reading temporary pretrained files. The fusion layers are unused
    # by this bi-encoder runtime; loading construction-only files on CPU makes
    # the same strictly loaded checkpoint usable on both supported devices.
    model_path = vendored / "model.py"
    source = model_path.read_text(encoding="utf-8")
    cuda_scale = (
        "self.scale = torch.sqrt(torch.FloatTensor([hid_dim // n_heads])).cuda()"
    )
    if cuda_scale not in source:
        raise RuntimeError("Could not find the expected SMRTnet CUDA scale line")
    source = source.replace(
        cuda_scale,
        "self.scale = torch.sqrt(torch.FloatTensor([hid_dim // n_heads]))",
    )
    source = source.replace(
        "map_location=torch.device('cuda:'+str(args.cuda))",
        "map_location='cpu'",
    )
    model_path.write_text(source, encoding="utf-8")


def _build_wheel(runtime_dir: Path) -> Path:
    with tempfile.TemporaryDirectory(prefix="rna-model-wheel-") as temporary:
        stage = Path(temporary) / "source"
        stage.mkdir()
        _copy_runtime_sources(stage)
        subprocess.run(
            [
                sys.executable,
                "setup.py",
                "--quiet",
                "bdist_wheel",
                "--dist-dir",
                str(runtime_dir),
            ],
            cwd=stage,
            check=True,
        )
    wheel = runtime_dir / RUNTIME_WHEEL
    if not wheel.is_file():
        built = sorted(runtime_dir.glob("*.whl"))
        raise RuntimeError(f"Expected wheel {wheel.name}; built: {built}")
    return wheel


def _torch_load(path: Path) -> dict:
    value = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(value, dict):
        raise TypeError(f"Checkpoint must contain a dictionary: {path}")
    return value


def _write_model_artifacts(
    root: Path,
    base_checkpoint: Path,
    projection_checkpoint: Path,
    config_path: Path,
) -> None:
    weights = root / "weights"
    assets = root / "assets"
    weights.mkdir(parents=True)
    (assets / "rna_config").mkdir(parents=True)

    projection = _torch_load(projection_checkpoint)
    # The projection heads were trained with frozen encoders. Do not silently
    # combine them with another CV checkpoint when exporting a release.
    trained_base = projection.get("base_checkpoint")
    if not trained_base or not Path(trained_base).is_file():
        raise ValueError("Projection checkpoint must identify its available training backbone")
    base_sha256 = _sha256(base_checkpoint)
    if _sha256(Path(trained_base)) != base_sha256:
        raise ValueError("Base checkpoint differs from the projection training backbone")
    shutil.copy2(base_checkpoint, weights / "base_model.pt")
    if _sha256(weights / "base_model.pt") != base_sha256:
        raise RuntimeError("Base checkpoint copy is incomplete or changed during export")
    required_projection = {
        "rna_projection",
        "compound_projection",
        "logit_scale",
        "projection_dim",
        "projection_hidden_dim",
    }
    missing = sorted(required_projection.difference(projection))
    if missing:
        raise KeyError(f"Projection checkpoint is missing keys: {missing}")
    clean_projection = {
        key: projection[key]
        for key in (
            "rna_projection",
            "compound_projection",
            "logit_scale",
            "projection_dim",
            "projection_hidden_dim",
            "seed",
            "steps",
        )
        if key in projection
    }
    clean_projection["training_epochs"] = 20
    torch.save(clean_projection, weights / "retrieval_projection.pt")

    with config_path.open("rb") as handle:
        config = pickle.load(handle)
    names = (
        "channel",
        "cls",
        "gat_attn_drops",
        "gat_feat_drops",
        "gat_num_heads",
        "gnn_hid_dim_drug",
        "gnn_in_feats",
        "gnn_num_layers",
        "hidden_dim_graph",
        "hidden_dim_mol_lm",
        "hidden_dim_rna",
        "hidden_dim_rna_lm",
        "kernal",
        "lm_ft",
        "mode",
        "pad",
    )
    config_values = {name: getattr(config, name) for name in names}
    (assets / "model_config.json").write_text(
        json.dumps(config_values, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    shutil.copy2(
        REPO_ROOT / "LM_RNA/parameters.json/config.json",
        assets / "rna_config/config.json",
    )
    shutil.copy2(
        REPO_ROOT / "LM_Mol/bert_vocab.txt",
        assets / "mol_vocab.txt",
    )
    torch.save({}, assets / "empty_rna_pretrained.pt")
    torch.save({"state_dict": {}}, assets / "empty_mol_pretrained.pt")


def _read_verification_inputs(source: Path) -> dict:
    with (source / "rna_metadata.tsv").open(
        "r", encoding="utf-8", newline=""
    ) as handle:
        rna_rows = list(csv.DictReader(handle, delimiter="\t"))
    with (source / "compound_metadata.tsv").open(
        "r", encoding="utf-8", newline=""
    ) as handle:
        compound_rows = list(csv.DictReader(handle, delimiter="\t"))
    if len(rna_rows) < 2 or len(compound_rows) < 2:
        raise ValueError("Verification inputs require at least two of each modality")
    sequences = [row["Sequence"] for row in rna_rows[:2]]
    structures = [row["Structure"] for row in rna_rows[:2]]
    smiles = [row["SMILES"] for row in compound_rows[:2]]
    if len(set(sequences)) < 2 or len(set(smiles)) < 2:
        raise ValueError("Verification inputs must contain distinct examples")
    return {
        "rna": {"sequences": sequences, "structures": structures},
        "compound": {"smiles": smiles},
    }


def _manifest(root: Path, expected_ready: bool) -> dict:
    expected = (
        {
            "rna_expected": _artifact(
                "verification/rna_expected.npy", root
            ),
            "compound_expected": _artifact(
                "verification/compound_expected.npy", root
            ),
        }
        if expected_ready
        else {
            "rna_expected": {
                "path": "verification/rna_expected.npy",
                "sha256": ZERO_SHA256,
            },
            "compound_expected": {
                "path": "verification/compound_expected.npy",
                "sha256": ZERO_SHA256,
            },
        }
    )
    return {
        "format_version": 1,
        "model_version": MODEL_VERSION,
        "dimension": 128,
        "output_stage": "projection_before_normalization",
        "normalization": "l2",
        "similarity": "cosine",
        "runtime": {
            "distribution": RUNTIME_DISTRIBUTION,
            "version": RUNTIME_VERSION,
            "entrypoint": "rna_model_runtime:load_model",
            "wheel": _artifact(f"runtime/{RUNTIME_WHEEL}", root),
        },
        "environment": {
            "python": ">=3.10,<3.11",
            "devices": ["cpu", "cuda"],
            "requirements": _artifact("requirements.lock", root),
        },
        "rna_input": {
            "alphabet": "AUCG",
            "min_length": 31,
            "max_length": 31,
            "structure": "required",
            "structure_alphabet": ".()",
        },
        "artifacts": {
            "base_model": _artifact("weights/base_model.pt", root),
            "retrieval_projection": _artifact(
                "weights/retrieval_projection.pt", root
            ),
            "model_config": _artifact("assets/model_config.json", root),
            "rna_config": _artifact("assets/rna_config/config.json", root),
            "mol_vocab": _artifact("assets/mol_vocab.txt", root),
            "empty_rna_pretrained": _artifact(
                "assets/empty_rna_pretrained.pt", root
            ),
            "empty_mol_pretrained": _artifact(
                "assets/empty_mol_pretrained.pt", root
            ),
        },
        "verification": {
            "inputs": _artifact("verification/inputs.json", root),
            **expected,
            "atol": VERIFICATION_ATOL,
            "rtol": VERIFICATION_RTOL,
        },
    }


def _write_manifest(root: Path, manifest: dict) -> None:
    (root / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
    )


def _generate_verification(root: Path, wheel: Path, device: str) -> None:
    with tempfile.TemporaryDirectory(prefix="rna-model-install-") as temporary:
        target = Path(temporary) / "site-packages"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--quiet",
                "--no-deps",
                "--ignore-requires-python",
                "--target",
                str(target),
                str(wheel),
            ],
            check=True,
        )
        environment = os.environ.copy()
        environment["PYTHONPATH"] = str(target)
        environment.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-rna-model")
        subprocess.run(
            [
                sys.executable,
                str(RUNTIME_SOURCE / "generate_verification.py"),
                "--model-dir",
                str(root),
                "--device",
                device,
            ],
            cwd=Path(temporary),
            env=environment,
            check=True,
        )


def _check_reference_embeddings(root: Path, source: Path) -> None:
    """Check generated outputs against the earlier GPU epoch-20 export."""
    pairs = (
        ("rna_expected.npy", "rna_embeddings.npy"),
        ("compound_expected.npy", "compound_embedding.npy"),
    )
    for generated_name, reference_name in pairs:
        generated = np.load(
            root / "verification" / generated_name, allow_pickle=False
        )
        reference = np.load(source / reference_name, allow_pickle=False)
        if generated.shape != reference.shape or reference.dtype != np.float32:
            raise RuntimeError(
                f"Invalid reference embedding {reference_name}: "
                f"shape={reference.shape}, dtype={reference.dtype}"
            )
        np.testing.assert_allclose(
            generated,
            reference,
            atol=VERIFICATION_ATOL,
            rtol=VERIFICATION_RTOL,
            err_msg=(
                f"Runtime output differs from GPU reference {reference_name}"
            ),
        )


def _validate_final_bundle(root: Path, manifest: dict) -> None:
    try:
        import jsonschema
    except ImportError as error:
        raise RuntimeError("jsonschema is required to validate the bundle") from error
    with (REPO_ROOT / "docs_model/model_manifest.schema.json").open(
        "r", encoding="utf-8"
    ) as handle:
        schema = json.load(handle)
    jsonschema.validate(manifest, schema)

    declared = {
        manifest["runtime"]["wheel"]["path"],
        manifest["environment"]["requirements"]["path"],
        manifest["verification"]["inputs"]["path"],
        manifest["verification"]["rna_expected"]["path"],
        manifest["verification"]["compound_expected"]["path"],
        *[value["path"] for value in manifest["artifacts"].values()],
    }
    if len(declared) != 12:
        raise RuntimeError("Every distributed inference file must be declared once")
    for relative in declared:
        descriptor = None
        for section in (
            [manifest["runtime"]["wheel"]],
            [manifest["environment"]["requirements"]],
            [
                manifest["verification"]["inputs"],
                manifest["verification"]["rna_expected"],
                manifest["verification"]["compound_expected"],
            ],
            list(manifest["artifacts"].values()),
        ):
            for candidate in section:
                if candidate["path"] == relative:
                    descriptor = candidate
        if descriptor is None or _sha256(root / relative) != descriptor["sha256"]:
            raise RuntimeError(f"Final checksum validation failed: {relative}")

    for name in ("rna_expected.npy", "compound_expected.npy"):
        values = np.load(root / "verification" / name, allow_pickle=False)
        if values.shape != (2, 128) or values.dtype != np.float32:
            raise RuntimeError(f"Invalid verification array {name}: {values.shape}")
        if not np.isfinite(values).all():
            raise RuntimeError(f"Verification array contains NaN/Inf: {name}")


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = _parse_args(argv)
    base_checkpoint = args.base_checkpoint.expanduser().resolve()
    projection_checkpoint = args.projection_checkpoint.expanduser().resolve()
    config_path = args.config.expanduser().resolve()
    verification_source = args.verification_source.expanduser().resolve()
    for path in (base_checkpoint, projection_checkpoint, config_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    if not verification_source.is_dir():
        raise FileNotFoundError(verification_source)

    root = args.output_dir.expanduser().resolve()
    if root.exists():
        if not args.overwrite:
            raise FileExistsError(
                f"Output already exists: {root}. Pass --overwrite to replace it."
            )
        shutil.rmtree(root)
    (root / "runtime").mkdir(parents=True)
    (root / "verification").mkdir(parents=True)

    wheel = _build_wheel(root / "runtime")
    _write_model_artifacts(
        root, base_checkpoint, projection_checkpoint, config_path
    )
    shutil.copy2(RUNTIME_SOURCE / "requirements.lock", root / "requirements.lock")
    shutil.copy2(RUNTIME_SOURCE / "BUNDLE_README.md", root / "README.md")
    inputs = _read_verification_inputs(verification_source)
    (root / "verification/inputs.json").write_text(
        json.dumps(inputs, indent=2) + "\n", encoding="utf-8"
    )

    # The runtime verifies artifact checksums before inference. Write a
    # temporary schema-valid manifest, generate expected outputs through the
    # installed wheel, then replace the two placeholder checksums.
    _write_manifest(root, _manifest(root, expected_ready=False))
    _generate_verification(root, wheel, args.verification_device)
    _check_reference_embeddings(root, verification_source)
    manifest = _manifest(root, expected_ready=True)
    _write_manifest(root, manifest)
    _validate_final_bundle(root, manifest)

    print("MODEL DISTRIBUTION PASSED")
    print(f"model_version: {MODEL_VERSION}")
    print(f"bundle: {root}")
    print(f"wheel: {wheel.name}")
    print(f"base checkpoint: {base_checkpoint}")
    print(f"projection checkpoint: {projection_checkpoint}")


if __name__ == "__main__":
    main()
