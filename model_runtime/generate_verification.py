"""Generate and self-check model-distribution verification embeddings."""

import argparse
import json
from pathlib import Path

import numpy as np

from rna_model_runtime import load_model


def _check(name, actual, expected_rows):
    if actual.shape != (expected_rows, 128):
        raise RuntimeError(f"{name}: unexpected shape {actual.shape}")
    if actual.dtype != np.float32:
        raise RuntimeError(f"{name}: unexpected dtype {actual.dtype}")
    if not np.isfinite(actual).all():
        raise RuntimeError(f"{name}: NaN or Inf")
    if np.any(np.linalg.norm(actual, axis=1) <= 1e-12):
        raise RuntimeError(f"{name}: zero vector")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    model_dir = args.model_dir.expanduser().resolve()
    with (model_dir / "verification/inputs.json").open("r", encoding="utf-8") as handle:
        inputs = json.load(handle)
    sequences = inputs["rna"]["sequences"]
    structures = inputs["rna"]["structures"]
    smiles = inputs["compound"]["smiles"]

    model = load_model(model_dir=model_dir, device=args.device)
    rna = model.encode_rna(sequences=sequences, structures=structures)
    compound = model.encode_compound(smiles=smiles)
    _check("RNA", rna, len(sequences))
    _check("compound", compound, len(smiles))

    np.testing.assert_allclose(
        model.encode_rna(sequences=sequences, structures=structures),
        rna,
        atol=1e-6,
        rtol=1e-5,
    )
    np.testing.assert_allclose(
        model.encode_compound(smiles=smiles),
        compound,
        atol=1e-6,
        rtol=1e-5,
    )

    rna_single = np.concatenate(
        [
            model.encode_rna(sequences=[sequence], structures=[structure])
            for sequence, structure in zip(sequences, structures)
        ],
        axis=0,
    )
    compound_single = np.concatenate(
        [model.encode_compound(smiles=[value]) for value in smiles], axis=0
    )
    np.testing.assert_allclose(rna_single, rna, atol=1e-6, rtol=1e-5)
    np.testing.assert_allclose(compound_single, compound, atol=1e-6, rtol=1e-5)

    rna_reverse = model.encode_rna(
        sequences=list(reversed(sequences)),
        structures=list(reversed(structures)),
    )
    compound_reverse = model.encode_compound(smiles=list(reversed(smiles)))
    np.testing.assert_allclose(rna_reverse[::-1], rna, atol=1e-6, rtol=1e-5)
    np.testing.assert_allclose(
        compound_reverse[::-1], compound, atol=1e-6, rtol=1e-5
    )

    np.save(model_dir / "verification/rna_expected.npy", rna, allow_pickle=False)
    np.save(
        model_dir / "verification/compound_expected.npy",
        compound,
        allow_pickle=False,
    )
    print("VERIFICATION EMBEDDINGS PASSED")


if __name__ == "__main__":
    main()
