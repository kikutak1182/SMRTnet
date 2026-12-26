"""Encode added candidates with the frozen public-fold RiboAnchor towers."""
from __future__ import annotations

from time import monotonic

import numpy as np

from retrieval.dual_portable import Encoder
from retrieval.retrieval_validation_audit import ROOT, read_json, sha


def _model(fold):
    directory = ROOT / f"runs/dual_final_20261218/fold{fold}"
    protocol = read_json(ROOT / "results/dual_encoder_20261218/protocol.json")["protocol"]
    selection = directory / "selection.json"
    if sha(selection) != protocol["folds"][str(fold)]["sha256"]:
        raise ValueError(f"Unexpected RiboAnchor selection for fold {fold}")
    info = read_json(selection)
    if info["fold"] != fold or info["primary"] != "compact320":
        raise ValueError(f"Expected compact320 for fold {fold}")
    return directory, info


def _encode(directory, info, filename, records, batch_size):
    path = directory / filename
    if sha(path) != info["files"][filename]:
        raise ValueError(f"RiboAnchor checkpoint mismatch: {path}")
    vectors = np.empty((len(records), 320), dtype=np.float32)
    if len(records):
        started = last_log = monotonic()
        encoder = Encoder(path)
        for start in range(0, len(records), batch_size):
            batch = records[start:start + batch_size]
            encoded = encoder(batch)
            if encoded.shape != (len(batch), 320) or not np.isfinite(encoded).all():
                raise ValueError(f"Invalid RiboAnchor output for {filename} at row {start}")
            stop = start + len(batch)
            vectors[start:stop] = encoded
            now = monotonic()
            if now - last_log >= 30 or (stop == len(records) and len(records) > batch_size):
                print(f"RiboAnchor {directory.name} {encoder.side} {stop}/{len(records)} "
                      f"({now - started:.1f}s)", flush=True)
                last_log = now
    return vectors


def encode(fold, rnas, smiles, batch_size=256):
    """Return RNA and compound matrices, each in input order, without rescaling.

    Supply (31-nt sequence, dot-bracket structure) pairs and SMILES strings.
    The trained projection and RNA offset are included in the portable towers.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    directory, info = _model(fold)
    return (
        _encode(directory, info, "rna.pt", rnas, batch_size),
        _encode(directory, info, "chem.pt", smiles, batch_size),
    )


def check(fold, data, count=8):
    """Replay a spread of original catalogue IDs and return maximum absolute errors."""
    directory, info = _model(fold)
    if info["split"] != data["splits"][fold]:
        raise ValueError(f"RiboAnchor split mismatch for fold {fold}")
    path = directory / "vectors.npz"
    if sha(path) != info["files"][path.name]:
        raise ValueError(f"RiboAnchor vector mismatch: {path}")
    if count < 1:
        raise ValueError("count must be positive")
    sides = ("rna", "compound")
    inputs, indices = [], []
    for side in sides:
        source = data[side + "s"]
        ids = np.linspace(0, len(source) - 1, min(count, len(source)), dtype=int)
        indices.append(ids)
        inputs.append([source[i] for i in ids])
    errors = {}
    with np.load(path) as saved:
        for side, ids, actual in zip(sides, indices, encode(fold, *inputs)):
            expected = saved["compact320_" + side][ids]
            np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=1e-5)
            errors[side] = float(np.max(np.abs(actual - expected)))
    return errors
