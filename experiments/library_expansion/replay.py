"""Measure the effect of re-encoding the entire public catalogue with TF32 off."""
import os
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from retrieval import dual_control as graph, dual_inductive as enc
from retrieval.local_graph import DenseGraphs
from retrieval.retrieval_validation_audit import ROOT, catalogue, read_json, sha, write_json

from . import backbone
from .run import SIDES, public


def _errors(actual, archived):
    if actual.shape != archived.shape or actual.dtype != np.float32 or not np.isfinite(actual).all():
        raise ValueError("Invalid replay matrix")
    norms = np.linalg.norm(archived, axis=1)
    if not np.all(np.isfinite(norms) & (norms > 0)):
        raise ValueError("Invalid reference norms")
    delta = actual - archived
    relative = np.linalg.norm(delta, axis=1) / norms
    return dict(max_abs=float(np.abs(delta).max()), max_relative_l2=float(relative.max()),
                mean_relative_l2=float(relative.mean()), worst_id=int(relative.argmax()))


def _masked(fold, split, hashes):
    path = enc.OUTPUT / f"fold{fold}.pt"
    meta = read_json(path.with_suffix(".json"))
    digest = sha(path)
    if (meta["split"] != split or digest != meta["checkpoint_sha256"]
            or any(sha(ROOT / k) != v for k, v in meta["sources"].items())):
        raise ValueError("Changed RiboPrint checkpoint or training inputs")
    hashes[str(path.relative_to(ROOT))] = digest
    state = torch.load(path, weights_only=True, map_location="cpu")
    start = 2 * state["recipes"].index("masked")
    members = state["members"][start:start + 2]
    if (state["fold"] != fold or state["recipes"] != meta["selected"]
            or [m["seed"] for m in members] != [42, 43]):
        raise ValueError("Unexpected masked ensemble")
    return enc.Ensemble(members)


def replay(root, fold):
    """Write both models' public vectors in ascending global ID order."""
    started = monotonic()
    root = Path(root)
    directory = root / f"fold{fold}"
    directory.mkdir(parents=True, exist_ok=True)
    data = catalogue()
    split = data["splits"][fold]
    refs = public(fold, split)
    hashes = {}
    assets = read_json(enc.DEFAULT / "protocol.json")["assets"]
    raw_path = enc.DEFAULT / f"public{fold}.npz"
    graph_path = enc.DEFAULT / "graphs.pt"
    for path in (raw_path, graph_path):
        digest = sha(path)
        if digest != assets[path.name]:
            raise ValueError(f"Unexpected public cache: {path}")
        hashes[str(path.relative_to(ROOT))] = digest
    for path in (ROOT / f"results/SMRTnet_model/SMRTnet_cv{fold}.pth",
                 ROOT / f"runs/dual_control_20261216/fold{fold}.npz",
                 enc.OUTPUT / f"fold{fold}.npz", ROOT / "data/SMRTnet_data.txt",
                 Path(backbone.__file__), Path(__file__)):
        hashes[str(path.resolve().relative_to(ROOT))] = sha(path)
    teacher = _masked(fold, split, hashes)
    heads = graph.load_heads(fold, hashes=hashes)
    graphs = DenseGraphs(**torch.load(graph_path, weights_only=True, map_location="cpu"))
    backend = backbone.load(fold)
    if torch.backends.cudnn.allow_tf32 or torch.backends.cuda.matmul.allow_tf32:
        raise ValueError("Expected TF32 disabled throughout replay")

    outputs, errors = {}, {}
    with np.load(raw_path) as original, torch.inference_mode():
        for i, side in enumerate(SIDES):
            rows = data[side + "s"]
            raw = getattr(backbone, side)(backend, rows)
            errors["backbone_" + side] = _errors(raw, original[side])
            if side == "rna":
                features = enc.rna_inputs(rows)
                g = graph.encode_rna(heads, raw, graphs)
            else:
                features = enc.chemical_inputs(rows)
                g = graph.encode_compound(heads, raw)
            # Reproduce the two-seed block's weight in the original four-head export.
            p = getattr(teacher, "encode_" + side)(enc.views(features, torch.from_numpy(raw)))
            p = p.numpy() / np.float32(np.sqrt(2))
            for method, x in (("RiboPrint", p), ("RiboGraph", g)):
                key = f"{method}_{side}"
                errors[key] = _errors(x, refs[method][i])
                outputs[key] = x
            print("Public replay", fold, side, errors, flush=True)

    path = directory / "replay.npz"
    with path.with_suffix(".tmp").open("wb") as stream:
        np.savez(stream, **outputs)
    path.with_suffix(".tmp").replace(path)
    write_json(path.with_suffix(".json"), dict(
        fold=fold, stage="replay", library=sha(root / "library.json"), sha256=sha(path),
        inputs=hashes, errors=errors, shapes={k: list(x.shape) for k, x in outputs.items()},
        job=os.getenv("JOB_ID"), gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
        numpy=np.__version__, tf32=False, seconds=monotonic() - started))
