"""Build common decoy libraries and frozen per-fold embeddings. No refitting."""
from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
import platform
import time

import numpy as np

from retrieval.retrieval_validation_audit import ROOT, catalogue, read_json, sha, write_json

DEFAULT = ROOT / "runs/library_expansion/20261227"
HERE = Path(__file__).resolve().parent
SIDES = ("rna", "compound")
MODELS = {"RiboPrint": 256, "RiboAnchor": 320, "RiboGraph": 384}


def inputs(root):
    manifest = read_json(root / "library.json")
    for name in SIDES:
        path = root / f"{name}.csv"
        if sha(path) != manifest["outputs"][path.name]:
            raise ValueError(f"Library change: {path}")
    with (root / "rna.csv").open() as f:
        pairs = [(r["sequence"], r["structure"]) for r in csv.DictReader(f)]
    with (root / "compound.csv").open() as f:
        smiles = [r["smiles"] for r in csv.DictReader(f)]
    return pairs, smiles


def save(path, sides, checks):
    dim = MODELS.get(path.stem, 256)
    for x in sides:
        if x.ndim != 2 or x.shape[1] != dim or x.dtype != np.float32 or not np.isfinite(x).all():
            raise ValueError(f"Invalid output {path}")
    with path.with_suffix(".tmp").open("wb") as stream:
        np.savez(stream, **dict(zip(SIDES, sides)))
    path.with_suffix(".tmp").replace(path)
    write_json(path.with_suffix(".json"), dict(**checks, sha256=sha(path),
                                               shapes=[list(x.shape) for x in sides]))
    print("Saved", path, flush=True)


def verified(path, root, fold):
    meta = read_json(path.with_suffix(".json"))
    if (meta["fold"] != fold or meta["library"] != sha(root / "library.json")
            or sha(path) != meta["sha256"]):
        raise ValueError(f"Stale or mismatched output {path}")
    return meta


def public(fold, split):
    """Public vectors in (RNA, compound) order, with the original ensemble scales."""
    directory = ROOT / f"runs/dual_final_20261218/fold{fold}"
    protocol = read_json(ROOT / "results/dual_encoder_20261218/protocol.json")["protocol"]
    if sha(directory / "selection.json") != protocol["folds"][str(fold)]["sha256"]:
        raise ValueError("Unexpected model selection")
    sel = read_json(directory / "selection.json")
    if sel["split"] != split or sel["primary"] != "compact320":
        raise ValueError("Unexpected public split or model")
    paths = {
        "RiboPrint": (ROOT / f"runs/dual_inductive_20261216/fold{fold}.npz", "inductive"),
        "RiboGraph": (ROOT / f"runs/dual_control_20261216/fold{fold}.npz", "control"),
        "RiboAnchor": (directory / "vectors.npz", None),
    }
    vectors = {}
    for method, (path, family) in paths.items():
        if family:
            hashes = sel["inputs"][family]
            if sha(path) != hashes["vectors"] or sha(path.with_suffix(".json")) != hashes["meta"]:
                raise ValueError(f"Changed model inputs for {method}")
        elif sha(path) != sel["files"]["vectors.npz"]:
            raise ValueError("Changed RiboAnchor vectors")
        with np.load(path) as z:
            key = "compact320_" if method == "RiboAnchor" else ""
            sides = tuple(z[key + s] for s in SIDES)
        if method == "RiboPrint":
            meta = read_json(path.with_suffix(".json"))
            start = 256 * meta["selected"].index("masked")
            sides = tuple(x[:, start:start + 256].copy() for x in sides)
        vectors[method] = sides
    return vectors


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("prepare", "anchor", "backbone", "graphs", "project", "replay", "evaluate"))
    p.add_argument("--root", type=Path, default=DEFAULT)
    task = os.getenv("SGE_TASK_ID", "")
    p.add_argument("--fold", type=int, default=task if task.isdecimal() else None, choices=range(1, 6))
    p.add_argument("--output", type=Path, default=ROOT / "results/library_expansion")
    args = p.parse_args()
    root, fold = args.root, args.fold
    if args.stage == "prepare":
        from .library import prepare
        print(prepare(root))
        return
    if args.stage == "evaluate":
        from .evaluate import evaluate
        evaluate(root, args.output)
        return
    if fold not in range(1, 6):
        p.error("--fold or SGE_TASK_ID is required")
    import torch
    import rdkit
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    started = time.monotonic()
    directory = root / f"fold{fold}"
    directory.mkdir(parents=True, exist_ok=True)
    if args.stage == "replay":
        from .replay import replay
        replay(root, fold)
        return
    records = inputs(root)
    data = catalogue()
    info = dict(fold=fold, library=sha(root / "library.json"), stage=args.stage,
                environment=dict(job=os.getenv("JOB_ID"), python=platform.python_version(),
                                 host=platform.node(), torch=str(torch.__version__), threads=1,
                                 numpy=np.__version__, rdkit=rdkit.__version__))
    if args.stage == "anchor":
        from . import anchor
        info["code"] = sha(Path(anchor.__file__))
        info["replay_error"] = anchor.check(fold, data)
        print("RiboAnchor replay", info["replay_error"])
        sides = anchor.encode(fold, *records)
        info["seconds"] = time.monotonic() - started
        save(directory / "RiboAnchor.npz", sides, info)
    elif args.stage == "backbone":
        extract(directory, records, data, info, started)
    elif args.stage == "graphs":
        graph_cache(root, records[0], fold)
    elif args.stage == "project":
        project(directory, records, data, info, started)


def extract(directory, records, data, info, started):
    """Replay both archived and single-row features before batched GPU inference."""
    import torch
    from retrieval.bidirectional_cv import DEFAULT as cache
    from . import backbone

    fold = info["fold"]
    backend = backbone.load(fold)
    info["environment"]["gpu"] = torch.cuda.get_device_name()
    info["code"] = sha(Path(backbone.__file__))
    info["weights"] = sha(ROOT / f"results/SMRTnet_model/SMRTnet_cv{fold}.pth")
    path = cache / f"public{fold}.npz"
    if sha(path) != read_json(cache / "protocol.json")["assets"][path.name]:
        raise ValueError("Public feature cache changed")
    with np.load(path) as ref:
        for side in SIDES:
            old = data[side + "s"]
            ids = np.linspace(0, len(old) - 1, 64, dtype=int)
            actual = getattr(backbone, side)(backend, [old[i] for i in ids])
            expected = ref[side][ids]
            error = float(np.max(np.abs(actual - expected)))
            # Archived RNA CNN features can differ at the third decimal place
            # under cuDNN's TF32 defaults. Check each vector and separately
            # compare batching against fresh singletons under the same settings.
            relative = np.linalg.norm(actual - expected, axis=1) / np.linalg.norm(expected, axis=1)
            print(side, "archived replay", error, "relative L2", relative.max())
            info[side] = dict(public_error=error, max_relative_l2=float(relative.max()))
            if not np.all(relative < 0.002):
                raise ValueError("Feature replay failed")
            if side == "rna" and error > 1e-3:
                with torch.inference_mode(), torch.backends.cudnn.flags(enabled=True, allow_tf32=True):
                    old_mode = torch.cat([backend._encode_rna_one(*old[i]) for i in ids]).cpu().numpy()
                info[side]["cudnn_tf32_singleton_error"] = float(np.max(np.abs(old_mode - expected)))
                print("Public singleton comparison", info[side])
    sides = []
    for side, items in zip(SIDES, records):
        chunks = []
        step = 10000 if side == "rna" else 5000
        for i in range(0, len(items), step):
            chunks.append(getattr(backbone, side)(backend, items[i:i + step]))
            print(side, i + len(chunks[-1]), round(time.monotonic() - started, 1))
        x = np.concatenate(chunks)
        ids = np.linspace(0, len(items) - 1, 16, dtype=int)
        with torch.inference_mode():
            expected = torch.cat([backend._encode_rna_one(*items[i]) if side == "rna"
                                  else backend._encode_compound_one(items[i]) for i in ids]).cpu().numpy()
        error = float(np.max(np.abs(x[ids] - expected)))
        print(side, "singleton replay", error)
        np.testing.assert_allclose(x[ids], expected, atol=3e-4, rtol=3e-4)
        info[side]["singleton_error"] = error
        sides.append(x)
    info["seconds"] = time.monotonic() - started
    save(directory / "backbone.npz", sides, info)


GRAPH_BLOCK = 2000


def graph_cache(root, pairs, task):
    """Split the library into five CPU tasks. All model folds share these graphs."""
    from retrieval.local_graph import DenseGraphs, build_graph
    import torch

    directory = root / "graphs"
    directory.mkdir(exist_ok=True)
    digest = sha(root / "rna.csv")
    for start in range((task - 1) * GRAPH_BLOCK, len(pairs), 5 * GRAPH_BLOCK):
        batch = pairs[start:start + GRAPH_BLOCK]
        graphs = DenseGraphs.from_graphs([build_graph(s, d) for s, d in batch])
        path = directory / f"{start}.pt"
        torch.save(dict(rna=digest, start=start, graphs=vars(graphs)), path)
        print("Wrote graphs", start, len(batch))


def project(directory, records, data, info, started):
    import torch
    from retrieval import dual_inductive as enc, dual_control as graph
    from retrieval.local_graph import DenseGraphs, build_graph

    root, fold = directory.parent, info["fold"]
    path = directory / "backbone.npz"
    info["backbone"] = verified(path, root, fold)["sha256"]
    split = data["splits"][fold]
    refs = public(fold, split)
    pt = enc.OUTPUT / f"fold{fold}.pt"
    meta = read_json(pt.with_suffix(".json"))
    if (meta["split"] != split or sha(pt) != meta["checkpoint_sha256"]
            or any(sha(ROOT / k) != v for k, v in meta["sources"].items())):
        raise ValueError("Changed RiboPrint training sources or weights")
    state = torch.load(pt, weights_only=True, map_location="cpu")
    idx = state["recipes"].index("masked")
    members = state["members"][2 * idx:2 * idx + 2]
    if (state["fold"] != fold or state["recipes"] != meta["selected"]
            or [m["seed"] for m in members] != [42, 43]):
        raise ValueError("Unexpected RiboPrint ensemble")
    teacher = enc.Ensemble(members)
    weights = {}
    heads = graph.load_heads(fold, hashes=weights)
    rna_hash = sha(root / "rna.csv")

    @torch.inference_mode()
    def encode(method, side, items, raw, start=None):
        if method == "RiboPrint":
            features = enc.rna_inputs(items) if side == "rna" else enc.chemical_inputs(items)
            transform = getattr(teacher, "encode_" + side)
            # Public vectors are one two-seed block of a four-seed ensemble.
            return transform(enc.views(features, torch.from_numpy(raw))).numpy() / np.float32(np.sqrt(2))
        if side == "compound":
            return graph.encode_compound(heads, raw)
        if start is None:
            graphs = DenseGraphs.from_graphs([build_graph(*pair) for pair in items])
        else:
            payload = torch.load(root / f"graphs/{start}.pt", map_location="cpu", weights_only=True)
            if payload["rna"] != rna_hash or payload["start"] != start:
                raise ValueError("Graph library mismatch")
            graphs = DenseGraphs(**payload["graphs"])
        return graph.encode_rna(heads, raw, graphs)

    with np.load(path) as frozen, np.load(enc.DEFAULT / f"public{fold}.npz") as original:
        for method in ("RiboPrint", "RiboGraph"):
            sides, errors = [], {}
            for i, (side, items) in enumerate(zip(SIDES, records)):
                ids = np.linspace(0, len(data[side + "s"]) - 1, 64, dtype=int)
                actual = encode(method, side, [data[side + "s"][k] for k in ids], original[side][ids])
                expected = refs[method][i][ids]
                np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=0)
                errors[side] = float(np.max(np.abs(actual - expected)))
                print(method, side, "replay", errors[side])
                raw = frozen[side]
                chunks = []
                for start in range(0, len(items), GRAPH_BLOCK):
                    batch = slice(start, start + GRAPH_BLOCK)
                    chunks.append(encode(method, side, items[batch], raw[batch], start))
                    if start % 20000 == 0:
                        print(method, side, start, round(time.monotonic() - started, 1))
                sides.append(np.concatenate(chunks))
            save(directory / f"{method}.npz", sides, dict(
                **info, replay_error=errors, seconds_since_start=time.monotonic() - started,
                weights=weights if method == "RiboGraph" else meta["checkpoint_sha256"]))


if __name__ == "__main__":
    main()
