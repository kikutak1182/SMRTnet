"""Frozen-CV comparator experiment. Model work must run inside qsub jobs."""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time

import numpy as np

from retrieval.retrieval_validation_audit import catalogue, early_selection

REPO = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = REPO / "retrieval/runs/comparator_cv_20261109"
RNAFOLD = os.environ.get("RNAFOLD") or "RNAfold"
RNAFM_WEIGHTS = REPO.parent / "rna-retrieval/.smartbind-runtime/cache/torch/hub/checkpoints/RNA-FM_pretrained.pth"
SEEDS = (42, 43, 44)
CONDITIONS = {"rnasmol": "public-code_no-augmentation_native-RNAfold",
              "deeprna": "No-Binding-Site_native-frozen-embedding-train-mode"}


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def job_required(gpu=False):
    if not os.environ.get("JOB_ID"):
        raise RuntimeError("Run model/preprocessing work using qsub, not on the login node")
    import torch
    torch.set_num_threads(int(os.environ.get("NSLOTS", "2")))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if gpu and not torch.cuda.is_available():
        raise RuntimeError("A GPU was requested but is unavailable")
    if gpu and torch.cuda.get_device_name() != "NVIDIA RTX 6000 Ada Generation":
        raise RuntimeError("Use the fixed RTX 6000 Ada GPU queue for this comparison")


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def seed_all(seed):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def freeze_protocol(root):
    """Record source/data/code identity without loading any large model."""
    if (root / "protocol.json").exists():
        raise FileExistsError("Experiment protocol already exists; use a new output directory")
    data = catalogue()
    inputs = [REPO / "data/SMRTnet_data.txt"]
    inputs += sorted((REPO / "dataset_cv_best").glob("smi_*.txt"))
    code = [Path(__file__), REPO / "retrieval/comparator_models.py",
            REPO / "retrieval/comparator_gerna.py", REPO / "retrieval/run_comparator.sh",
            REPO / "retrieval/collect_comparators.py", REPO / "retrieval/submit_comparators.py"]
    sources = {}
    for checkout in sorted((root / "sources").iterdir()):
        sources[checkout.name] = dict(
            commit=subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip(),
            files={str(p.relative_to(checkout)): sha(p) for p in checkout.rglob("*.py") if ".git" not in p.parts})
    protocol = dict(created_date="2026-11-09", candidates=len(data["rnas"]),
        unique_sequences=len({s for s, _ in data["rnas"]}), test_queries=sum(len(s["test"]) for s in data["splits"].values()),
        seeds=list(SEEDS), folds=[1, 2, 3, 4, 5], conditions=CONDITIONS,
        gpu="NVIDIA RTX 6000 Ada Generation", gpu_queue="h.q", gpu_memory_requested_per_slot_gib=8,
        selection=dict(metric="validation macro Recall@100", patience=20, min_delta=0, max_epochs=200,
                       ties="earliest", epoch0_excluded=True),
        ranking="all 6129 candidates, score descending, stable ascending RNAID on ties",
        aggregation="query mean, seed mean within fold, equal five-fold mean; no score ensemble",
        rnasmol=dict(optimizer="Adam", learning_rate=5e-5, effective_batch_size=2048,
                     microbatch=128, loss="CrossEntropyLoss", augmentation=False,
                     graph="unchanged public PPR adjacency including documented indexing behavior",
                     padding=500, RNAfold="2.6.4 -d2 --noPS; U->T before folding as upstream"),
        deeprna=dict(optimizer="AdamW", learning_rate=0.001, weight_decay=0.0001,
                     batch_size=32, loss="BCEWithLogitsLoss", binding_site_labels_used=False,
                     pretrained_mode="native train() including frozen Mole-BERT dropout/BN; eval() for scoring",
                     embedding_reset="fresh pretrained weights and buffers for each fold/seed",
                     molebert_adapter="unchanged official GNN_graphpred returns graph and node representations",
                     drop_last=False),
        gerna="optional predicted-structure pilot first; not included without full candidate coverage",
        inputs={str(p): sha(p) for p in inputs}, code={str(p): sha(p) for p in code}, sources=sources,
        limitations=["Existing test has been consulted during prior model development",
            "Unknown pairs are not assumed experimentally negative",
            "Public SMRTnet is a fixed reference; initial supervised training exposure differs",
            "Modern Python/PyTorch/PyG compatibility port, not a claim of native-environment reproduction"])
    if protocol["candidates"] != 6129 or protocol["test_queries"] != 207:
        raise ValueError("Catalogue changed")
    dump(root / "protocol.json", protocol)
    return protocol


def check_protocol(root):
    protocol = json.loads((root / "protocol.json").read_text())
    for path, digest in {**protocol["inputs"], **protocol["code"]}.items():
        if sha(path) != digest:
            raise ValueError(f"Frozen input/code changed: {path}; prepare a new protocol")
    for name, entry in protocol["sources"].items():
        checkout = root / "sources" / name
        for relative, digest in entry["files"].items():
            if sha(checkout / relative) != digest:
                raise ValueError(f"External source changed: {name}/{relative}")
    return protocol


def revise_protocol(root):
    """Archive preflight fixes; never alter a protocol after training begins."""
    if any(root.glob("*/cv*/seed*/history.json")) or any(root.glob("*/cv*/seed*/summary.json")):
        raise RuntimeError("Training has begun; create a separate experiment for code changes")
    path = root / "protocol.json"
    if path.exists():
        archive = root / "protocol_revisions" / f"{sha(path)}.json"
        archive.parent.mkdir(exist_ok=True)
        archive.write_bytes(path.read_bytes())
        path.unlink()
    return freeze_protocol(root)


def metrics(scores, ids, data):
    scores = np.asarray(scores)
    if scores.shape != (len(ids), len(data["rnas"])) or not np.isfinite(scores).all():
        raise ValueError("Nonfinite scores or incomplete candidate coverage")
    order = np.argsort(-scores, axis=1, kind="stable")
    rows = []
    for cid, ranking in zip(ids, order):
        cid = int(cid)
        positive = data["positive"][cid]
        ranks = np.flatnonzero(np.isin(ranking, sorted(positive))) + 1
        if len(ranks) != len(positive):
            raise ValueError("Positive candidate missing")
        row = dict(compound_id=cid, positives=len(positive))
        for k in (10, 100, 500):
            tp = int((ranks <= k).sum())
            row.update({f"tp{k}": tp, f"recall{k}": tp / len(positive),
                        f"precision{k}": tp / k, f"hit{k}": int(tp > 0)})
        row["mrr500"] = 1 / int(ranks[0]) if ranks[0] <= 500 else 0.0
        row["ef100"] = row["recall100"] * len(data["rnas"]) / 100
        rows.append(row)
    keys = [k for k in rows[0] if k not in ("compound_id", "positives")]
    result = {k: float(np.mean([r[k] for r in rows])) for k in keys}
    result["micro_recall100"] = sum(r["tp100"] for r in rows) / sum(r["positives"] for r in rows)
    return result, rows


def prepare(root):
    job_required()
    check_protocol(root)
    rnafold = shutil.which(RNAFOLD)
    if not rnafold:
        raise FileNotFoundError("Set RNAFOLD or add RNAfold to PATH")
    import torch
    from rdkit import Chem
    from torch_geometric.data import Data
    started = time.time()
    data = catalogue()
    sequences = sorted({s for s, _ in data["rnas"]})
    fasta = "".join(f">seq_{i}\n{s.replace('U', 'T')}\n" for i, s in enumerate(sequences))
    result = subprocess.run([rnafold, "-d2", "--noPS"], input=fasta, text=True, capture_output=True, check=True)
    lines = result.stdout.splitlines()
    folded = {}
    for index, line in enumerate(lines):
        if line.startswith(">seq_"):
            sid = int(line[5:])
            structure = lines[index + 2].split()[0]
            if len(structure) != 31 or set(structure) - set(".()"):
                raise ValueError("Invalid predicted RNA structure")
            folded[sequences[sid]] = structure
    if len(folded) != len(sequences):
        raise ValueError("RNAfold silently omitted sequences")
    path = root / "sources/rnasmol_author/rnasmol/preprocessing.py"
    original_argv = sys.argv
    try:
        sys.argv = [str(path), "frozen_cv"]
        native = load_module("comparator_rnasmol_preprocessing", path)
    finally:
        sys.argv = original_argv
    graphs, graph_differences = [], 0
    for smiles in data["compounds"]:
        mol = Chem.MolFromSmiles(smiles)
        features, _, adjacency = native.mol_to_graph(mol)
        graph_differences += int(not np.array_equal(adjacency, Chem.GetAdjacencyMatrix(mol)))
        ppr = native.get_top_k_matrix(native.get_ppr_matrix(adjacency, alpha=0.1), k=5)
        edge_i, edge_j = np.where(ppr > 0)
        graph = Data(x=torch.tensor(np.asarray(features), dtype=torch.float32),
            edge_index=torch.tensor(np.stack([edge_i, edge_j]), dtype=torch.long),
            edge_attr=torch.tensor(ppr[edge_i, edge_j], dtype=torch.float32))
        if graph.x.shape != (mol.GetNumAtoms(), 87) or not torch.isfinite(graph.x).all():
            raise ValueError("Native graph preprocessing failed")
        graphs.append(graph)
    tokens = torch.zeros((len(data["rnas"]), 500), dtype=torch.long)
    for rid, (sequence, _) in enumerate(data["rnas"]):
        folded_sequence = "".join(base.lower() if pair == "." else base.upper()
                                  for base, pair in zip(sequence.replace("U", "T"), folded[sequence]))
        tokens[rid, :31] = torch.tensor(native.seqs2int(folded_sequence))
    ci = {s: i for i, s in enumerate(data["compounds"])}
    ri = {s: i for i, s in enumerate(data["rnas"])}
    pairs = np.array([(ci[s], ri[seq, structure], int(label)) for s, seq, structure, label in data["rows"]], dtype=np.int64)
    feature_dir = root / "features"
    feature_dir.mkdir(exist_ok=True)
    torch.save(dict(graphs=graphs, tokens=tokens, pairs=pairs), feature_dir / "rnasmol.pt")
    dump(feature_dir / "catalogue.json", dict(compounds=data["compounds"], rnas=data["rnas"], splits=data["splits"],
        predicted_structures=folded))
    dump(feature_dir / "verification.json", dict(status="passed", job_id=os.environ["JOB_ID"],
        compounds=len(graphs), candidates=len(tokens), unique_sequences=len(folded), original_pairs=len(pairs),
        source_positive_pairs=int(pairs[:, 2].sum()), source_label0_pairs=int((pairs[:, 2] == 0).sum()),
        no_candidate_dropped=True, native_adjacency_differs_from_rdkit=graph_differences,
        adjacency_policy="Retain public implementation; no unreported repair", feature_sha256=sha(feature_dir / "rnasmol.pt"),
        RNAfold_version=subprocess.check_output([rnafold, "--version"], text=True).strip(),
        RNAfold_binary_sha256=sha(rnafold), elapsed_seconds=time.time() - started))
    print(json.dumps(json.loads((feature_dir / "verification.json").read_text())), flush=True)


def train(root, method, task_id):
    job_required(gpu=True)
    check_protocol(root)
    from retrieval.comparator_models import build_adapter
    import torch
    pilot = json.loads((root / method / "gpu_pilot.json").read_text())
    if pilot["status"] != "passed" or pilot["protocol_sha256"] != sha(root / "protocol.json"):
        raise RuntimeError("Full training requires a successful GPU pilot")
    fold, seed = (task_id - 1) // 3 + 1, SEEDS[(task_id - 1) % 3]
    out = root / method / f"cv{fold}/seed{seed}"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "summary.json").exists():
        print(f"Already complete: {out}")
        return
    if (out / "history.json").exists():
        raise RuntimeError("Partial run exists; use explicit recovery rather than silently restarting")
    seed_all(seed)
    data = catalogue()
    adapter = build_adapter(root, method, "cuda")
    dump(out / "environment.json", dict(gpu=torch.cuda.get_device_name(), host=__import__("socket").gethostname(),
         torch=torch.__version__, cuda=torch.version.cuda, numpy=np.__version__, job_id=os.environ["JOB_ID"]))
    initial = adapter.state_digest()
    history, best = [], -float("inf")
    start = time.time()
    for epoch in range(1, 201):
        tick = time.time()
        loss = adapter.train_epoch(fold, seed, epoch)
        scores, ids = adapter.score(data["splits"][fold]["validation"])
        stats, _ = metrics(scores, ids, data)
        row = dict(epoch=epoch, loss=loss, validation_recall100=stats["recall100"], seconds=time.time() - tick)
        history.append(row)
        if row["validation_recall100"] > best:
            best = row["validation_recall100"]
            adapter.save(out / "best.pt")
        selection = early_selection(history, "validation_recall100")
        dump(out / "history.json", history)
        print(json.dumps(dict(fold=fold, seed=seed, **row)), flush=True)
        if selection["stop_epoch"] - selection["selected_epoch"] >= 20:
            break
    # Reload in the same process, then verify a separately rebuilt model below.
    adapter.load(out / "best.pt")
    val_scores, val_ids = adapter.score(data["splits"][fold]["validation"])
    val_metrics, _ = metrics(val_scores, val_ids, data)
    if not np.isclose(val_metrics["recall100"], selection["validation_recall100"], rtol=0, atol=1e-12):
        raise ValueError("Selected validation metric did not replay")
    test_scores, ids = adapter.score(data["splits"][fold]["test"])
    verification = adapter.verify_reload(out / "best.pt", ids[:2], test_scores[:2])
    test_metrics, queries = metrics(test_scores, ids, data)
    np.savez_compressed(out / "test_scores.npz", scores=test_scores, compound_ids=np.asarray(ids),
                        rna_ids=np.arange(6129), method=method, condition=CONDITIONS[method], fold=fold, seed=seed)
    np.savez_compressed(out / "validation_scores.npz", scores=val_scores, compound_ids=np.asarray(val_ids), rna_ids=np.arange(6129))
    dump(out / "query_metrics.json", queries)
    dump(out / "summary.json", dict(status="passed", method=method, condition=CONDITIONS[method], fold=fold, seed=seed,
        job_id=os.environ["JOB_ID"], selection=selection, test=test_metrics,
        verification=verification, initial_state_sha256=initial, elapsed_seconds=time.time() - start,
        test_scores_sha256=sha(out / "test_scores.npz"), checkpoint_sha256=sha(out / "best.pt")))


def pilot(root, method, device):
    job_required(gpu=device == "cuda")
    check_protocol(root)
    from retrieval.comparator_models import build_adapter
    import torch
    start = time.time()
    seed_all(42)
    adapter = build_adapter(root, method, device)
    result = adapter.pilot()
    if device == "cuda":
        # Measure one real native-loss training epoch and full validation before
        # reserving resources for 15 long runs. No test scores are consulted.
        del adapter
        torch.cuda.empty_cache()
        seed_all(42)
        adapter = build_adapter(root, method, device)
        tick = time.time()
        train_loss = adapter.train_epoch(1, 42, 1)
        trained = time.time()
        data = catalogue()
        scores, ids = adapter.score(data["splits"][1]["validation"])
        stats, _ = metrics(scores, ids, data)
        result.update(one_epoch_training_loss=train_loss, one_epoch_validation=stats,
            train_epoch_seconds=trained - tick, full_validation_seconds=time.time() - trained,
            epoch_seconds=time.time() - tick)
    result.update(status="passed", method=method, condition=CONDITIONS[method], job_id=os.environ["JOB_ID"],
                  device=device, elapsed_seconds=time.time() - start, test_used=False,
                  protocol_sha256=sha(root / "protocol.json"),
                  torch_version=torch.__version__, peak_rss_kib=__import__("resource").getrusage(__import__("resource").RUSAGE_SELF).ru_maxrss)
    if device == "cuda":
        result.update(gpu=torch.cuda.get_device_name(), max_gpu_memory_bytes=torch.cuda.max_memory_allocated())
    dump(root / method / ("gpu_pilot.json" if device == "cuda" else "cpu_pilot.json"), result)
    print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["plan", "revise", "prepare", "pilot", "train"])
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--method", choices=list(CONDITIONS))
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    task_env = os.environ.get("SGE_TASK_ID", "1")
    parser.add_argument("--task-id", type=int, default=int(task_env) if task_env.isdigit() else 1)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.mode == "plan":
        freeze_protocol(root)
    elif args.mode == "revise":
        revise_protocol(root)
    elif args.mode == "prepare":
        prepare(root)
    elif args.mode == "pilot":
        pilot(root, args.method, args.device)
    elif args.mode == "train":
        if not 1 <= args.task_id <= 15:
            parser.error("task-id must be in 1..15")
        train(root, args.method, args.task_id)


if __name__ == "__main__":
    main()
