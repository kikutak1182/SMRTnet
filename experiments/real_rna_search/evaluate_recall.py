"""Refit Model C on the full SMRTnet source and replay its public test queries."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from itertools import islice
import os
from pathlib import Path
import subprocess

import numpy as np

from retrieval.external_benchmark import REPO, dump, read_json, read_tsv, require_job, sha
from retrieval.retrieval_validation_audit import catalogue, write_csv
from retrieval.rna_scale_data import DEFAULT as SCALE


KS = (100, 500, 1000, 5000, 10000)
SEED = 42
EXTERNAL = REPO / "retrieval/runs/external_benchmark_20261117_r2"
REFERENCE = EXTERNAL / f"model_c/seed{SEED}/final.pt"
SOURCE = REPO / "data/SMRTnet_data.txt"
SPLITS = REPO / "dataset_cv_best"
WINDOWS = SCALE / "data/windows.tsv"
GRAPHS = REPO / "retrieval/runs/local_structure_audit/graphs.pt"
SCRIPT = REPO / "scripts/hpc/run_real_rna_recall.sh"


def test_queries(data):
    """Verify the released test files against the catalogue used by prior rankings."""
    rows_by_compound = defaultdict(set)
    for row in data["rows"]:
        rows_by_compound[row[0]].add(tuple(row))
    queries = []
    for fold, split in data["splits"].items():
        ids = split["test"]
        expected = set().union(*(rows_by_compound[data["compounds"][cid]] for cid in ids))
        released = [tuple(row) for row in read_tsv(SPLITS / f"test_CV{fold}.txt")]
        if len(released) != len(expected) or set(released) != expected:
            raise ValueError(f"Released CV{fold} test rows do not match the source labels")
        for cid in ids:
            if not data["positive"].get(cid):
                raise ValueError(f"CV{fold} compound {cid} has no known positives")
            queries.append((fold, cid))
    return queries


def plan(root):
    prior = read_json(EXTERNAL / "protocol.json")
    scale = read_json(SCALE / "protocol.json")
    if sha(SOURCE) != prior["inputs"][str(SOURCE)]:
        raise ValueError("The full-source training data have changed")
    epochs = prior["budgets"]["model_c"]["epochs"]
    if (scale["model"]["seed"], scale["model"]["epochs"]) != (SEED, epochs):
        raise ValueError("Real-RNA reference and full-source training budgets differ")
    data = catalogue()
    queries = test_queries(data)
    files = [
        SOURCE, WINDOWS, SCALE / "data/inventory.json", SCALE / "protocol.json",
        SCALE / "embeddings.json", SCALE / "pilot.json", EXTERNAL / "protocol.json",
        REFERENCE, REFERENCE.with_name("training.json"), GRAPHS, Path(__file__), SCRIPT,
        REPO / "retrieval/runs/local_features/fold1/features.npz",
        REPO / "retrieval/runs/local_features/fold1/manifest.json",
        REPO / "retrieval/runs/local_cv/test/fold1_test_features.npz",
        REPO / "results/SMRTnet_model/SMRTnet_cv1.pth",
        *(REPO / "retrieval" / name for name in (
            "external_benchmark.py", "external_benchmark_models.py", "local_encoder.py",
            "local_graph.py", "losses.py", "retrieval_validation_audit.py",
        )),
        *(SPLITS / f"smi_{part}{fold}.txt" for fold in data["splits"]
          for part in ("train", "valid", "test")),
        *(SPLITS / f"test_CV{fold}.txt" for fold in data["splits"]),
    ]
    (root / "logs").mkdir(parents=True)
    dump(root / "protocol.json", {
        "code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
        "model": "Model C heads and local RNA graph branch; frozen public SMRTnet CV1 backbone",
        "seed": SEED, "budgets": {"model_c": prior["budgets"]["model_c"]},
        "training_rows": len(data["rows"]), "training_compounds": len(data["compounds"]),
        "test_pairs_seen_during_training": True,
        "background_rnas": scale["target_unique_windows"],
        "query_count": len(queries),
        "known_positive_pairs": sum(len(data["positive"][cid]) for _, cid in queries),
        "rna_identity": "exact (sequence, structure); preserve RNAcentral order and append missing positives in source catalogue order",
        "ranking": "all candidates, descending float32 inner product, stable catalogue order for score ties",
        "recall_k": KS,
        "aggregation": "mean within each fold; equal-fold mean and pooled query mean",
        "files": {str(p): sha(p) for p in files},
    })


def read_background(protocol):
    inventory = read_json(SCALE / "data/inventory.json")
    manifest = read_json(SCALE / "embeddings.json")
    digest = protocol["files"][str(WINDOWS)]
    if (inventory["status"] != "passed" or manifest["status"] != "passed"
            or inventory["files"][str(WINDOWS)] != digest or manifest["catalogue_sha256"] != digest
            or manifest["protocol_sha256"] != protocol["files"][str(SCALE / "protocol.json")]
            or manifest["shape"] != [protocol["background_rnas"], 128]):
        raise ValueError("RNAcentral catalogue and vector manifest disagree")
    with WINDOWS.open(newline="") as stream:
        for i, row in enumerate(csv.DictReader(stream, delimiter="\t")):
            if row["window_id"] != f"rna_{i:07d}":
                raise ValueError("RNAcentral catalogue is out of order")
            yield row["sequence"], row["structure"]


def positive_catalogue(background, background_count, rnas, positive_ids):
    """Map each known RNA to a candidate index, and list missing RNAs to append."""
    by_input = {rnas[rid]: rid for rid in positive_ids}
    matched = {}
    count = 0
    for idx, pair in enumerate(background):
        count += 1
        if pair in by_input:
            rid = by_input[pair]
            if rid in matched:
                raise ValueError("Duplicate background RNA for a known positive")
            matched[rid] = idx
    if count != background_count:
        raise ValueError(f"Expected {background_count} RNAcentral windows, got {count}")
    appended = sorted(positive_ids - matched.keys())
    matched.update({rid: count + i for i, rid in enumerate(appended)})
    return matched, appended


def reproject_background(root, protocol, model):
    """Project the archived 256D SMRTnet features through the new RNA head."""
    import torch
    from retrieval.local_graph import DenseGraphs, build_graph

    chunks = SCALE / "chunks"
    path = root / "background_embeddings.npy"
    temp = root / "background_embeddings.tmp.npy"
    count = protocol["background_rnas"]
    values = np.lib.format.open_memmap(temp, mode="w+", dtype=np.float32, shape=(count, 128))
    source_digest = protocol["files"][str(SCALE / "protocol.json")]
    rows = read_background(protocol)
    start = 0
    with torch.inference_mode():
        for task in range(1, (count + 49999) // 50000 + 1):
            meta = read_json(chunks / f"chunk{task:02d}.json")
            raw_path = chunks / f"raw{task:02d}.npy"
            end = min(start + 50000, count)
            if (meta["status"] != "passed" or meta["protocol_sha256"] != source_digest
                    or (meta["start"], meta["stop"]) != (start, end)
                    or meta["files"][str(raw_path)] != sha(raw_path)):
                raise ValueError(f"Archived backbone chunk {task} failed verification")
            raw = np.load(raw_path, mmap_mode="r")
            if raw.shape != (end - start, 256) or raw.dtype != np.float32:
                raise ValueError(f"Wrong backbone feature shape or dtype in chunk {task}")
            for offset in range(0, len(raw), 64):
                features = raw[offset:offset + 64].copy()
                graphs = [build_graph(seq, struct) for seq, struct in islice(rows, len(features))]
                dense = DenseGraphs.from_graphs(graphs).to("cuda")
                values[start + offset:start + offset + len(features)] = model.encode_rna(
                    torch.from_numpy(features).cuda(), dense
                ).cpu().numpy()
            start = end
            print(f"Reprojected {start:,}/{count:,} RNAcentral windows", flush=True)
    values.flush()
    del values
    temp.replace(path)
    return path


def embed(root, protocol, reference, data, query_ids, appended):
    import torch
    from retrieval.external_benchmark_models import training_features
    from retrieval.local_encoder import LocalBiEncoder
    from retrieval.local_graph import DenseGraphs

    checkpoint = root / f"model_c/seed{SEED}/final.pt"
    model = LocalBiEncoder(seed=SEED, condition="C").cuda().eval()
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)["state"]
    model.load_state_dict(state, strict=True)
    cached_state = torch.load(REFERENCE, map_location="cpu", weights_only=True)["state"]
    if state.keys() == cached_state.keys() and all(torch.equal(state[k], cached_state[k]) for k in state):
        path = SCALE / "embeddings.npy"
        if sha(path) != reference["sha256"]:
            raise ValueError("Cached RNAcentral embeddings changed")
        print("Refit exactly matches the previous checkpoint; reusing projected catalogue", flush=True)
    else:
        print("Refit weights differ; reprojecting archived RNAcentral backbone features", flush=True)
        path = reproject_background(root, protocol, model)
    _, raw_rna, raw_compound = training_features()
    graphs = torch.load(GRAPHS, map_location="cpu", weights_only=False)["graphs"]
    if [(int(g.rna_id), g.sequence, g.structure) for g in graphs] != [
        (rid, *pair) for rid, pair in enumerate(data["rnas"])
    ]:
        raise ValueError("SMRTnet graph identities do not match the source catalogue")
    extra = []
    with torch.inference_mode():
        queries = torch.cat([model.encode_compound(raw_compound[cid:cid + 1]) for cid in query_ids])
        for start in range(0, len(appended), 64):
            ids = appended[start:start + 64]
            dense = DenseGraphs.from_graphs([graphs[rid] for rid in ids]).to("cuda")
            extra.append(model.encode_rna(raw_rna[ids], dense).cpu().numpy())
    rna = np.load(path, mmap_mode="r")
    if list(rna.shape) != reference["shape"] or rna.dtype != np.float32:
        raise ValueError("Invalid RNAcentral embeddings")
    return queries.cpu().numpy(), np.concatenate([rna, *extra]), path


def exact_recall(query_vectors, candidates, queries, positive, mapping):
    per_query, per_positive = [], []
    for start in range(0, len(queries), 8):
        scores = query_vectors[start:start + 8] @ candidates.T
        if not np.isfinite(scores).all():
            raise ValueError("Nonfinite ranking scores")
        orders = np.argsort(-scores, axis=1, kind="stable")
        inv = np.empty(candidates.shape[0], dtype=np.int64)
        rank = np.arange(1, len(inv) + 1)
        for (fold, cid), order in zip(queries[start:start + 8], orders, strict=True):
            inv[order] = rank
            ids = sorted(positive[cid])
            mapped = [mapping[rid] for rid in ids]
            ranks = inv[mapped]
            row = dict(fold=fold, compound_id=cid, known_positives=len(ids))
            for k in KS:
                row[f"recall@{k}"] = float(np.mean(ranks <= k))
            per_query.append(row)
            per_positive.extend(
                dict(fold=fold, compound_id=cid, source_rna_id=rid, candidate_index=index, rank=int(r))
                for rid, index, r in zip(ids, mapped, ranks, strict=True)
            )
    return per_query, per_positive


def means(rows):
    return {f"recall@{k}": float(np.mean([row[f"recall@{k}"] for row in rows])) for k in KS}


def run(root):
    import torch
    from retrieval.external_benchmark_models import pilot, worker

    require_job(gpu=True)
    protocol = read_json(root / "protocol.json")
    for path, digest in protocol["files"].items():
        if sha(path) != digest:
            raise ValueError(f"Input changed after planning: {path}")
    data = catalogue()
    queries = test_queries(data)
    ids = {rid for _, cid in queries for rid in data["positive"][cid]}
    mapping, appended = positive_catalogue(
        read_background(protocol), protocol["background_rnas"], data["rnas"], ids
    )
    reference = read_json(SCALE / "embeddings.json")
    previous = read_json(REFERENCE.with_name("training.json"))
    if (previous["status"] != "passed" or previous["full_source_rows"] != protocol["training_rows"]
            or previous["checkpoint_sha256"] != protocol["files"][str(REFERENCE)]
            or previous["checkpoint_sha256"] != read_json(SCALE / "pilot.json")["checkpoint_sha256"]
            or previous["checkpoint_sha256"] != read_json(SCALE / "protocol.json")["model"]["checkpoint_sha256"]):
        raise ValueError("The previous embeddings do not match the audited full-data model")
    print(f"Ranking {protocol['background_rnas']:,} background + {len(appended):,} inserted RNA windows", flush=True)
    if not (root / "model_c/pilot.json").exists():
        pilot(root, "model_c", 1, protocol)
    training_path = root / f"model_c/seed{SEED}/training.json"
    if not training_path.exists():
        worker(root, "model_c", 1, protocol)
    training = read_json(training_path)
    if (training["status"] != "passed" or training["protocol_sha256"] != sha(root / "protocol.json")
            or training["checkpoint_sha256"] != sha(training_path.with_name("final.pt"))):
        raise ValueError("Refit checkpoint failed verification")
    q, candidates, background_path = embed(root, protocol, reference, data, [cid for _, cid in queries], appended)
    per_query, ranks = exact_recall(q, candidates, queries, data["positive"], mapping)
    folds = []
    for fold in data["splits"]:
        rows = [r for r in per_query if r["fold"] == fold]
        folds.append(dict(aggregation=f"fold{fold}", queries=len(rows),
                          known_positive_pairs=sum(r["known_positives"] for r in rows), **means(rows)))
    common = dict(queries=len(queries), known_positive_pairs=len(ranks))
    summary = [dict(aggregation="equal_fold_mean", **common, **means(folds)),
               dict(aggregation="all_query_mean", **common, **means(per_query)), *folds]
    write_csv(root / "per_query.csv", per_query)
    write_csv(root / "positive_ranks.csv", ranks)
    write_csv(root / "summary.csv", summary)
    dump(root / "summary.json", dict(
        status="complete", job_id=os.environ["JOB_ID"], gpu=torch.cuda.get_device_name(),
        torch=torch.__version__, numpy=np.__version__, candidates=len(candidates),
        background_candidates=protocol["background_rnas"], known_positive_rnas=len(ids),
        appended_positive_rnas=len(appended), positives_already_in_background=len(ids) - len(appended),
        test_pairs_seen_during_training=True, training=training,
        reused_projected_background=background_path == SCALE / "embeddings.npy",
        protocol_sha256=sha(root / "protocol.json"), metrics=summary,
        files={name: sha(root / name) for name in ("per_query.csv", "positive_ranks.csv", "summary.csv")},
    ))
    print((root / "summary.csv").read_text(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "run"))
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    (plan if args.stage == "plan" else run)(args.root.resolve())


if __name__ == "__main__":
    main()
