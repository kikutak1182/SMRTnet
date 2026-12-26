"""Train the original cold-RNA w100 control with the grouped20 split on a scheduled GPU."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np

from retrieval.bidirectional_cv import DEFAULT, EPOCHS, PATIENCE, run_one, save_json
from retrieval.bidirectional_report import checked_scores
from retrieval.multiview_split import K, grouped_splits
from retrieval.retrieval_validation_audit import ROOT, SEEDS, catalogue, read_json, sha


def run(root, fold):
    import torch
    from retrieval.local_graph import DenseGraphs

    if not os.environ.get("JOB_ID") or not torch.cuda.is_available():
        raise RuntimeError("Submit with an SGE GPU allocation")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    original = read_json(DEFAULT / "protocol.json")
    inputs = {name: digest for name, digest in original["training_files"].items()
              if name.startswith(("retrieval/", "data/"))}
    for name in ("graphs.pt", "cold_rna.npz"):
        inputs[str((DEFAULT / name).relative_to(ROOT))] = original["assets"][name]
    for name, digest in inputs.items():
        if sha(ROOT / name) != digest:
            raise ValueError(f"Original control input changed: {name}")
    for module in ("multiview_control", "multiview_split", "bidirectional_report"):
        name = f"retrieval/{module}.py"
        inputs[name] = sha(ROOT / name)

    data = catalogue()
    split = grouped_splits(data["rnas"])[fold]
    if sorted(sum(split.values(), [])) != list(range(len(data["rnas"]))):
        raise ValueError("Invalid RNA coverage")
    words = []
    for ids in split.values():
        sequences = (data["rnas"][j][0] for j in ids)
        words.append({s[i:i + K] for s in sequences for i in range(len(s) - K + 1)})
    if sum(map(len, words)) != len(set.union(*words)):
        raise ValueError("RNA word overlap")

    # run_one uses the shape of the matrix for test prediction. Never pass it test labels.
    truth = np.zeros((len(data["compounds"]), len(data["rnas"])), dtype=bool)
    available = set(split["train"] + split["validation"])
    for cid, positives in data["positive"].items():
        truth[cid, sorted(available & positives)] = True
    graph = DenseGraphs(**torch.load(DEFAULT / "graphs.pt", map_location="cpu",
                                     weights_only=True)).to("cuda")
    with np.load(DEFAULT / "cold_rna.npz") as z:
        rna = torch.from_numpy(z["rna"]).cuda()
        compounds = torch.from_numpy(z["compound"]).cuda()

    directory = root / "control" / f"fold{fold}"
    directory.mkdir(parents=True, exist_ok=True)
    manifest = directory / "protocol.json"
    settings = dict(protocol="grouped20", split=split, fold=fold, seeds=list(SEEDS),
                    reverse_percent=100, inputs=inputs, max_epochs=EPOCHS, patience=PATIENCE,
                    selection=original["selection"], original_sha256=sha(DEFAULT / "protocol.json"))
    if manifest.exists():
        if read_json(manifest) != settings:
            raise ValueError("Incompatible control run, use a new output directory")
    else:
        save_json(manifest, settings)
    version = sha(manifest)
    runs, predictions = [], []
    for seed in SEEDS:
        sub = directory / f"seed{seed}"
        identity = dict(protocol="cold_rna", split_name="grouped20", fold=fold, seed=seed,
                        reverse_percent=100, protocol_sha256=version)
        if not (sub / "summary.json").exists():
            run_one(sub, identity, rna, compounds, graph, split, truth, pilot=False)
        meta, scores = checked_scores(sub, np.arange(len(compounds)), split["test"],
                                      identity, truth[:, split["train"]])
        predictions.append(scores)
        runs.append(meta)
    output = root / f"control{fold}.npz"
    np.savez(output, test_ids=split["test"], test_w100=np.mean(predictions, axis=0))
    save_json(output.with_suffix(".json"), dict(
        **settings, protocol_sha256=version, job_id=os.environ["JOB_ID"], runs=runs,
        scores_sha256=sha(output), shared_kmers=0, aggregation="arithmetic mean of scores"))
    print(f"Verified {len(runs)} training histories and saved {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--fold", type=int, required=True, choices=range(1, 6))
    args = parser.parse_args()
    run(args.root, args.fold)
