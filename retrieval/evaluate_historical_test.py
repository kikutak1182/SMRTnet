"""Score the two established historical CV1 baselines on the same held-out test.

Reuse fold-1 raw test features from evaluate_local_test; never train or select
checkpoints on test scores. Replay saved validation metrics before scoring test.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from retrieval.compare_epochs import evaluate_embeddings, project_features, sha256
from retrieval.cv1_baseline import validation_relevance, write_json
from retrieval.dataset import read_interactions, released_cv_split
from retrieval.local_encoder import FeatureProjection


ROOT = Path(__file__).resolve().parents[1]
CONDITIONS = ("baseline", "catalogue_all_per_positive")
METRICS = ("recall@100", "recall@500", "hit_rate@100", "mrr@500")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-test-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    source_path = ROOT / "data/SMRTnet_data.txt"
    splits = released_cv_split(read_interactions(source_path), fold=1)
    validation_ids, validation_labels = validation_relevance(splits.validation)
    test_ids, test_labels = validation_relevance(splits.test)
    cache_path = ROOT / "retrieval/runs/local_features/fold1/features.npz"
    test_path = args.local_test_dir / "fold1_test_features.npz"
    with np.load(cache_path) as cache, np.load(test_path) as test_cache:
        rna_features = cache["rna"].copy()
        positions = {int(cid): i for i, cid in enumerate(cache["compound_ids"])}
        validation_features = cache["compound"][[positions[cid] for cid in validation_ids]].copy()
        np.testing.assert_array_equal(test_cache["compound_ids"], test_ids)
        test_features = test_cache["compound"].copy()
    rna_ids = [f"rna_{i:06d}" for i in range(len(rna_features))]
    source_sha = sha256(source_path)
    backbone_sha = sha256(ROOT / "results/SMRTnet_model/SMRTnet_cv1.pth")
    split_sha = {name: sha256(ROOT / f"dataset_cv_best/smi_{suffix}1.txt")
                 for name, suffix in (("train", "train"), ("validation", "valid"), ("test", "test"))}
    cache_sha = sha256(cache_path)
    runs = []
    for condition in CONDITIONS:
        for seed in (42, 43, 44):
            path = ROOT / f"retrieval/runs/cv1_search_objectives/{condition}_seed{seed}/checkpoints/projection_best.pt"
            payload = torch.load(path, map_location="cpu", weights_only=False)
            expected = {"backbone_cv_fold": 1, "training_seed": seed,
                        "source_sha256": source_sha, "base_checkpoint_sha256": backbone_sha,
                        "split_sha256": split_sha, "feature_cache_sha256": cache_sha,
                        "feature_policy": "released_runtime_singleton_fixed_random_map_seed42"}
            for key, value in expected.items():
                if payload[key] != value:
                    raise ValueError(f"{path}: incompatible {key}")
            summary = json.loads((path.parent.parent / "summary.json").read_text())
            if payload["epoch"] != summary["best_epoch"]:
                raise ValueError(f"Checkpoint does not match saved validation choice: {path}")
            runs.append(dict(condition=condition, seed=seed, path=path, payload=payload,
                             checkpoint_sha256=sha256(path)))
    # Freeze the historical comparison set and inputs before reading test scores.
    args.output_dir.mkdir(parents=True, exist_ok=False)
    selection = dict(fold=1, conditions=list(CONDITIONS), seeds=[42, 43, 44],
                     selection="Saved validation-selected best checkpoints; no test-based selection",
                     candidates=len(rna_ids), test_compounds=len(test_ids),
                     source_sha256=source_sha, split_sha256=split_sha,
                     backbone_sha256=backbone_sha, raw_feature_cache_sha256=cache_sha,
                     test_feature_sha256=sha256(test_path),
                     evaluator_sha256=sha256(Path(__file__)),
                     checkpoints=[{k: str(v) if isinstance(v, Path) else v
                                   for k, v in run.items() if k != "payload"} for run in runs])
    write_json(args.output_dir / "selection.json", selection)
    results, replays = [], []
    for run in runs:
        payload = run["payload"]
        heads = [FeatureProjection(256, payload["projection_hidden_dim"], payload["projection_dim"]).eval()
                 for _ in range(2)]
        for head, key in zip(heads, ("rna_projection", "compound_projection")):
            head.load_state_dict(payload[key], strict=True)
        rna = project_features(heads[0], rna_features, payload["projection_dim"])
        validation = project_features(heads[1], validation_features, payload["projection_dim"])
        replay, _ = evaluate_embeddings(rna, validation, rna_ids, validation_labels)
        for key, value in payload["validation_metrics"].items():
            np.testing.assert_allclose(replay[key], value, rtol=0, atol=1e-8,
                                       err_msg=f"Validation replay failed: {run['path']} {key}")
        replays.append(dict(condition=run["condition"], seed=run["seed"],
                            status="passed", metrics=replay))
        queries = project_features(heads[1], test_features, payload["projection_dim"])
        metrics, per_query = evaluate_embeddings(rna, queries, rna_ids, test_labels)
        results.append(dict(condition=run["condition"], seed=run["seed"], fold=1,
                            epoch=payload["epoch"], checkpoint_sha256=run["checkpoint_sha256"],
                            validation_recall100=payload["validation_metrics"]["recall@100"], **metrics))
        write_json(args.output_dir / f"{run['condition']}_seed{run['seed']}_queries.json", per_query)
        print(f"{run['condition']} seed={run['seed']} test R100={metrics['recall@100']:.6f}", flush=True)
    frame = pd.DataFrame(results)
    frame.to_csv(args.output_dir / "seed_results.tsv", sep="\t", index=False)
    means = frame.groupby("condition")[list(METRICS)].mean().reset_index()
    means.to_csv(args.output_dir / "summary.tsv", sep="\t", index=False)
    write_json(args.output_dir / "validation_replay.json", dict(status="passed", rows=replays))
    write_json(args.output_dir / "summary.json", dict(status="completed", split="test",
               test_evaluated=True, selection=selection, rows=means.to_dict(orient="records"),
               caveats=["Historical checkpoints exist for fold 1 only; compare against local fold 1",
                        "Released supervised backbone training logs are unavailable"]))


if __name__ == "__main__":
    main()
