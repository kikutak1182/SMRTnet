"""Independently audit saved rankings against the original, unchanged labels.

This module deliberately does not import a model or use stored recall values to
calculate Top-100 precision. Unlabelled candidates remain unlabelled.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OTHER = ROOT.parent / "rna-retrieval"
OLD = OTHER / "artifacts/smrtnet_cv5_200_constant_20261015"
SMART = OTHER / "artifacts/smartbind_cv5_200_constant_20261015"
LOCAL = ROOT / "retrieval/runs/local_cv200_20261025"
SEEDS = (42, 43, 44)


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        return
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def catalogue():
    with (ROOT / "data/SMRTnet_data.txt").open() as stream:
        rows = list(csv.reader(stream, delimiter="\t"))
    compounds = sorted({r[0] for r in rows})
    rnas = sorted({(r[1], r[2]) for r in rows})
    ci, ri = {v: i for i, v in enumerate(compounds)}, {v: i for i, v in enumerate(rnas)}
    positive, label0 = {}, {}
    for smi, seq, struct, label in rows:
        target = positive if label == "1" else label0
        target.setdefault(ci[smi], set()).add(ri[seq, struct])
    if len(rows) != len({tuple(r[:3]) for r in rows}):
        raise ValueError("Duplicate source input pairs")
    for cid in positive:
        if positive[cid] & label0.get(cid, set()):
            raise ValueError("Contradictory source labels")
    splits = {}
    test_seen = set()
    split_summary = []
    for fold in range(1, 6):
        current = {}
        for name, suffix in (("train", "train"), ("validation", "valid"), ("test", "test")):
            values = (ROOT / f"dataset_cv_best/smi_{suffix}{fold}.txt").read_text().splitlines()
            if len(values) != len(set(values)):
                raise ValueError("Duplicate split compounds")
            current[name] = sorted(ci[v] for v in values)
        for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
            if set(current[a]) & set(current[b]):
                raise ValueError("Compound leakage within fold")
        if set.union(*(set(v) for v in current.values())) != set(range(len(compounds))):
            raise ValueError("Incomplete split")
        if test_seen & set(current["test"]):
            raise ValueError("Test queries overlap across folds")
        test_seen.update(current["test"])
        splits[fold] = current
        train_rnas = {ri[r[1], r[2]] for r in rows if ci[r[0]] in current["train"]}
        test_rnas = {ri[r[1], r[2]] for r in rows if ci[r[0]] in current["test"]}
        split_summary.append(dict(fold=fold, **{f"{k}_compounds": len(v) for k, v in current.items()},
                                  test_rna_inputs=len(test_rnas), test_rna_inputs_seen_in_train=len(test_rnas & train_rnas)))
    return dict(rows=rows, compounds=compounds, rnas=rnas, positive=positive, label0=label0,
                splits=splits, split_summary=split_summary)


def early_selection(rows, metric, patience=20, min_delta=0.0):
    """Consume validation history in order; never inspect the later suffix.

    Ties do not reset patience; epoch zero is excluded from model selection.
    The first training epoch establishes the initial best value.
    """
    if patience < 1 or min_delta < 0:
        raise ValueError("Invalid early-stopping settings")
    best = None
    last_epoch = 0
    for row in rows:
        epoch = int(row["epoch"])
        if epoch == 0:
            continue
        if epoch != last_epoch + 1 or not np.isfinite(row[metric]):
            raise ValueError("Noncontiguous or nonfinite validation history")
        last_epoch = epoch
        if best is None or row[metric] > best[metric] + min_delta:
            best = row
        if epoch - best["epoch"] >= patience:
            break
    if best is None:
        raise ValueError("No trained epoch")
    return dict(selected_epoch=int(best["epoch"]), stop_epoch=last_epoch,
                validation_recall100=float(best[metric]), patience=patience, min_delta=min_delta)


def score_rows(scores, ids, data, model, fold, seed, policy):
    scores = np.asarray(scores)
    if scores.shape != (len(ids), len(data["rnas"])) or not np.isfinite(scores).all():
        raise ValueError("Invalid score matrix")
    ranking = np.argsort(-scores, axis=1, kind="stable")
    output = []
    for cid, order in zip(ids, ranking):
        cid = int(cid)
        truth = data["positive"][cid]
        ranks = np.flatnonzero(np.isin(order, list(truth))) + 1
        output.append(query_row(cid, order[:100].tolist(), truth, data["label0"].get(cid, set()),
                                len(data["rnas"]), model, fold, seed, policy,
                                recall500=float(np.sum(ranks <= 500) / len(truth)),
                                mrr500=1.0 / int(ranks[0]) if ranks[0] <= 500 else 0.0))
    return output


def query_row(cid, top100, truth, zeros, num_candidates, model, fold, seed, policy, recall500, mrr500):
    if len(top100) != 100 or len(set(top100)) != 100 or not set(top100) <= set(range(num_candidates)):
        raise ValueError("Top-100 must contain 100 distinct catalogue candidates")
    tp = len(set(top100) & truth)
    zero_count = len(set(top100) & zeros)
    return dict(model=model, policy=policy, fold=fold, seed=seed, compound_id=cid,
                num_positives=len(truth), positives_in_top100=tp, precision100=tp / 100,
                recall100=tp / len(truth), recall500=recall500, hit100=int(tp > 0), mrr500=mrr500,
                source_label0_in_top100=zero_count, unlabelled_in_top100=100 - tp - zero_count,
                random_expected_recall100=100 / num_candidates,
                random_expected_positives100=100 * len(truth) / num_candidates)


def compound_number(value):
    return int(str(value).removeprefix("compound_"))


def local_scores(checkpoint_path, rna_path, test_path):
    """Use the selected RNA vectors and exact singleton compound head path."""
    import torch
    from torch import nn
    head = nn.Sequential(nn.Linear(256, 256), nn.GELU(), nn.Dropout(.1),
                         nn.Linear(256, 128), nn.LayerNorm(128)).eval()
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    head.load_state_dict({k.removeprefix("compound_projection.layers."): v
                          for k, v in payload["state_dict"].items() if k.startswith("compound_projection.layers.")})
    with np.load(test_path) as cache:
        features, ids = torch.from_numpy(cache["compound"]), cache["compound_ids"].tolist()
    with np.load(rna_path) as cache:
        rna = cache["rna"].copy()
    with torch.inference_mode():
        compound = torch.cat([torch.nn.functional.normalize(head(row[None]), dim=-1) for row in features]).numpy()
    return compound @ rna.T, ids


def local_saved_rows(path, data, model, fold, seed, policy, score_metrics):
    saved = read_json(path)
    if [compound_number(row["compound_id"]) for row in saved] != data["splits"][fold]["test"]:
        raise ValueError("Local query IDs differ from source split")
    rows = []
    for q, calculated in zip(saved, score_metrics):
        cid = compound_number(q["compound_id"])
        truth = data["positive"][cid]
        if q["num_known_positives"] != len(truth):
            raise ValueError("Local relevance denominator differs from source")
        top = [int(item["rna_id"][4:]) for item in q["top100"]]
        first = q["first_positive_rank_within500"]
        row = query_row(cid, top, truth, data["label0"].get(cid, set()), len(data["rnas"]),
                        model, fold, seed, policy, calculated["recall500"], 1.0 / first if first else 0.0)
        if not np.isclose(row["recall100"], q["recall@100"], atol=1e-12, rtol=0):
            raise ValueError("Saved recall does not match independently counted positives")
        if row["positives_in_top100"] != q["positives_in_top100"]:
            raise ValueError("Saved positive count differs")
        for key in ("recall100", "mrr500"):
            if not np.isclose(row[key], calculated[key], atol=1e-12, rtol=0):
                raise ValueError("Replayed local scores differ from original saved ranks")
        rows.append(row)
    return rows


METRICS = ("recall100", "recall500", "precision100", "positives_in_top100", "hit100", "mrr500",
           "source_label0_in_top100", "unlabelled_in_top100")


def aggregate(rows):
    models = sorted({(r["model"], r["policy"]) for r in rows})
    summary, per_run = [], []
    for model, policy in models:
        chosen = [r for r in rows if (r["model"], r["policy"]) == (model, policy)]
        fold_values = []
        for fold in range(1, 6):
            fold_rows = [r for r in chosen if r["fold"] == fold]
            if not fold_rows:
                raise ValueError("Cannot aggregate incomplete five-fold results")
            seed_values = []
            for seed in sorted({r["seed"] for r in fold_rows}):
                selected = [r for r in fold_rows if r["seed"] == seed]
                val = {k: float(np.mean([r[k] for r in selected])) for k in METRICS}
                per_run.append(dict(model=model, policy=policy, fold=fold, seed=seed, queries=len(selected), **val))
                seed_values.append(val)
            fold_values.append({k: float(np.mean([v[k] for v in seed_values])) for k in METRICS})
        num_seeds = len({r["seed"] for r in chosen})
        # Seed repetitions are averaged, never counted as independent queries.
        pooled_tp = sum(r["positives_in_top100"] for r in chosen) / num_seeds
        pooled_p = sum(r["num_positives"] for r in chosen) / num_seeds
        summary.append(dict(model=model, policy=policy,
            **{k: float(np.mean([v[k] for v in fold_values])) for k in METRICS},
            num_queries=len(chosen) // num_seeds, seeds=num_seeds,
            pooled_positive_count100=pooled_tp, pooled_total_positives=pooled_p,
            pooled_precision100=pooled_tp / (100 * len(chosen) / num_seeds),
            micro_recall100=pooled_tp / pooled_p,
            pooled_macro_recall100=float(np.mean([r["recall100"] for r in chosen]))))
    return summary, per_run


def baseline(output):
    data = catalogue()
    rows, files = [], {}
    for fold in range(1, 6):
        for model, seeds, pattern in (
            ("SMRTnet_public", (0,), OLD / f"cv{fold}/original_smrtnet/test.npz"),
            ("SMARTBind_retrained", SEEDS, SMART / f"cv{fold}/seed{{seed}}/test.npz"),
            ("Proposed_legacy", SEEDS, OLD / f"cv{fold}/seed{{seed}}/test.npz"),
        ):
            for seed in seeds:
                path = Path(str(pattern).format(seed=seed))
                files[str(path)] = sha(path)
                with np.load(path, allow_pickle=False) as cache:
                    ids = cache["compound_ids"].tolist()
                    if ids != data["splits"][fold]["test"] or cache["rna_ids"].tolist() != [f"rna_{i:06d}" for i in range(len(data["rnas"]))]:
                        raise ValueError("Saved score IDs differ from original catalogue/split")
                    calculated = score_rows(cache["scores"], ids, data, model, fold, seed, "best_within200")
                saved = read_json(path.with_suffix(".json"))
                for row, old_row in zip(calculated, saved["queries"]):
                    if row["compound_id"] != old_row["compound_id"] or not np.isclose(row["recall100"], old_row["recall@100"], atol=1e-12, rtol=0):
                        raise ValueError("Recalculated score metrics differ from saved results")
                rows.extend(calculated)
        for condition, name in (("A", "Proposed_matched_A"), ("C", "Proposed_local_C")):
            for seed in SEEDS:
                path = LOCAL / f"report/fold{fold}_{condition}_seed{seed}_test_queries.json"
                files[str(path)] = sha(path)
                run = LOCAL / f"fold{fold}/{condition}_seed{seed}"
                checkpoint, vectors = run / "best.pt", run / "embeddings.npz"
                test_features = ROOT / f"retrieval/runs/local_cv/test/fold{fold}_test_features.npz"
                for item in (checkpoint, vectors, test_features):
                    files[str(item)] = sha(item)
                scores, ids = local_scores(checkpoint, vectors, test_features)
                calculated = score_rows(scores, ids, data, name, fold, seed, "best_within200")
                rows.extend(local_saved_rows(path, data, name, fold, seed, "best_within200", calculated))
        train_counts = np.zeros(len(data["rnas"]), dtype=np.float64)
        for cid in data["splits"][fold]["train"]:
            train_counts[list(data["positive"][cid])] += 1
        ids = data["splits"][fold]["test"]
        rows.extend(score_rows(np.repeat(train_counts[None], len(ids), axis=0), ids, data,
                               "Train_RNA_popularity", fold, 0, "train_only"))
    summary, runs = aggregate(rows)
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / "query_metrics.csv", rows)
    write_csv(output / "summary.csv", summary)
    write_csv(output / "seed_metrics.csv", runs)
    write_json(output / "verification.json", dict(status="passed", source_sha256=sha(ROOT / "data/SMRTnet_data.txt"),
        checked_prediction_files=files, source_pairs=len(data["rows"]), candidates=len(data["rnas"]),
        unique_sequences=len({r[0] for r in data["rnas"]}), split_summary=data["split_summary"],
        test_compounds=sum(len(v["test"]) for v in data["splits"].values()),
        random_expected_recall100=100 / len(data["rnas"]),
        aggregation="mean of seed metrics within fold, then equal mean of 5 folds; pooled metrics separately labelled",
        unknown_policy="unlabelled candidates are not experimentally confirmed negatives"))
    write_json(output / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    baseline(parser.parse_args().output)
