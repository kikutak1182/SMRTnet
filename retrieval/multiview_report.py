"""Re-score the fixed multiview CV outputs on complete, ID-ordered candidate lists."""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles

from retrieval.bidirectional_cv import DEFAULT, save_json
from retrieval.bidirectional_diagnostics import permutation_control
from retrieval.bidirectional_report import measure, rank_metrics, summarize
from retrieval.multiview_cv import folds, input_hashes, label_matrix
from retrieval.retrieval_validation_audit import ROOT, SEEDS, catalogue, read_json, sha, write_csv

PREVIOUS = ROOT / "results/bidirectional_20261215"
PRIMARY = ("compound_recall100", "rna_recall5")
METRICS = (*PRIMARY, "compound_precision100", "compound_micro_recall100", "compound_hit100",
           "compound_recall10", "compound_recall500", "compound_mrr", "rna_precision5",
           "rna_micro_recall5", "rna_hit1", "rna_recall10", "rna_mrr", "labelled_auroc", "labelled_ap")


def standardize(a, axis):
    return (a - a.mean(axis, keepdims=True)) / np.maximum(a.std(axis, keepdims=True), 1e-8)


def candidates(scores):
    """Fixed before scoring test labels. The two public hybrids have different purposes."""
    raw = (scores["boost"] + scores["extended"]) / 2
    result = dict(scores, multiview=raw)
    if "c200" in scores:
        forward = (scores["c200"] + scores["concat"]) / 2
        result["hybrid_forward"] = .75 * standardize(raw, 1) + .25 * standardize(forward, 1)
        result["hybrid_reverse"] = .5 * standardize(raw, 0) + .5 * standardize(scores["w75"], 0)
    return result


def read_scores(path, part, ids, shape):
    prefix = part + "_"
    with np.load(path) as a:
        np.testing.assert_array_equal(a[prefix + "ids"], ids)
        result = {k[len(prefix):]: a[k] for k in a.files if k.startswith(prefix) and k != prefix+"ids"}
    if not result or any(s.shape != shape or not np.isfinite(s).all() for s in result.values()):
        raise ValueError(f"Invalid scores in {path}")
    return result


def cold_controls(fold, split, truth):
    from retrieval.bidirectional_report import checked_scores
    controls = {}
    version = sha(DEFAULT / "protocol.json")
    for percent in (0, 100):
        values = []
        for seed in SEEDS:
            path = DEFAULT / f"train/cold_rna/fold{fold}/seed{seed}/w{percent}"
            identity = dict(protocol="cold_rna", fold=fold, seed=seed, reverse_percent=percent,
                            protocol_sha256=version)
            _, scores = checked_scores(path, np.arange(len(truth)), split["test"], identity,
                                       truth[:, split["train"]])
            values.append(scores)
        controls[f"w{percent}"] = np.mean(values, axis=0)
    return controls


def audit_runs(root, splits, controls):
    """Fail closed on changed data, training code, row order, or scores."""
    inputs = input_hashes()
    files, jobs = {}, set()
    for f in range(1, 6):
        path = root / f"models{f}.json"
        meta = read_json(path)
        if meta["fold"] != f or meta["source"] != inputs or meta["seeds"] != list(SEEDS):
            raise ValueError(f"Training metadata mismatch at fold {f}")
        jobs.add(str(meta["job"]))
        files[path.name] = sha(path)
        for protocol, by_fold in splits.items():
            record = meta["runs"][protocol]
            if record["split"] != by_fold[f]:
                raise ValueError("Split changed")
            for ext, key in [("npz", "scores_sha256"), ("joblib", "model_sha256")]:
                name = f"{protocol}_fold{f}.{ext}"
                if sha(root / name) != record[key]:
                    raise ValueError(f"Corrupt output {name}")
                files[name] = record[key]
        if not controls:
            continue
        for name in ("prior", "control"):
            file = root / f"{name}{f}.npz"
            extra = read_json(file.with_suffix(".json"))
            if extra["fold"] != f or sha(file) != extra["scores_sha256"] or extra["seeds"] != list(SEEDS):
                raise ValueError(f"Unexpected comparison run {file}")
            if name == "control":
                if extra["split"] != splits["grouped20"][f] or extra["shared_kmers"] != 0:
                    raise ValueError("Different grouped control split")
                jobs.add(str(extra["job_id"]))
            elif len(extra["validation"]) != 9:
                raise ValueError("Missing validation replays")
            files[file.name] = extra["scores_sha256"]
            files[file.with_suffix(".json").name] = sha(file.with_suffix(".json"))
    return dict(training=inputs, versions=meta["versions"], files=files, jobs=sorted(jobs),
                scoring_sha256=sha(Path(__file__)), seeds=SEEDS, with_controls=controls)


def segment_masks(protocol, split, data):
    if protocol == "public":
        scaffolds = [MurckoScaffoldSmiles(smiles=s) for s in data["compounds"]]
        known = {scaffolds[i] for i in split["train"]} - {""}
        groups = np.array(["same_scaffold" if scaffolds[i] in known else
                           "other_scaffold" if scaffolds[i] else "acyclic" for i in split["test"]])
    else:
        def words(i, k):
            seq = data["rnas"][i][0]
            return {seq[j:j+k] for j in range(len(seq)-k+1)}
        if protocol == "grouped20":
            sets = [set().union(*(words(i, 20) for i in ids)) for ids in split.values()]
            if len(set.union(*sets)) != sum(map(len, sets)):
                raise ValueError("20-mer overlap")
        known = set().union(*(words(i, 25) for i in split["train"]))
        groups = np.array(["shared25" if words(i, 25) & known else "no_shared25" for i in split["test"]])
    return {k: groups == k for k in np.unique(groups)}


def strata(protocol, mask, scores, truth):
    """Slice queries only, never the candidate pool."""
    public = protocol == "public"
    keep = mask & (truth if public else truth.T).any(1)
    k = 100 if public else 5
    x, y = (scores, truth) if public else (scores.T, truth.T)
    return dict(queries=int(keep.sum()), recall=rank_metrics(x[keep], y[keep], [k])[f"recall{k}"])


def public_hits(scores, truth, seen):
    """Count positive pairs by train exposure, keeping the same original top 100."""
    order = np.argsort(-scores, axis=1, kind="stable")[:, :100]
    for tag, mask in (("seen", seen), ("unseen", ~seen)):
        relevant = truth & mask
        yield dict(train_rna=tag, positives=int(relevant.sum()),
                   hits=int(np.take_along_axis(relevant, order, axis=1).sum()))


def report(root, output, controls):
    data = catalogue()
    truth = label_matrix(data, "positive")
    labelled = truth | label_matrix(data, "label0")
    splits = folds(data)
    verify = audit_runs(root, splits, controls)
    if controls:
        with (PREVIOUS / "folds.csv").open() as stream:
            old = {(r["protocol"], r["method"], int(r["fold"])): r for r in csv.DictReader(stream)}
    rows, validation, groups, diagnostics, exposure = [], [], [], [], []
    matches = 0
    for protocol, by_fold in splits.items():
        public = protocol == "public"
        for f, split in by_fold.items():
            masks = segment_masks(protocol, split, data)
            for part in ("validation", "test"):
                ids = split[part]
                index = (ids, slice(None)) if public else (slice(None), ids)
                y = truth[index]
                scores = read_scores(root / f"{protocol}_fold{f}.npz", part, ids, y.shape)
                if controls:
                    if public:
                        scores.update(read_scores(root / f"prior{f}.npz", part, ids, y.shape))
                    elif part == "test" and protocol == "cold_rna":
                        scores.update(cold_controls(f, split, truth))
                    elif part == "test":
                        scores.update(read_scores(root / f"control{f}.npz", part, ids, y.shape))
                for name, s in candidates(scores).items():
                    key = dict(protocol=protocol, method=name, fold=f)
                    if part == "validation":
                        validation.append(dict(**key, compound_recall100=rank_metrics(s, y, [100])["recall100"],
                                               rna_recall5=rank_metrics(s.T, y.T, [5])["recall5"]))
                        continue
                    metrics = measure(s, y, labelled[index])
                    if name in ("concat", "w75", "w0", "w100") and protocol != "grouped20":
                        alias = "historical_concat" if name == "concat" else name
                        reference = old[protocol, alias + "_ensemble", f]
                        np.testing.assert_allclose([metrics[k] for k in METRICS],
                                                   [float(reference[k]) for k in METRICS], rtol=0, atol=1e-12)
                        matches += 1
                    rows.append({**key, **{k: metrics[k] for k in METRICS}})
                    if name in ("c200", "w75", "w100", "frequency", "one_side", "joint_kmer",
                                "multiview", "hybrid_forward", "hybrid_reverse"):
                        if public:
                            seen = truth[split["train"]].any(0)
                            exposure.extend(dict(**key, **counts) for counts in public_hits(s, y, seen))
                        for group, mask in masks.items():
                            groups.append(dict(**key, group=group, **strata(protocol, mask, s, y)))
                        eligible = y.any(axis=0)
                        diagnostic = permutation_control(s.T[eligible], y.T[eligible], ks=(5,))
                        diagnostics.append(dict(**key, **diagnostic))
            print("Checked", protocol, f, flush=True)
    summary = summarize(rows)
    table = defaultdict(dict)
    for r in summary:
        table[r["protocol"], r["method"]][r["metric"]] = r["mean"]
    comparison = [dict(protocol=p, method=m, **metrics) for (p, m), metrics in table.items()]
    # A constant list only ranks the shared candidate modality. Suppress the
    # meaningless all-tie direction, which otherwise reflects ID order alone.
    def applicable(protocol, metric):
        return not metric.startswith("rna_" if protocol == "public" else "compound_")
    for r in comparison + rows + validation:
        if r["method"] == "frequency":
            for k in METRICS:
                if k in r and not applicable(r["protocol"], k):
                    r[k] = ""
    summary = [r for r in summary if r["method"] != "frequency" or applicable(r["protocol"], r["metric"])]
    diagnostics = [r for r in diagnostics if not (r["method"] == "frequency" and r["protocol"] == "public")]
    verify.update(replayed_ensembles=matches, grouped20_cross_partition_overlap=0,
                  aggregation="boosting logits or neural cosine scores averaged across seeds; "
                              "macro within fold, equal folds, sample SD")
    output.mkdir(parents=True, exist_ok=True)
    for name, records in (("comparison", comparison), ("summary", summary), ("folds", rows),
                          ("validation", validation), ("strata", groups), ("permutation", diagnostics),
                          ("public_hits", exposure)):
        write_csv(output / f"{name}.csv", records)
    save_json(output / "verification.json", verify)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--with-controls", action="store_true", help="Include historical ensembles and matched GPU run")
    args = parser.parse_args()
    report(args.root, args.output, args.with_controls)
