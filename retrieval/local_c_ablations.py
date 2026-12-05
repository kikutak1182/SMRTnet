"""Prioritized 200-epoch experiments isolating the added C RNA branch.

90 new runs, compared to the 15 verified C checkpoints from the previous study.
All choices and all comparisons are frozen before any new test scoring.
"""
import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import shutil
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from retrieval import local_experiment as experiment
from retrieval.dataset import read_interactions, prepare_interaction_dataset, released_cv_split
from retrieval.local_encoder import LocalBiEncoder
from retrieval.local_graph import DenseGraphs, load_cache
from retrieval.local_duration import SEEDS, BUDGETS, METRICS, PACKAGES, selected_row, plot_curves
from retrieval.structure_shuffle import build_shuffle_cache, load_shuffle_cache

ROOT = Path(__file__).resolve().parents[1]
STAGES = {"priority1": ("B", "C_nopair"),
          "priority2": ("C_local01", "C_local03", "C_allpool"),
          "priority3": ("C_structure_shuffle",)}
CONDITIONS = tuple(c for values in STAGES.values() for c in values)


def task_identity(stage, task):
    if not 1 <= task <= len(STAGES[stage])*15:
        raise ValueError("Array task outside the frozen stage")
    index, block = divmod(task - 1, 15)
    return STAGES[stage][index], block // 3 + 1, SEEDS[block % 3]


def verify_hashes(values):
    for path, digest in values.items():
        if experiment.sha(path) != digest:
            raise ValueError(f"Frozen input/code changed: {path}")


def read_plan(output, *, test=False):
    plan = json.loads((output / "protocol.json").read_text())
    verify_hashes({**plan["code_sha256"], **plan["input_sha256"],
                   **(plan["test_feature_sha256"] if test else {})})
    if {p: version(p) for p in PACKAGES} != plan["packages"]:
        raise ValueError("Package versions changed")
    return plan


def prepare(args):
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    previous = ROOT / "retrieval/runs/local_cv200_20261025"
    old = json.loads((previous / "protocol.json").read_text())
    verify_hashes({**old["input_sha256"], **old["test_feature_sha256"]})
    if {p:version(p) for p in PACKAGES} != old["packages"]:
        raise ValueError("Software differs from the C reference study")
    inputs = dict(old["input_sha256"])
    references = []
    for fold in range(1, 6):
        for seed in SEEDS:
            run = previous / f"fold{fold}/C_seed{seed}"
            done = json.loads((run / "completed.json").read_text())
            env = json.loads((run.parent / f"environment_seed{seed}.json").read_text())
            assert done["epochs"] == 200 and done["checkpoint_reload_verified"]
            assert done["identity"] == old["identities"][str(fold)]
            assert env["gpu_name"] == args.gpu_name
            assert experiment.sha(run / "best.pt") == done["checkpoint_sha256"]
            for name in ("completed.json", "history.json", "best.pt", "embeddings.npz",
                         *(f"best_through{budget}.pt" for budget in BUDGETS)):
                inputs[str(run / name)] = experiment.sha(run / name)
            references.append(dict(fold=fold, seed=seed, condition="C", run=str(run)))
    # Preserve and verify the code provenance of the old C reference separately.
    for path, digest in old["code_sha256"].items():
        snapshot = previous / "source_snapshot" / Path(path).relative_to(ROOT)
        if experiment.sha(snapshot) != digest:
            raise ValueError("Previous C source snapshot changed")
        inputs[str(snapshot)] = digest
    output.mkdir(parents=True)
    (output / "joblogs").mkdir()
    prepared = prepare_interaction_dataset(read_interactions(ROOT / "data/SMRTnet_data.txt"))
    shuffle_paths = {}
    for seed in SEEDS:
        path = output / f"shuffle/seed{seed}.pt"
        build_shuffle_cache(prepared, path, seed)
        load_shuffle_cache(prepared, path, seed)
        shuffle_paths[str(seed)] = str(path)
        for asset in (path, path.with_suffix(".mapping.json")):
            inputs[str(asset)] = experiment.sha(asset)
        print(f"Prepared shuffle seed {seed}: all 6,129 structures changed; multiset preserved", flush=True)
    code_files = [ROOT / "retrieval" / name for name in (
        "local_c_ablations.py", "structure_shuffle.py", "local_experiment.py", "local_encoder.py",
        "local_graph.py", "losses.py", "dataset.py", "compare_epochs.py", "cv1_baseline.py",
        "cv1_step2.py", "train.py", "local_duration.py", "run_local_c_ablations.sh")]
    plan = dict(experiment="C_mechanism_ablations_v1", created_utc=datetime.now(timezone.utc).isoformat(),
        gpu_name=args.gpu_name, packages=old["packages"], epochs=200, budgets=list(BUDGETS), seeds=list(SEEDS),
        stages=STAGES, conditions=list(CONDITIONS), expected_new_runs=90, reference_runs=references,
        feature_root=old["feature_root"], graph_cache=old["graph_cache"], identities=old["identities"],
        shuffle_paths=shuffle_paths, input_sha256=inputs, test_feature_sha256=old["test_feature_sha256"],
        code_sha256={str(p):experiment.sha(p) for p in code_files}, hyperparameters=old["hyperparameters"],
        contrasts=[dict(reference="B", candidate="C", question="Message passing"),
                   dict(reference="C_nopair", candidate="C", question="Pair edges, with structure node features retained"),
                   dict(reference="C", candidate="C_local01", question="Local contrastive loss lambda=.1"),
                   dict(reference="C", candidate="C_local03", question="Local contrastive loss lambda=.3"),
                   dict(reference="C_allpool", candidate="C", question="Central versus all-node pooling"),
                   dict(reference="C_structure_shuffle", candidate="C", question="Correct structure association in the added local branch")],
        shuffle_policy="Label-independent full-structure derangement per seed; recompute local structural features and pair edges; freeze RNA sequence/positions/backbone; same mapping in train/validation/test",
        selection="Within each fold/seed: validation Recall@100; earliest tie; exclude epoch0; both local-loss coefficients scored separately",
        test_policy="Previously inspected test: ongoing mechanistic comparison, not independent confirmation",
        compatibility_check="Each B task first replays 20 C epochs; history and prefix checkpoint tensors must equal the saved reference")
    experiment.write_json(output / "protocol.json", plan)
    for path in code_files:
        target = output / "source_snapshot" / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    print(f"Frozen protocol: {len(CONDITIONS)} new conditions x 5 folds x 3 seeds = 90 models", flush=True)


def graph_list(plan, prepared, condition, seed):
    if condition == "C_structure_shuffle":
        return load_shuffle_cache(prepared, plan["shuffle_paths"][str(seed)], seed)["graphs"]
    return load_cache(plan["graph_cache"], prepared)["graphs"]


def compatibility_replay(output, fold, seed, cache, identity, splits, graphs, plan):
    destination = output / f"compatibility/fold{fold}"
    args = SimpleNamespace(output_dir=destination, fold=fold, epochs=20, device="cuda:0",
                           graph_cache=Path(plan["graph_cache"]), milestones=[20])
    experiment.train_one(args, "C", seed, cache, identity, splits, graphs)
    current = destination / f"C_seed{seed}"
    previous = Path(next(r["run"] for r in plan["reference_runs"] if r["fold"] == fold and r["seed"] == seed))
    assert json.loads((current / "history.json").read_text()) == json.loads((previous / "history.json").read_text())[:21]
    new = torch.load(current / "best.pt", map_location="cpu", weights_only=False)
    old = torch.load(previous / "best_through20.pt", map_location="cpu", weights_only=False)
    assert new["selected"] == old["selected"]
    assert all(torch.equal(v, old["state_dict"][k]) for k,v in new["state_dict"].items())
    experiment.write_json(destination / f"seed{seed}_passed.json", dict(status="passed", fold=fold, seed=seed,
        first_20_epoch_history_identical=True, selected_prefix_weights_identical=True))


def require_stage(output, stage):
    for task in range(1, 15*len(STAGES[stage])+1):
        c, f, s = task_identity(stage, task)
        done = json.loads((output / f"fold{f}/{c}_seed{s}/completed.json").read_text())
        assert done["epochs"] == 200 and done["status"] == "completed"


def worker(args):
    output = args.output.resolve()
    plan = read_plan(output)
    if not os.environ.get("JOB_ID") or not torch.cuda.is_available():
        raise RuntimeError("Training requires a scheduled GPU job")
    if args.stage != "priority1":
        require_stage(output, "priority1")
    if args.stage == "priority3":
        require_stage(output, "priority2")
    condition, fold, seed = task_identity(args.stage, int(os.environ["SGE_TASK_ID"]))
    if torch.cuda.get_device_name(0) != plan["gpu_name"]:
        raise ValueError("GPU model differs from frozen C reference")
    fold_dir = output / f"fold{fold}"
    fold_dir.mkdir(exist_ok=True)
    environment = dict(job_id=os.environ["JOB_ID"], task=int(os.environ["SGE_TASK_ID"]), stage=args.stage,
        condition=condition, fold=fold, seed=seed, host=platform.node(), gpu_name=torch.cuda.get_device_name(0),
        torch=torch.__version__, cuda=torch.version.cuda, threads=torch.get_num_threads())
    experiment.write_json(fold_dir / f"{condition}_seed{seed}_environment.json", environment)
    source = read_interactions(ROOT / "data/SMRTnet_data.txt")
    prepared = prepare_interaction_dataset(source)
    splits = released_cv_split(source, fold=fold)
    graph_path = Path(plan["shuffle_paths"][str(seed)] if condition == "C_structure_shuffle" else plan["graph_cache"])
    train_args = SimpleNamespace(output_dir=fold_dir, fold=fold, epochs=200, device="cuda:0", milestones=BUDGETS,
        data=ROOT / "data/SMRTnet_data.txt", feature_root=Path(plan["feature_root"]), graph_cache=graph_path)
    cache, identity = experiment.feature_cache(train_args, prepared, splits)
    assert identity == plan["identities"][str(fold)]
    graphs = graph_list(plan, prepared, condition, seed)
    if condition == "B":
        compatibility_replay(output, fold, seed, cache, identity, splits, graphs, plan)
    else:
        assert json.loads((output / f"compatibility/fold{fold}/seed{seed}_passed.json").read_text())["status"] == "passed"
    result = experiment.train_one(train_args, condition, seed, cache, identity, splits, graphs)
    ref_run = next(r["run"] for r in plan["reference_runs"] if r["fold"] == fold and r["seed"] == seed)
    reference = json.loads((Path(ref_run) / "completed.json").read_text())
    assert result["head_initialization_sha256"] == reference["head_initialization_sha256"]
    for metric in METRICS:
        assert result["epoch0_metrics"][metric] == reference["epoch0_metrics"][metric]
    read_plan(output)
    experiment.write_json(fold_dir / f"{condition}_seed{seed}_verified.json", dict(status="passed", **environment))


def collect(args):
    from retrieval.cv1_baseline import validation_relevance
    from retrieval.compare_epochs import evaluate_embeddings
    output = args.output.resolve()
    plan = read_plan(output, test=True)
    for stage in STAGES:
        require_stage(output, stage)
    report = output / "report"
    if report.exists():
        raise FileExistsError(report)
    references = list(plan["reference_runs"])
    runs = references + [dict(fold=f, seed=s, condition=c, run=str(output / f"fold{f}/{c}_seed{s}"))
                         for f in range(1,6) for s in SEEDS for c in CONDITIONS]
    selections, validation, curves = [], [], []
    for entry in runs:
        run = Path(entry["run"])
        done = json.loads((run / "completed.json").read_text())
        history = json.loads((run / "history.json").read_text())
        assert [r["epoch"] for r in history] == list(range(201))
        assert done["identity"] == plan["identities"][str(entry["fold"]) ]
        assert done["checkpoint_reload_verified"] and done["status"] == "completed"
        assert experiment.sha(run / "best.pt") == done["checkpoint_sha256"]
        if entry["condition"] != "C":
            assert json.loads((run.parent / f"{entry['condition']}_seed{entry['seed']}_verified.json").read_text())["status"] == "passed"
        checkpoint = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
        assert checkpoint["selected"] == selected_row(history, 200)
        for budget in BUDGETS:
            selected = selected_row(history, budget)
            prefix = torch.load(run / f"best_through{budget}.pt", map_location="cpu", weights_only=False)
            assert prefix["selected"] == selected
            validation.append(dict(**{k:entry[k] for k in ("condition", "fold", "seed")}, budget=budget,
                                   epoch=selected["epoch"], **{k:selected[k] for k in METRICS}))
        curves.extend(dict(**{k:entry[k] for k in ("condition", "fold", "seed")}, **row) for row in history)
        selections.append(dict(**entry, epoch=done["best"]["epoch"], checkpoint_sha256=done["checkpoint_sha256"]))
    assert len(selections) == 105
    report.mkdir()
    experiment.write_json(report / "selection_frozen.json", dict(rows=selections, test_used_for_selection=False,
        protocol_sha256=experiment.sha(output / "protocol.json"), predefined_contrasts=plan["contrasts"]))
    vf = pd.DataFrame(validation)
    vf.to_csv(report / "validation_seed_results.tsv", sep="\t", index=False)
    vf.groupby(["condition", "budget", "fold"])[list(METRICS)].mean().groupby(["condition", "budget"]).mean().to_csv(
        report / "validation_by_budget.tsv", sep="\t")
    pd.DataFrame(curves).to_csv(report / "learning_curves.tsv", sep="\t", index=False)
    source = read_interactions(ROOT / "data/SMRTnet_data.txt")
    prepared = prepare_interaction_dataset(source)
    normal_graphs = graph_list(plan, prepared, "C", 42)
    dense = {"normal": DenseGraphs.from_graphs(normal_graphs)}
    dense.update({str(s):DenseGraphs.from_graphs(graph_list(plan, prepared, "C_structure_shuffle", s)) for s in SEEDS})
    reloads, results, query_rows = [], [], []
    # Verify every CPU reload before producing any test score.
    for fold in range(1,6):
        cache = np.load(Path(plan["feature_root"]) / f"fold{fold}/features.npz")
        rf, cf = torch.from_numpy(cache["rna"]), torch.from_numpy(cache["compound"])
        ids, labels = validation_relevance(released_cv_split(source, fold=fold).validation)
        positions = {int(cid):i for i,cid in enumerate(cache["compound_ids"])}
        val_cf = cf[[positions[cid] for cid in ids]]
        names = [f"rna_{i:06d}" for i in range(len(rf))]
        for entry in selections:
            if entry["fold"] != fold:
                continue
            model = LocalBiEncoder(seed=entry["seed"], condition=entry["condition"]).eval()
            payload = torch.load(Path(entry["run"]) / "best.pt", map_location="cpu", weights_only=False)
            model.load_state_dict(payload["state_dict"], strict=True)
            graph = dense[str(entry["seed"])] if entry["condition"] == "C_structure_shuffle" else dense["normal"]
            rna, compound = experiment.embeddings(model, rf, val_cf, graph)
            saved = np.load(Path(entry["run"]) / "embeddings.npz")
            np.testing.assert_allclose(rna, saved["rna"], atol=1e-3, rtol=1e-4)
            np.testing.assert_allclose(compound, saved["compound"], atol=1e-3, rtol=1e-4)
            replay, _ = evaluate_embeddings(rna, compound, names, labels)
            for metric, value in replay.items():
                np.testing.assert_allclose(value, payload["selected"][metric], atol=1e-8, rtol=0)
            reloads.append(dict(**entry, status="passed"))
        print(f"CPU verified fold {fold}: all 7 conditions x 3 seeds", flush=True)
    experiment.write_json(report / "reload_verification.json", dict(status="passed", rows=reloads))
    for fold in range(1,6):
        test_path = ROOT / f"retrieval/runs/local_cv/test/fold{fold}_test_features.npz"
        cache = np.load(test_path)
        ids, labels = validation_relevance(released_cv_split(source, fold=fold).test)
        np.testing.assert_array_equal(cache["compound_ids"], ids)
        features = torch.from_numpy(cache["compound"])
        for entry in selections:
            if entry["fold"] != fold:
                continue
            model = LocalBiEncoder(seed=entry["seed"], condition=entry["condition"]).eval()
            payload = torch.load(Path(entry["run"]) / "best.pt", map_location="cpu", weights_only=False)
            model.load_state_dict(payload["state_dict"], strict=True)
            with torch.inference_mode():
                queries = torch.cat([model.encode_compound(row[None]) for row in features]).numpy()
            rna = np.load(Path(entry["run"]) / "embeddings.npz")["rna"]
            metrics, per_query = evaluate_embeddings(rna, queries, [f"rna_{i:06d}" for i in range(len(rna))], labels)
            results.append(dict(**entry, **metrics))
            for q in per_query:
                query_rows.append(dict(fold=fold, seed=entry["seed"], condition=entry["condition"],
                                       compound_id=q["compound_id"], recall100=q["recall@100"]))
            experiment.write_json(report / f"fold{fold}_{entry['condition']}_seed{entry['seed']}_test_queries.json", per_query)
        print(f"Scored test fold {fold}", flush=True)
    df = pd.DataFrame(results)
    df.to_csv(report / "test_seed_results.tsv", sep="\t", index=False)
    fold_means = df.groupby(["condition", "fold"])[list(METRICS)].mean()
    fold_means.to_csv(report / "test_fold_means.tsv", sep="\t")
    summary = fold_means.groupby("condition").mean()
    summary.to_csv(report / "test_summary.tsv", sep="\t")
    comparisons = []
    qf = pd.DataFrame(query_rows)
    for contrast in plan["contrasts"]:
        a = df[df.condition == contrast["reference"]].set_index(["fold", "seed"])
        b = df[df.condition == contrast["candidate"]].set_index(["fold", "seed"])
        delta = b["recall@100"] - a["recall@100"]
        qp = qf.groupby(["condition", "compound_id"]).recall100.mean().unstack("condition")
        qdelta = qp[contrast["candidate"]] - qp[contrast["reference"]]
        comparisons.append(dict(**contrast, delta_recall100=float(delta.groupby("fold").mean().mean()),
            improved_runs=int((delta > 0).sum()), worsened_runs=int((delta < 0).sum()),
            improved_compounds=int((qdelta > 1e-12).sum()), worsened_compounds=int((qdelta < -1e-12).sum())))
    pd.DataFrame(comparisons).to_csv(report / "paired_comparisons.tsv", sep="\t", index=False)
    plot_curves(pd.DataFrame(curves), report)
    lines = ["# C改善要因：200 epochアブレーション", "", "新規90モデル＋既存Cの15モデル。5分割×3 seed。",
        "各checkpointはvalidation Recall@100で固定後、参照済みtestで継続比較。", "",
        "| 条件 | Recall@100 | Recall@500 | HitRate@100 | MRR@500 |", "| --- | ---: | ---: | ---: | ---: |"]
    for c in ("C", *CONDITIONS):
        r = summary.loc[c]
        lines.append(f"| {c} | {r['recall@100']*100:.2f}% | {r['recall@500']*100:.2f}% | {r['hit_rate@100']*100:.2f}% | {r['mrr@500']:.4f} |")
    lines += ["", "差分はpaired_comparisons.tsv。15 seed条件を独立した15 test集合とは数えない。",
        "nopairでも構造ノード特徴を保持。shuffleは追加局所分岐だけを変更し、既存backboneの構造情報は残す。",
        "全RNA候補を共有する未知化合物検索であり、未知RNAファミリーや独立外部データの確認ではない。", ""]
    (report / "summary.md").write_text("\n".join(lines))
    experiment.write_json(report / "summary.json", dict(status="completed", new_runs=90, reference_runs=15,
        cpu_reload_verified=len(reloads), rows=summary.reset_index().to_dict(orient="records"),
        contrasts=comparisons, test_policy=plan["test_policy"], shuffle_policy=plan["shuffle_policy"]))
    print(summary.to_string(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "worker", "collect"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu-name", default="NVIDIA RTX 6000 Ada Generation")
    parser.add_argument("--stage", choices=tuple(STAGES))
    args = parser.parse_args()
    {"prepare":prepare, "worker":worker, "collect":collect}[args.command](args)


if __name__ == "__main__":
    main()
