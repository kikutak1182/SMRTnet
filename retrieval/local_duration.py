"""Frozen 45-run protocol: matched A/C/E, five folds, three seeds, 200 epochs.

prepare freezes validation-derived coefficients and input/code identities.
worker runs one fold/seed block in a scheduled GPU job. collect requires all
45 runs, verifies reloads, then scores the previously inspected test sets.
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
from retrieval.local_encoder import LocalBiEncoder
from retrieval.local_graph import DenseGraphs, load_cache
from retrieval.dataset import read_interactions, prepare_interaction_dataset, released_cv_split

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (42, 43, 44)
BUDGETS = (20, 50, 100, 200)
METRICS = ("recall@100", "recall@500", "hit_rate@100", "mrr@500")
PACKAGES = ("torch", "numpy", "pandas", "scipy", "torch-geometric", "forgi", "dgl")


def selected_row(history, budget):
    return max((r for r in history if 0 < r["epoch"] <= budget),
               key=lambda r: (r["recall@100"], -r["epoch"]))


def select_e(previous, fold):
    means = {c: np.mean([json.loads((previous / f"fold{fold}/{c}_seed{s}/completed.json").read_text())
                        ["best"]["recall@100"] for s in SEEDS]) for c in ("E01", "E03")}
    return max(means, key=means.get)


def read_plan(output, *, test=False):
    plan = json.loads((output / "protocol.json").read_text())
    for path, expected in {**plan["code_sha256"], **plan["input_sha256"],
                           **(plan["test_feature_sha256"] if test else {})}.items():
        if experiment.sha(path) != expected:
            raise ValueError(f"Frozen input/code changed: {path}")
    if {name: version(name) for name in PACKAGES} != plan["packages"]:
        raise ValueError("Package versions differ from the frozen protocol")
    return plan


def prepare(args):
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    previous = ROOT / "retrieval/runs/local_cv"
    source = read_interactions(ROOT / "data/SMRTnet_data.txt")
    prepared = prepare_interaction_dataset(source)
    feature_root = ROOT / "retrieval/runs/local_features"
    graph_cache = ROOT / "retrieval/runs/local_structure_audit/graphs.pt"
    load_cache(graph_cache, prepared)
    inputs = {str(ROOT / "data/SMRTnet_data.txt"): experiment.sha(ROOT / "data/SMRTnet_data.txt"),
              str(graph_cache): experiment.sha(graph_cache)}
    test_features, identities, choices = {}, {}, {}
    for fold in range(1, 6):
        splits = released_cv_split(source, fold=fold)
        cache, identity = experiment.feature_cache(SimpleNamespace(fold=fold, feature_root=feature_root,
            data=ROOT / "data/SMRTnet_data.txt"), prepared, splits)
        identities[str(fold)] = identity
        choices[str(fold)] = select_e(previous, fold)
        for path in (feature_root / f"fold{fold}/features.npz", feature_root / f"fold{fold}/manifest.json",
                     ROOT / f"results/SMRTnet_model/SMRTnet_cv{fold}.pth",
                     *(ROOT / f"dataset_cv_best/smi_{split}{fold}.txt" for split in ("train", "valid", "test"))):
            inputs[str(path)] = experiment.sha(path)
        # CPU singleton test features were checked against validation features by
        # the previous evaluator. Freeze them, but workers never load these files.
        test_path = previous / f"test/fold{fold}_test_features.npz"
        test_features[str(test_path)] = experiment.sha(test_path)
        from retrieval.cv1_baseline import validation_relevance
        ids, _ = validation_relevance(splits.test)
        with np.load(test_path) as test:
            np.testing.assert_array_equal(test["compound_ids"], ids)
            assert test["compound"].shape == (len(ids), 256)
    source_files = [ROOT / "retrieval" / name for name in (
        "local_duration.py", "local_experiment.py", "local_encoder.py", "local_graph.py", "losses.py",
        "dataset.py", "compare_epochs.py", "cv1_baseline.py", "cv1_step2.py", "train.py",
        "run_local_duration.sh")]
    plan = dict(created_utc=datetime.now(timezone.utc).isoformat(), experiment="matched_local_duration_v1",
                epochs=200, budgets=list(BUDGETS), seeds=list(SEEDS), folds=list(range(1, 6)),
                conditions=["A", "C", "E"], selected_E_by_fold=choices, expected_runs=45,
                gpu_name=args.gpu_name, packages={name: version(name) for name in PACKAGES},
                feature_root=str(feature_root), graph_cache=str(graph_cache), identities=identities,
                input_sha256=inputs, test_feature_sha256=test_features,
                code_sha256={str(p): experiment.sha(p) for p in source_files},
                hyperparameters=dict(lr=.001, weight_decay=.0001, compounds_per_batch=2,
                                     max_grad_norm=1., temperature=.07, dropout=.1),
                selection="Per-run validation Recall@100, earliest tie, epoch0 excluded; E coefficients frozen from previous within-fold validation",
                test_policy="Previously inspected test sets: ongoing comparison, not a fresh independent confirmation",
                historical_report=str(ROOT.parent / "rna-retrieval/artifacts/smrtnet_cv5_200_constant_20261015/report.json"))
    output.mkdir(parents=True)
    (output / "joblogs").mkdir()
    experiment.write_json(output / "protocol.json", plan)
    for p in source_files:
        target = output / "source_snapshot" / p.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, target)
    print(json.dumps({k: plan[k] for k in ("expected_runs", "epochs", "gpu_name", "selected_E_by_fold")}, indent=2))


def worker(args):
    output = args.output.resolve()
    plan = read_plan(output)
    if not os.environ.get("JOB_ID") or not torch.cuda.is_available():
        raise RuntimeError("Training requires a scheduled GPU job")
    task = int(os.environ["SGE_TASK_ID"])
    if not 1 <= task <= 15:
        raise ValueError("Expected array task 1..15")
    fold = (task - 1) // 3 + 1
    seed = SEEDS[(task - 1) % 3]
    gpu_name = torch.cuda.get_device_name(0)
    if gpu_name != plan["gpu_name"]:
        raise ValueError(f"GPU mismatch: {gpu_name} != {plan['gpu_name']}")
    fold_dir = output / f"fold{fold}"
    fold_dir.mkdir(exist_ok=True)
    environment = dict(job_id=os.environ["JOB_ID"], task=task, host=platform.node(), gpu_name=gpu_name,
                       capability=list(torch.cuda.get_device_capability(0)), torch=torch.__version__,
                       cuda=torch.version.cuda, threads=torch.get_num_threads(), seed=seed, fold=fold)
    experiment.write_json(fold_dir / f"environment_seed{seed}.json", environment)
    source = read_interactions(ROOT / "data/SMRTnet_data.txt")
    prepared = prepare_interaction_dataset(source)
    splits = released_cv_split(source, fold=fold)
    train_args = SimpleNamespace(fold=fold, data=ROOT / "data/SMRTnet_data.txt", epochs=200,
        feature_root=Path(plan["feature_root"]), graph_cache=Path(plan["graph_cache"]),
        output_dir=fold_dir, device="cuda:0", milestones=BUDGETS)
    cache, identity = experiment.feature_cache(train_args, prepared, splits)
    if identity != plan["identities"][str(fold)]:
        raise ValueError("Fold cache identity changed")
    graphs = load_cache(train_args.graph_cache, prepared)["graphs"]
    reference = None
    for condition in ("A", "C", plan["selected_E_by_fold"][str(fold)]):
        result = experiment.train_one(train_args, condition, seed, cache, identity, splits, graphs)
        if reference is not None:
            assert reference["head_initialization_sha256"] == result["head_initialization_sha256"]
            for metric in METRICS:
                assert reference["epoch0_metrics"][metric] == result["epoch0_metrics"][metric]
        reference = result
    read_plan(output)
    experiment.write_json(fold_dir / f"seed{seed}_completed.json", dict(status="completed", **environment))


def collect(args):
    from retrieval.cv1_baseline import validation_relevance
    from retrieval.compare_epochs import evaluate_embeddings
    output = args.output.resolve()
    plan = read_plan(output, test=True)
    source = read_interactions(ROOT / "data/SMRTnet_data.txt")
    prepared = prepare_interaction_dataset(source)
    graph = DenseGraphs.from_graphs(load_cache(plan["graph_cache"], prepared)["graphs"])
    selections, validation, curves, models = [], [], [], []
    for fold in range(1, 6):
        for seed in SEEDS:
            block = json.loads((output / f"fold{fold}/seed{seed}_completed.json").read_text())
            assert block["status"] == "completed" and block["gpu_name"] == plan["gpu_name"]
            for label, actual in (("A", "A"), ("C", "C"), ("E", plan["selected_E_by_fold"][str(fold)])):
                run = output / f"fold{fold}/{actual}_seed{seed}"
                done = json.loads((run / "completed.json").read_text())
                history = json.loads((run / "history.json").read_text())
                assert done["epochs"] == 200 and done["checkpoint_reload_verified"]
                assert [r["epoch"] for r in history] == list(range(201))
                assert done["identity"] == plan["identities"][str(fold)]
                assert done["checkpoint_sha256"] == experiment.sha(run / "best.pt")
                for budget in BUDGETS:
                    selected = selected_row(history, budget)
                    checkpoint = torch.load(run / f"best_through{budget}.pt", map_location="cpu", weights_only=False)
                    assert checkpoint["selected"]["epoch"] == selected["epoch"]
                    validation.append(dict(fold=fold, seed=seed, condition=label, actual_condition=actual,
                        budget=budget, best_epoch=selected["epoch"], **{k:selected[k] for k in METRICS}))
                curves.extend(dict(fold=fold, seed=seed, condition=label, **r) for r in history)
                checkpoint = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
                model = LocalBiEncoder(seed=seed, condition=actual).eval()
                initial = {k:v.clone() for k,v in model.state_dict().items()}
                model.load_state_dict(checkpoint["state_dict"], strict=True)
                assert any(not torch.equal(v, initial[k]) for k,v in model.state_dict().items() if k.startswith("rna_projection."))
                assert any(not torch.equal(v, initial[k]) for k,v in model.state_dict().items() if k.startswith("compound_projection."))
                selections.append(dict(fold=fold, seed=seed, condition=label, actual_condition=actual,
                    epoch=checkpoint["selected"]["epoch"], checkpoint_sha256=done["checkpoint_sha256"]))
                models.append((selections[-1], run))
    report = output / "report"
    report.mkdir(exist_ok=False)
    experiment.write_json(report / "selection_frozen.json", dict(status="frozen", rows=selections,
        protocol_sha256=experiment.sha(output / "protocol.json"), test_used_for_selection=False))
    vf = pd.DataFrame(validation)
    vf.to_csv(report / "validation_seed_results.tsv", sep="\t", index=False)
    vf.groupby(["condition", "budget", "fold"])[list(METRICS)].mean().groupby(["condition", "budget"]).mean().to_csv(
        report / "validation_by_budget.tsv", sep="\t")
    pd.DataFrame(curves).to_csv(report / "learning_curves.tsv", sep="\t", index=False)
    test_rows, reloads = [], []
    for fold in range(1, 6):
        cache = np.load(Path(plan["feature_root"]) / f"fold{fold}/features.npz")
        rf, cf = torch.from_numpy(cache["rna"]), torch.from_numpy(cache["compound"])
        splits = released_cv_split(source, fold=fold)
        ids, val_labels = validation_relevance(splits.validation)
        positions = {int(cid):i for i,cid in enumerate(cache["compound_ids"])}
        val_cf = cf[[positions[cid] for cid in ids]]
        test_ids, test_labels = validation_relevance(splits.test)
        test_path = ROOT / f"retrieval/runs/local_cv/test/fold{fold}_test_features.npz"
        test_cache = np.load(test_path)
        np.testing.assert_array_equal(test_cache["compound_ids"], test_ids)
        test_cf = torch.from_numpy(test_cache["compound"])
        rna_ids = [f"rna_{i:06d}" for i in range(len(rf))]
        for selection, run in models:
            if selection["fold"] != fold:
                continue
            model = LocalBiEncoder(seed=selection["seed"], condition=selection["actual_condition"]).eval()
            checkpoint = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
            model.load_state_dict(checkpoint["state_dict"], strict=True)
            cpu_rna, val_compound = experiment.embeddings(model, rf, val_cf, graph)
            saved = np.load(run / "embeddings.npz")
            np.testing.assert_allclose(cpu_rna, saved["rna"], atol=1e-3, rtol=1e-4)
            np.testing.assert_allclose(val_compound, saved["compound"], atol=1e-3, rtol=1e-4)
            replay, _ = evaluate_embeddings(cpu_rna, val_compound, rna_ids, val_labels)
            for k in replay:
                np.testing.assert_allclose(replay[k], checkpoint["selected"][k], atol=1e-8, rtol=0)
            reloads.append(dict(**selection, cpu_validation_replay="passed"))
            with torch.inference_mode():
                compound = torch.cat([model.encode_compound(row[None]) for row in test_cf]).numpy()
            metrics, queries = evaluate_embeddings(saved["rna"], compound, rna_ids, test_labels)
            test_rows.append(dict(**selection, **metrics))
            experiment.write_json(report / f"fold{fold}_{selection['condition']}_seed{selection['seed']}_test_queries.json", queries)
        print(f"Verified CPU reloads and test fold {fold}", flush=True)
    experiment.write_json(report / "reload_verification.json", dict(status="passed", rows=reloads))
    tf = pd.DataFrame(test_rows)
    tf.to_csv(report / "test_seed_results.tsv", sep="\t", index=False)
    fold_means = tf.groupby(["condition", "fold"])[list(METRICS)].mean()
    fold_means.to_csv(report / "test_fold_means.tsv", sep="\t")
    aggregate = fold_means.groupby("condition").mean()
    aggregate.to_csv(report / "test_summary.tsv", sep="\t")
    experiment.write_json(report / "summary.json", dict(status="completed", rows=aggregate.reset_index().to_dict(orient="records"),
        completed_runs=len(selections), cpu_reload_verified=len(reloads), test_evaluated=True,
        test_policy=plan["test_policy"], selected_E_by_fold=plan["selected_E_by_fold"]))
    plot_curves(pd.DataFrame(curves), report)
    lines = ["# RNA局所構造・200 epoch比較", "", "A/C/Eを同じGPU機種・ソフトウェア・特徴・学習設定で比較。5分割×3 seed、計45モデル。",
        "Eの係数は前回のfold内validation選択から固定。各モデルのepochは今回のvalidation Recall@100で選択。",
        "既存testは既に参照済みであり、以下は継続比較である。", "", "## Test：seed平均後に5 foldを等重み平均", "",
        "| 条件 | Recall@100 | Recall@500 | HitRate@100 | MRR@500 |", "| --- | ---: | ---: | ---: | ---: |"]
    for label, row in aggregate.iterrows():
        lines.append(f"| {label} | {row['recall@100']*100:.2f}% | {row['recall@500']*100:.2f}% | {row['hit_rate@100']*100:.2f}% | {row['mrr@500']:.4f} |")
    lines += ["", "validationの20/50/100/200 epochまでの最良値は `validation_by_budget.tsv`。",
              "学習曲線は `learning_curves.png`、選択記録は `selection_frozen.json`、CPU再現検証は `reload_verification.json`。",
              "", "過去の200 epoch参考値はR@100 43.82% / R@500 68.02%。今回の効果の主比較は同時実験のA対C/E。", ""]
    (report / "summary.md").write_text("\n".join(lines))
    print(aggregate.to_string(), flush=True)


def plot_curves(frame, report):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for label, part in frame.groupby("condition"):
        by_epoch = part.groupby(["fold", "epoch"])[["recall@100", "global_loss"]].mean().groupby("epoch").mean()
        axes[0].plot(by_epoch.index, by_epoch["recall@100"]*100, label=label)
        axes[1].plot(by_epoch.index, by_epoch.global_loss, label=label)
    axes[0].set(title="Validation Recall@100: fold/seed mean at each epoch", xlabel="Epoch", ylabel="Recall (%)")
    axes[1].set(title="Training global loss", xlabel="Epoch", ylabel="Loss")
    for ax in axes:
        ax.legend()
        ax.grid(alpha=.2)
    fig.savefig(report / "learning_curves.png", dpi=180)
    fig.savefig(report / "learning_curves.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "worker", "collect"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu-name", default="NVIDIA RTX 6000 Ada Generation")
    args = parser.parse_args()
    {"prepare": prepare, "worker": worker, "collect": collect}[args.command](args)


if __name__ == "__main__":
    main()
