"""Validation-only early stopping replay, preserving all historical artifacts.

The stopping rule is applied sequentially to each saved validation history.
For the proposed models, existing prefix checkpoints are reused when their
selected epoch matches, or the unchanged prefix is replayed and checked.
SMARTBind uses fresh online early stopping because its old trajectories did
not reproduce in the current GPU environment.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from retrieval.retrieval_validation_audit import (
    ROOT, OTHER, OLD, SMART, LOCAL, SEEDS, read_json, write_json, write_csv,
    sha, early_selection, catalogue, score_rows, local_scores, aggregate,
)

MODELS = ("Proposed_legacy", "Proposed_local_C", "SMARTBind_retrained")


def history(model, fold, seed):
    if model == "Proposed_legacy":
        path = OLD / f"cv{fold}/seed{seed}/summary.json"
        return path, read_json(path)["rows"], "recall@100"
    if model == "SMARTBind_retrained":
        path = SMART / f"cv{fold}/seed{seed}/progress.json"
        return path, read_json(path)["epochs"], "validation_recall100"
    path = LOCAL / f"fold{fold}/C_seed{seed}/history.json"
    return path, read_json(path), "recall@100"


def prepare(output):
    if output.exists():
        raise FileExistsError(output)
    selections, hashes, sensitivity = [], {}, []
    for model in MODELS:
        for fold in range(1, 6):
            for seed in SEEDS:
                path, rows, key = history(model, fold, seed)
                hashes[str(path)] = sha(path)
                selected = early_selection(rows, key)
                reused = None
                if model == "Proposed_local_C":
                    run = path.parent
                    import torch
                    for budget in (20, 50, 100, 200):
                        ck = run / f"best_through{budget}.pt"
                        saved = torch.load(ck, map_location="cpu", weights_only=False)
                        if saved["selected"]["epoch"] == selected["selected_epoch"]:
                            reused = ck
                            break
                else:
                    final_best = max((r for r in rows if r["epoch"] > 0), key=lambda r: (r[key], -r["epoch"]))
                    if final_best["epoch"] == selected["selected_epoch"]:
                        reused = path.parent / ("best.pt" if model == "SMARTBind_retrained" else "checkpoints/projection_best.pt")
                if reused:
                    hashes[str(reused)] = sha(reused)
                entry = dict(model=model, fold=fold, seed=seed, **selected,
                    reference_history=str(path), history_metric=key, reused_checkpoint=str(reused) if reused else None)
                if model == "SMARTBind_retrained":
                    entry["execution_mode"] = "fresh_online_early_stopping"
                    entry["historical_selection_only"] = {k: entry[k] for k in
                        ("selected_epoch", "stop_epoch", "validation_recall100", "reused_checkpoint")}
                    for k in ("selected_epoch", "stop_epoch", "validation_recall100", "reused_checkpoint"):
                        entry[k] = None
                selections.append(entry)
                for patience in (10, 20, 30):
                    sensitivity.append(dict(model=model, fold=fold, seed=seed,
                                            **early_selection(rows, key, patience=patience)))
    inputs = [ROOT / "data/SMRTnet_data.txt", ROOT / "retrieval/runs/local_structure_audit/graphs.pt",
              SMART / "protocol.json", SMART / "cache_verification.json"]
    for fold in range(1, 6):
        inputs.extend([ROOT / f"retrieval/runs/local_features/fold{fold}/features.npz",
                       ROOT / f"retrieval/runs/local_features/fold{fold}/manifest.json",
                       ROOT / f"retrieval/runs/local_cv/test/fold{fold}_test_features.npz",
                       OLD / f"cv{fold}/features.npz",
                       *(ROOT / f"dataset_cv_best/smi_{s}{fold}.txt" for s in ("train", "valid", "test"))])
    code = [Path(__file__), ROOT / "retrieval/retrieval_validation_audit.py", ROOT / "retrieval/run_early_stopping_validation.sh",
            *(ROOT / f"retrieval/{name}.py" for name in ("local_experiment", "local_encoder", "local_graph", "losses", "dataset", "compare_epochs", "cv1_baseline", "cv1_search_objectives", "search_candidates")),
            OTHER / "scripts/train_smartbind_cv.py", OTHER / "scripts/validate_smrtnet_cv.py"]
    hashes.update({str(p): sha(p) for p in inputs + code})
    output.mkdir(parents=True)
    (output / "joblogs").mkdir()
    for model in MODELS:
        (output / model).mkdir()
    (output / "SMARTBind_online").mkdir()
    # Original SMARTBind worker verifies its original protocol and shared cache.
    for name in ("protocol.json", "cache_verification.json", "rnafm_prefix.pt"):
        (output / "SMARTBind_online" / name).symlink_to(SMART / name)
    write_json(output / "protocol.json", dict(status="prepared", patience=20, min_delta=0,
        monitor="validation macro Recall@100", max_epochs=200, exclude_epoch0=True,
        tie_policy="strict improvement; ties count toward patience", restore_best=True,
        design="Proposed models: retrospective sequential replay; SMARTBind: fresh online early stopping",
        limitations="Previously inspected test sets; not a new independent confirmation. Published SMRTnet weights have no retrainable historical trajectory here.",
        selections=selections, input_and_code_sha256=hashes))
    write_csv(output / "validation_patience_sensitivity.csv", sensitivity)
    print({model: sum(s["model"] == model and not s["reused_checkpoint"] for s in selections) for model in MODELS})


def plan_and_selection(output, model, fold, seed):
    plan = read_json(output / "protocol.json")
    for name, expected in plan["input_and_code_sha256"].items():
        if sha(name) != expected:
            raise ValueError(f"Frozen input or implementation changed: {name}")
    selection = next(s for s in plan["selections"] if (s["model"], s["fold"], s["seed"]) == (model, fold, seed))
    return plan, selection


def verify_prefix(actual, reference, metric, stop):
    expected = [r for r in reference if r["epoch"] <= stop]
    if len(expected) != len(actual):
        raise ValueError("Replayed history length differs")
    for a, b in zip(actual, expected):
        if a["epoch"] != b["epoch"] or a[metric] != b[metric]:
            raise ValueError(f"Training prefix differs at epoch {a['epoch']}: {a[metric]} != {b[metric]}")


def require_gpu():
    import torch
    if not os.environ.get("JOB_ID") or not torch.cuda.is_available():
        raise RuntimeError("A scheduled GPU allocation is required")
    torch.set_num_threads(int(os.environ.get("NSLOTS", "2")))
    return torch


def worker_local(output, fold, seed):
    from retrieval import local_experiment as ex
    from retrieval.local_graph import load_cache
    from retrieval.dataset import read_interactions, prepare_interaction_dataset, released_cv_split
    _, selection = plan_and_selection(output, "Proposed_local_C", fold, seed)
    if selection["reused_checkpoint"]:
        return
    torch = require_gpu()
    if torch.cuda.get_device_name() != "NVIDIA RTX 6000 Ada Generation":
        raise ValueError("The local-model prefix requires its original GPU type")
    root = output / "Proposed_local_C" / f"fold{fold}"
    root.mkdir(exist_ok=True)
    args = SimpleNamespace(fold=fold, data=ROOT / "data/SMRTnet_data.txt", epochs=selection["stop_epoch"],
        feature_root=ROOT / "retrieval/runs/local_features", graph_cache=ROOT / "retrieval/runs/local_structure_audit/graphs.pt",
        output_dir=root, device="cuda:0", milestones=[])
    source = read_interactions(args.data)
    prepared, splits = prepare_interaction_dataset(source), released_cv_split(source, fold=fold)
    cache, identity = ex.feature_cache(args, prepared, splits)
    result = ex.train_one(args, "C", seed, cache, identity, splits, load_cache(args.graph_cache, prepared)["graphs"])
    run = root / f"C_seed{seed}"
    verify_prefix(read_json(run / "history.json"), read_json(selection["reference_history"]), "recall@100", selection["stop_epoch"])
    if result["best"]["epoch"] != selection["selected_epoch"]:
        raise ValueError("Local early checkpoint selection differs")
    write_json(run / "prefix_verified.json", dict(status="passed", **selection, job_id=os.environ["JOB_ID"]))


def worker_legacy(output, fold, seed):
    import sys
    sys.path.insert(0, str(OTHER / "scripts"))
    import validate_smrtnet_cv as old
    _, selection = plan_and_selection(output, "Proposed_legacy", fold, seed)
    if selection["reused_checkpoint"]:
        return
    torch = require_gpu()
    if torch.cuda.get_device_name() != "NVIDIA RTX A6000":
        raise ValueError("The legacy prefix requires its original GPU type")
    env = old.modules(ROOT)
    source = env.read_interactions(ROOT / "data/SMRTnet_data.txt")
    splits = env.released_cv_split(source, ROOT / "dataset_cv_best", fold=fold)
    with np.load(OLD / f"cv{fold}/features.npz") as archive:
        rna, compound = archive["rna"].copy(), archive["compound"].copy()
        np.testing.assert_array_equal(archive["compound_ids"], np.arange(341))
    run = output / "Proposed_legacy" / f"cv{fold}/seed{seed}"
    run.mkdir(parents=True, exist_ok=False)
    model = env.original.initialize(256, 128, seed, torch.device("cuda:0"))
    candidates = env.TrainingCandidates(splits.train, len(rna))
    ids, labels = env.base.validation_relevance(splits.validation)
    names = [f"rna_{i:06d}" for i in range(len(rna))]
    rf, cf = torch.from_numpy(rna).cuda(), torch.from_numpy(compound).cuda()
    rna_index = torch.arange(len(rna), device="cuda:0")
    pools = {int(cid): (candidates.positive[int(cid)], candidates.catalogue_negative[int(cid)], []) for cid in candidates.compound_ids}
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    rows, best = [], None
    reference = read_json(selection["reference_history"])["rows"]

    def record(epoch, loss):
        nonlocal best
        model.eval()
        with torch.random.fork_rng(devices=[0]):
            rn = env.project_features(model.rna_projection, rna, 128)
            cp = env.project_features(model.compound_projection, compound[ids], 128)
            metrics, _ = env.evaluate_embeddings(rn, cp, names, labels)
        row = dict(epoch=epoch, train_loss=loss, **metrics)
        for key, value in metrics.items():
            if value != reference[epoch][key]:
                raise ValueError(f"Legacy prefix changed at epoch {epoch}, {key}: {value} != {reference[epoch][key]}")
        rows.append(row)
        if epoch > 0 and (best is None or metrics["recall@100"] > best["recall@100"]):
            best = row
            torch.save(dict(epoch=epoch, rna_projection=model.rna_projection.state_dict(),
                            compound_projection=model.compound_projection.state_dict(), logit_scale=model.logit_scale.detach().cpu()), run / "best.pt")
        write_json(run / "history.json", rows)
        if epoch % 20 == 0:
            print(f"Legacy fold={fold} seed={seed} epoch={epoch} R100={metrics['recall@100']:.6f}", flush=True)

    record(0, None)
    for epoch in range(1, selection["stop_epoch"] + 1):
        order = np.random.default_rng(np.random.SeedSequence([seed, epoch, 11])).permutation(candidates.compound_ids)
        losses = []
        model.train()
        for offset in range(0, len(order), 2):
            cids = order[offset:offset + 2]
            pos, neg = env.batch_masks([pools[int(cid)] for cid in cids], np.arange(len(rna)), torch.device("cuda:0"))
            ci = torch.tensor(cids, dtype=torch.long, device="cuda:0")
            optimizer.zero_grad(set_to_none=True)
            logits = model.scores(model.compound_projection(cf[ci]), model.rna_projection(rf[rna_index]))
            loss = env.base.LOSSES["per_positive"](logits, pos, neg)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            losses.append(float(loss.item()))
        record(epoch, sum(losses) / len(losses))
    verify_prefix(rows, reference, "recall@100", selection["stop_epoch"])
    if best["epoch"] != selection["selected_epoch"]:
        raise ValueError("Legacy early selection differs")
    write_json(run / "prefix_verified.json", dict(status="passed", **selection, job_id=os.environ["JOB_ID"]))


def worker_smart(output, fold, seed):
    import sys
    sys.path.insert(0, str(OTHER / "scripts"))
    import train_smartbind_cv as smart
    _, selection = plan_and_selection(output, "SMARTBind_retrained", fold, seed)
    if selection["reused_checkpoint"] and selection.get("execution_mode") != "fresh_online_early_stopping":
        return
    torch = require_gpu()
    task = (fold - 1) * 3 + SEEDS.index(seed) + 1
    root = output / "SMARTBind_online"
    # Stop the original, unchanged training loop immediately after recording the
    # current validation epoch. No later validation or test values are read.
    class PatienceReached(Exception):
        pass

    original_write = smart.write_json

    def monitor(path, value):
        original_write(path, value)
        if Path(path).name == "progress.json":
            current = early_selection(value["epochs"], "validation_recall100", patience=20)
            if current["stop_epoch"] - current["selected_epoch"] >= 20:
                raise PatienceReached()

    smart.write_json = monitor
    try:
        smart.worker(SimpleNamespace(output=root, task=task, epochs=200))
    except PatienceReached:
        pass
    finally:
        smart.write_json = original_write
    run = root / f"cv{fold}/seed{seed}"
    actual = read_json(run / "progress.json")["epochs"]
    current = early_selection(actual, "validation_recall100", patience=20)
    selection = dict(model="SMARTBind_retrained", fold=fold, seed=seed, **current,
                     reused_checkpoint=None, execution_mode="fresh_online_early_stopping")
    # Freeze before loading this fold's test relevance.
    write_json(run / "early_selection.json", selection)
    model = smart.fresh_model(seed)
    saved = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
    if saved["epoch"] != selection["selected_epoch"]:
        raise ValueError("SMARTBind online early selection differs")
    smart.restore(model, saved["state"])
    cache = smart.load_cache(root, torch)
    scores = smart.full_scores(model, cache["prefix"].cuda(), cache["fp2"].cuda(), cache["expand"].cuda(), torch)
    val_ids, truth = smart.relevance(fold, "validation")
    if smart.val_recall(scores, val_ids, truth) != current["validation_recall100"]:
        raise ValueError("SMARTBind early checkpoint validation replay differs")
    model.eval()
    with torch.no_grad():
        for sid in (0, 1, 2000):
            full = model.inference_single_rna(cache["sequences"][sid])
            cached = model.rna_featurizer(smart.last_features(model, cache["prefix"][sid:sid+1].cuda()))
            torch.testing.assert_close(full, cached, atol=3e-5, rtol=3e-4)
    write_json(run / "checkpoint_verified.json", dict(status="passed", **selection,
        checkpoint_sha256=sha(run / "best.pt"), full_forward_probes_verified=True,
        gpu_name=torch.cuda.get_device_name(), job_id=os.environ["JOB_ID"]))
    ids, _ = smart.relevance(fold, "test")
    np.savez_compressed(run / "test.npz", scores=scores[ids], compound_ids=np.array(ids))
    write_json(run / "test_scores_verified.json", dict(status="passed", sha256=sha(run / "test.npz")))


def collect(output):
    import torch
    from retrieval import local_experiment as ex
    from retrieval.local_encoder import LocalBiEncoder
    from retrieval.local_graph import DenseGraphs, load_cache
    from retrieval.cv1_baseline import validation_relevance
    from retrieval.dataset import read_interactions, prepare_interaction_dataset, released_cv_split
    from retrieval.compare_epochs import evaluate_embeddings, project_features
    from retrieval.cv1_search_objectives import initialize
    plan = read_json(output / "protocol.json")
    for name, expected in plan["input_and_code_sha256"].items():
        if sha(name) != expected:
            raise ValueError(f"Frozen file changed: {name}")
    data = catalogue()
    source = read_interactions(ROOT / "data/SMRTnet_data.txt")
    graphs = DenseGraphs.from_graphs(load_cache(ROOT / "retrieval/runs/local_structure_audit/graphs.pt", prepare_interaction_dataset(source))["graphs"])
    rows, verifications = [], []
    for selection in plan["selections"]:
        model, fold, seed = selection["model"], selection["fold"], selection["seed"]
        reused = selection["reused_checkpoint"]
        splits = released_cv_split(source, fold=fold)
        if model == "SMARTBind_retrained":
            run = output / "SMARTBind_online" / f"cv{fold}/seed{seed}"
            selection = read_json(run / "early_selection.json")
            verified = read_json(run / "checkpoint_verified.json")
            if verified["status"] != "passed" or sha(run / "test.npz") != read_json(run / "test_scores_verified.json")["sha256"]:
                raise ValueError("Unverified SMARTBind online checkpoint")
            ckpath = run / "best.pt"
            assert sha(ckpath) == verified["checkpoint_sha256"]
            ck = torch.load(ckpath, map_location="cpu", weights_only=False)
            assert ck["epoch"] == selection["selected_epoch"]
            with np.load(run / "test.npz") as cache:
                scores, ids = cache["scores"].copy(), cache["compound_ids"].tolist()
        elif model == "Proposed_legacy":
            run = output / model / f"cv{fold}/seed{seed}"
            if not reused and read_json(run / "prefix_verified.json")["status"] != "passed":
                raise ValueError("Unverified legacy prefix")
            ckpath = Path(reused) if reused else run / "best.pt"
            ck = torch.load(ckpath, map_location="cpu", weights_only=False)
            assert ck["epoch"] == selection["selected_epoch"]
            net = initialize(256, 128, seed, torch.device("cpu")).eval()
            net.rna_projection.load_state_dict(ck["rna_projection"])
            net.compound_projection.load_state_dict(ck["compound_projection"])
            with np.load(OLD / f"cv{fold}/features.npz") as cache:
                rna, compound = cache["rna"].copy(), cache["compound"].copy()
            rn = project_features(net.rna_projection, rna, 128)
            val_ids, val_truth = validation_relevance(splits.validation)
            val = project_features(net.compound_projection, compound[val_ids], 128)
            metrics, _ = evaluate_embeddings(rn, val, [f"rna_{i:06d}" for i in range(len(rn))], val_truth)
            if metrics["recall@100"] != selection["validation_recall100"]:
                raise ValueError("Legacy CPU validation reload changed recall")
            ids = data["splits"][fold]["test"]
            scores = project_features(net.compound_projection, compound[ids], 128) @ rn.T
        else:
            run = output / model / f"fold{fold}/C_seed{seed}"
            if not reused and read_json(run / "prefix_verified.json")["status"] != "passed":
                raise ValueError("Unverified local prefix")
            ckpath = Path(reused) if reused else run / "best.pt"
            ck = torch.load(ckpath, map_location="cpu", weights_only=False)
            assert ck["selected"]["epoch"] == selection["selected_epoch"]
            net = LocalBiEncoder(seed=seed, condition="C").eval()
            net.load_state_dict(ck["state_dict"], strict=True)
            with np.load(ROOT / f"retrieval/runs/local_features/fold{fold}/features.npz") as cache:
                rf, cf = torch.from_numpy(cache["rna"].copy()), torch.from_numpy(cache["compound"].copy())
                positions = {int(cid): i for i, cid in enumerate(cache["compound_ids"])}
            val_ids, val_truth = validation_relevance(splits.validation)
            rn, cp = ex.embeddings(net, rf, cf[[positions[cid] for cid in val_ids]], graphs)
            metrics, _ = evaluate_embeddings(rn, cp, [f"rna_{i:06d}" for i in range(len(rn))], val_truth)
            if metrics["recall@100"] != selection["validation_recall100"]:
                raise ValueError("Local CPU validation reload changed recall")
            vectors = output / model / f"fold{fold}_seed{seed}_selected_rna.npz"
            np.savez_compressed(vectors, rna=rn)
            scores, ids = local_scores(ckpath, vectors, ROOT / f"retrieval/runs/local_cv/test/fold{fold}_test_features.npz")
        if ids != data["splits"][fold]["test"]:
            raise ValueError("Early test query IDs differ")
        rows.extend(score_rows(scores, ids, data, model, fold, seed, "early_patience20"))
        verifications.append(dict(**selection, status="passed", checkpoint_sha256=sha(ckpath)))
        print(f"Verified {model} fold={fold} seed={seed} selected={selection['selected_epoch']} stop={selection['stop_epoch']}", flush=True)
    report = output / "report"
    report.mkdir(exist_ok=False)
    summary, per_run = aggregate(rows)
    write_csv(report / "query_metrics.csv", rows)
    write_csv(report / "summary.csv", summary)
    write_csv(report / "seed_metrics.csv", per_run)
    write_json(report / "summary.json", summary)
    write_json(report / "verification.json", dict(status="passed", runs=verifications,
        test_policy="continuing comparison on previously inspected test compounds", protocol_sha256=sha(output / "protocol.json")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "worker-local", "worker-legacy", "worker-smart", "collect"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--task", type=int)
    args = parser.parse_args()
    output = args.output.resolve()
    if args.command in ("prepare", "collect"):
        return (prepare if args.command == "prepare" else collect)(output)
    task = args.task if args.task is not None else int(os.environ["SGE_TASK_ID"])
    if not 1 <= task <= 15:
        raise ValueError("Expected task 1..15")
    fold, seed = (task - 1) // 3 + 1, SEEDS[(task - 1) % 3]
    {"worker-local": worker_local, "worker-legacy": worker_legacy, "worker-smart": worker_smart}[args.command](output, fold, seed)


if __name__ == "__main__":
    main()
