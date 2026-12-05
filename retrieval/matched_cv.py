"""Same labelled SMRTnet interaction rows for five methods and all CV folds."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import os
import pickle
from types import SimpleNamespace
from pathlib import Path
import subprocess
import time

import numpy as np

from retrieval.comparator_experiment import DEFAULT_ROOT as COMPARATORS, dump, job_required, metrics, seed_all
from retrieval.retrieval_validation_audit import ROOT, OTHER, SEEDS, catalogue, early_selection, read_json, sha, write_csv

DEFAULT = ROOT / "retrieval/runs/matched_training_cv_20261126_r3"
MOLFORMER = ROOT / "LM_Mol/pretrained/checkpoints/N-Step-Checkpoint_3_30000.ckpt"
SCRIPT = ROOT / "retrieval/run_matched_cv.sh"
TASKS = tuple((fold, seed) for fold in range(1, 6) for seed in SEEDS)
NEW = ("smrtnet", "smartbind", "model_c")
REUSED = ("rnasmol", "deeprna")
METHODS = NEW + REUSED
FIELDS = ("recall100", "precision100", "hit100", "recall500", "mrr500")
MAX_EPOCHS = 200


def rows_for(data, fold):
    ci = {s: i for i, s in enumerate(data["compounds"])}
    ri = {r: i for i, r in enumerate(data["rnas"])}
    train = set(data["splits"][fold]["train"])
    return np.array([(ci[s], ri[q, t], int(y)) for s, q, t, y in data["rows"] if ci[s] in train],
                    dtype=np.int64)


def inventory(pairs):
    return dict(positive=int((pairs[:, 2] == 1).sum()), negative=int((pairs[:, 2] == 0).sum()),
                rows=len(pairs), compounds=len(np.unique(pairs[:, 0])))


def extract_molformer(root):
    """Copy tensors from the bundled checkpoint, ignoring legacy callback metadata."""
    import torch

    class LegacyCallback:
        pass

    allowed = {
        ("torch._utils", "_rebuild_tensor_v2"),
        ("collections", "OrderedDict"),
        ("numpy.core.multiarray", "_reconstruct"),
        ("numpy", "ndarray"), ("numpy", "dtype"), ("_codecs", "encode"),
    }

    class CheckpointUnpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if (module, name) == ("pytorch_lightning.callbacks.model_checkpoint", "ModelCheckpoint"):
                return LegacyCallback
            if (module, name) in allowed or (module == "torch" and name.endswith("Storage")):
                return super().find_class(module, name)
            raise pickle.UnpicklingError(f"Unexpected checkpoint global: {module}.{name}")

    path = root / "molformer_state.pt"
    if path.is_file():
        return path
    legacy = SimpleNamespace(__name__="legacy_molformer", Unpickler=CheckpointUnpickler)
    state = torch.load(MOLFORMER, map_location="cpu", pickle_module=legacy)["state_dict"]
    if (not state or not all(isinstance(v, torch.Tensor) for v in state.values()) or
            not all(any(k.startswith(prefix) for k in state) for prefix in ("blocks.", "tok_emb.", "lang_model."))):
        raise ValueError("Unexpected MolFormer checkpoint contents")
    temporary = path.with_suffix(".tmp")
    torch.save({"state_dict": state}, temporary)
    temporary.replace(path)
    return path


def freeze(root):
    if (root / "protocol.json").exists():
        check(root)
        return
    root.mkdir(parents=True, exist_ok=True)
    (root / "logs").mkdir(exist_ok=True)
    data = catalogue()
    prior = read_json(COMPARATORS / "protocol.json")
    verified_path = ROOT / "reports/comparator_validation_20261116/verification.json"
    verified = read_json(verified_path)
    assert verified["protocol_sha256"] == sha(COMPARATORS / "protocol.json")
    assert prior["seeds"] == list(SEEDS) and prior["folds"] == list(range(1, 6))
    assert prior["selection"] == {"metric": "validation macro Recall@100", "patience": 20, "min_delta": 0,
                                 "max_epochs": MAX_EPOCHS, "ties": "earliest", "epoch0_excluded": True}
    data_sources = [ROOT / "data/SMRTnet_data.txt", *sorted((ROOT / "dataset_cv_best").glob("smi_*.txt"))]
    for path in data_sources:
        if sha(path) != prior["inputs"][str(path)]:
            raise ValueError(f"Comparator training input changed: {path}")
    folds = {}
    for fold in range(1, 6):
        pairs = rows_for(data, fold)
        expected_counts = Counter(y for _, _, y in pairs)
        assert expected_counts[0] == 2 * expected_counts[1]
        assert len(np.unique(pairs[:, :2], axis=0)) == len(pairs)
        path = root / f"cv{fold}_training.tsv"
        with path.open("w", newline="") as handle:
            writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
            writer.writerow(("CompoundID", "RNAID", "Label"))
            writer.writerows(pairs)
        folds[str(fold)] = dict(**inventory(pairs), dataset_sha256=sha(path), filename=path.name)
    references = {}
    for method in REUSED:
        assert verified["methods"][method]["complete_runs"] == 15
        assert verified["methods"][method]["status"] == "passed"
        for fold, seed in TASKS:
            directory = COMPARATORS / method / f"cv{fold}/seed{seed}"
            summary = read_json(directory / "summary.json")
            scores = directory / "test_scores.npz"
            assert summary["test_scores_sha256"] == sha(scores)
            assert (summary["status"], summary["fold"], summary["seed"]) == ("passed", fold, seed)
            references[f"{method}/{fold}/{seed}"] = dict(
                scores=str(scores), sha256=summary["test_scores_sha256"], source_summary=str(directory / "summary.json"),
                source_summary_sha256=sha(directory / "summary.json"))
    assets = ROOT / "model_distribution/rna_compound_model_epoch20_v1_r2/assets"
    small_files = [Path(__file__), SCRIPT, ROOT / "retrieval/matched_cv_models.py", verified_path,
                   ROOT / "retrieval/encoders.py", ROOT / "retrieval/reranker.py", ROOT / "retrieval/losses.py",
                   ROOT / "retrieval/local_encoder.py", ROOT / "retrieval/local_graph.py",
                   ROOT / "retrieval/comparator_experiment.py", ROOT / "retrieval/retrieval_validation_audit.py",
                   OTHER / "scripts/train_smartbind_cv.py", assets / "model_config.json", assets / "mol_vocab.txt",
                   ROOT / "LM_RNA/parameters.json/config.json", COMPARATORS / "protocol.json", *data_sources]
    large_files = {
        "smrtnet": [*sorted((ROOT / "LM_RNA/model_state_dict").glob("*/*/LMmodel.pt")),
                    MOLFORMER, extract_molformer(root)],
        "model_c": [ROOT / "retrieval/runs/local_structure_audit/graphs.pt"],
    }
    assert len(large_files["smrtnet"]) == 3
    dump(root / "protocol.json", dict(
        folds=folds, seeds=list(SEEDS), models=list(METHODS), test_queries=207, rna_candidates=6129,
        selection="max 200 epochs, validation macro Recall@100, patience 20, earliest tie",
        aggregation="test macro query mean, mean of seeds within fold, equal fold mean",
        pair_definition="Original 0/1 rows of each train compound; unknown pairs excluded from every training loss",
        model_c="Model C per-positive contrastive loss; frozen features from corresponding newly trained SMRTnet fold/seed",
        smrtnet="Native full architecture, base RNASwan/MolFormer pretrained weights, weighted BCE, Adam and 100-epoch original warmup",
        smartbind="SMARTBind RNA-FM and ligand branches, cosine BCE on fixed pairs, no generated decoys",
        reuse="Previously verified RNAsmol and DeepRNA-DTI trained on the identical pair rows and CV selection rule",
        inputs={str(p): sha(p) for p in small_files},
        large_inputs={k: {str(p): sha(p) for p in files} for k, files in large_files.items()},
        references=references))
    print("Frozen labelled rows and verified 30 reusable results.", flush=True)


def check(root, method=None):
    protocol = read_json(root / "protocol.json")
    for name, digest in {**protocol["inputs"], **protocol["large_inputs"].get(method, {})}.items():
        if sha(name) != digest:
            raise ValueError(f"Frozen input changed: {name}")
    for fold in protocol["folds"].values():
        if sha(root / fold["filename"]) != fold["dataset_sha256"]:
            raise ValueError(f"Frozen training set changed: {fold['filename']}")
    return protocol


def run(root, method, task, pilot=False):
    import socket
    import torch
    from retrieval.matched_cv_models import ModelC, SMARTBind, SMRTnet

    job_required(gpu=True)
    protocol = check(root, method)
    fold, seed = TASKS[task - 1]
    split = catalogue()
    ids = split["splits"][fold]
    info = protocol["folds"][str(fold)]
    pairs = np.loadtxt(root / info["filename"], dtype=np.int64, skiprows=1, delimiter="\t")
    np.testing.assert_array_equal(pairs, rows_for(split, fold))
    if inventory(pairs) != {k: info[k] for k in inventory(pairs)}:
        raise ValueError("Training counts disagree with the manifest")
    if not pilot:
        record = read_json(root / "pilot" / method / "summary.json")
        if record["status"] != "passed" or record["protocol_sha256"] != sha(root / "protocol.json"):
            raise ValueError("Expected a successful one-epoch GPU pilot")
    out = root / ("pilot" if pilot else f"cv{fold}/seed{seed}") / method
    if (out / "summary.json").is_file():
        return
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = out / "best.pt"
    history = []
    best, selected = -np.inf, 0
    seed_all(seed)

    if method == "smrtnet":
        trainer = SMRTnet(split, pairs, seed, out / "features.npz", root / "molformer_state.pt")
    elif method == "smartbind":
        trainer = SMARTBind(split, pairs, seed)
    else:
        source = out.parent / "smrtnet"
        record = read_json(source / "summary.json")
        if (record["status"] != "passed" or (record["fold"], record["seed"]) != (fold, seed)
                or record["dataset_sha256"] != info["dataset_sha256"]
                or record["protocol_sha256"] != sha(root / "protocol.json")
                or record["features_sha256"] != sha(source / "features.npz")):
            raise ValueError("Model C requires verified same-fold, same-seed SMRTnet features")
        trainer = ModelC(split, pairs, seed, source / "features.npz")
    started = time.monotonic()
    for epoch in range(1, (1 if pilot else MAX_EPOCHS) + 1):
        tick = time.monotonic()
        loss, positive, negative = trainer.epoch(epoch)
        if (positive, negative) != (info["positive"], info["negative"]):
            raise ValueError("The epoch used a different number of positive or negative training rows")
        if not np.isfinite(loss):
            raise ValueError("Nonfinite training loss")
        values = trainer.score(ids["validation"], verify=epoch == 1)
        current = metrics(values, ids["validation"], split)[0]["recall100"]
        if current > best:
            best, selected = current, epoch
            path = checkpoint.with_suffix(".tmp")
            torch.save(trainer.model.state_dict(), path)
            path.replace(checkpoint)
        row = dict(epoch=epoch, train_loss=loss, validation_recall100=current,
                   positive=positive, negative=negative, seconds=time.monotonic() - tick)
        history.append(row)
        dump(out / "history.json", history)
        print(f"{method} CV{fold} seed={seed} {row}", flush=True)
        if epoch - selected >= 20:
            break
    rule = early_selection(history, "validation_recall100")
    if rule["selected_epoch"] != selected or rule["stop_epoch"] != epoch:
        raise ValueError("Checkpoint selection disagrees with saved training history")
    trainer.model.load_state_dict(torch.load(checkpoint, map_location="cuda", weights_only=True), strict=True)
    if method == "smrtnet":
        replay = trainer.score(ids["validation"], verify=True, save_features=True)
    else:
        replay = trainer.score(ids["validation"], verify=True)
    if metrics(replay, ids["validation"], split)[0]["recall100"] != best:
        raise ValueError("Checkpoint failed to replay its validation metric")
    summary = dict(status="passed", method=method, fold=fold, seed=seed, **rule,
                   dataset_sha256=info["dataset_sha256"], protocol_sha256=sha(root / "protocol.json"),
                   checkpoint_sha256=sha(checkpoint), job_id=os.environ["JOB_ID"], host=socket.gethostname(),
                   gpu=torch.cuda.get_device_name(), elapsed_seconds=time.monotonic() - started)
    if method == "smrtnet":
        summary["features_sha256"] = sha(out / "features.npz")
    if not pilot:
        scores = out / "test_scores.npz"
        np.savez_compressed(scores, scores=trainer.score(ids["test"]), compound_ids=ids["test"],
                            rna_ids=np.arange(protocol["rna_candidates"]))
        summary["scores_sha256"] = sha(scores)
    dump(out / "summary.json", summary)


def collect(root):
    protocol = check(root)
    data = catalogue()
    per_seed = []
    missing = []
    for method in METHODS:
        for fold, seed in TASKS:
            fold_info = protocol["folds"][str(fold)]
            if method in REUSED:
                item = protocol["references"][f"{method}/{fold}/{seed}"]
                path, expected = Path(item["scores"]), item["sha256"]
                if sha(item["source_summary"]) != item["source_summary_sha256"]:
                    raise ValueError(f"Reused run provenance changed: {item['source_summary']}")
            else:
                out = root / f"cv{fold}/seed{seed}" / method
                if not (out / "summary.json").exists():
                    missing.append(dict(method=method, fold=fold, seed=seed))
                    continue
                item = read_json(out / "summary.json")
                if item["status"] != "passed" or item["dataset_sha256"] != fold_info["dataset_sha256"]:
                    raise ValueError(f"Run used a different training set: {out}")
                if item["protocol_sha256"] != sha(root / "protocol.json"):
                    raise ValueError(f"Run used a different protocol: {out}")
                if sha(out / "best.pt") != item["checkpoint_sha256"]:
                    raise ValueError(f"Checkpoint changed: {out}")
                path, expected = out / "test_scores.npz", item["scores_sha256"]
            if sha(path) != expected:
                raise ValueError(f"Test scores changed: {path}")
            with np.load(path) as result:
                ids = result["compound_ids"].tolist()
                assert ids == data["splits"][fold]["test"]
                np.testing.assert_array_equal(result["rna_ids"], np.arange(protocol["rna_candidates"]))
                values = metrics(result["scores"], ids, data)[0]
            per_seed.append(dict(method=method, fold=fold, seed=seed, positive=fold_info["positive"],
                                 negative=fold_info["negative"], **{k: values[k] for k in FIELDS}))
    write_csv(root / "per_seed.csv", per_seed)
    per_fold = []
    aggregated = []
    for method in METHODS:
        for fold in range(1, 6):
            take = [r for r in per_seed if (r["method"], r["fold"]) == (method, fold)]
            if len(take) == len(SEEDS):
                per_fold.append(dict(method=method, fold=fold, **{k: float(np.mean([r[k] for r in take])) for k in FIELDS}))
        take = [r for r in per_fold if r["method"] == method]
        if len(take) == 5:
            aggregated.append(dict(method=method, **{k: float(np.mean([r[k] for r in take])) for k in FIELDS}))
    write_csv(root / "per_fold.csv", per_fold)
    write_csv(root / "summary.csv", aggregated)
    dump(root / "status.json", dict(status="partial" if missing else "complete", missing=missing,
                                    completed_runs=len(per_seed), expected_runs=len(METHODS) * len(TASKS),
                                    verified_reused_runs=len(REUSED) * len(TASKS), results=aggregated))
    print(f"Verified {len(per_seed)}/{len(METHODS) * len(TASKS)} runs.", flush=True)


def submit(root, stage):
    check(root)
    path = root / "jobs.json"
    jobs = read_json(path) if path.is_file() else {}

    def job(name, arguments, *, hold=None, aligned=None, array=False, concurrency=1, hours=8, gpu=True):
        if name in jobs:
            return jobs[name]["job_id"]
        resources = f"mem_req=8g,h_vmem=32g,h_rt={hours}:00:00"
        if gpu:
            resources += ",gpu=1"
        command = ["qsub", "-terse", "-cwd", "-N", f"matched_{name}", "-q", "h.q" if gpu else "tsmall",
                   "-pe", "OpenMP", "2", "-l", resources, "-j", "y", "-o", str(root / "logs")]
        if hold:
            command += ["-hold_jid", hold]
        if aligned:
            command += ["-hold_jid_ad", aligned]
        if array:
            command += ["-t", "1-15", "-tc", str(concurrency)]
        command += [str(SCRIPT), *arguments, "--root", str(root)]
        answer = subprocess.check_output(command, cwd=ROOT, text=True).strip()
        job_id = answer.split(".")[0]
        if not job_id.isdecimal():
            raise ValueError(f"Scheduler returned invalid job ID: {answer!r}")
        jobs[name] = dict(job_id=job_id, command=command, response=answer)
        dump(path, jobs)
        print(name, answer, flush=True)
        return job_id

    if stage == "pilot":
        smrt = job("pilot_smrtnet", ["pilot", "smrtnet"])
        job("pilot_smartbind", ["pilot", "smartbind"])
        job("pilot_model_c", ["pilot", "model_c"], hold=smrt)
    else:
        for method in NEW:
            info = read_json(root / "pilot" / method / "summary.json")
            if info["status"] != "passed" or info["protocol_sha256"] != sha(root / "protocol.json"):
                raise ValueError(f"Unverified GPU pilot: {method}")
        smrt = job("smrtnet", ["train", "smrtnet"], array=True, concurrency=2, hours=168)
        smart = job("smartbind", ["train", "smartbind"], array=True, hours=24)
        model = job("model_c", ["train", "model_c"], aligned=smrt, array=True, hours=24)
        job("collect", ["collect"], hold=",".join((smrt, smart, model)), hours=2, gpu=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "pilot", "train", "collect", "submit-pilot", "submit-train"))
    parser.add_argument("method", choices=NEW, nargs="?")
    parser.add_argument("--root", type=Path, default=DEFAULT)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.action == "prepare":
        freeze(root)
        collect(root)
    elif args.action.startswith("submit-"):
        submit(root, args.action.removeprefix("submit-"))
    elif args.action == "collect":
        collect(root)
    else:
        task = os.environ.get("SGE_TASK_ID", "")
        run(root, args.method, int(task) if task.isdecimal() else 1, pilot=args.action == "pilot")
