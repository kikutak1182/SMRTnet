"""Compare CV1 methods trained over the full shared RNA candidate catalogue."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import time

import numpy as np

from retrieval.comparator_experiment import dump, job_required, metrics, seed_all
from retrieval.matched_cv import DEFAULT as MATCHED, FIELDS, MAX_EPOCHS, rows_for
from retrieval.retrieval_validation_audit import ROOT, OTHER, SEEDS, catalogue, early_selection, local_scores, read_json, sha, write_csv
from retrieval.reverse_retrieval import source_entry

DEFAULT = ROOT / "retrieval/runs/catalogue_training_cv1_20261126"
SCRIPT = ROOT / "retrieval/run_catalogue_cv.sh"
METHODS = ("smrtnet", "smartbind", "rnasmol", "deeprna")
FOLD = 1
COMPOUND_BATCH = 16
RNA_BATCH = 128


def candidates(data):
    ids = np.asarray(data["splits"][FOLD]["train"])
    labels = np.zeros((len(ids), len(data["rnas"])), dtype=bool)
    for i, cid in enumerate(ids):
        labels[i, sorted(data["positive"][cid])] = True
    if labels.shape != (237, 6129) or int(labels.sum()) != 6592:
        raise ValueError("Unexpected CV1 candidate inventory")
    return ids, labels


def blocks(compounds, rnas, seed, epoch):
    rng = np.random.default_rng(np.random.SeedSequence([seed, epoch, 19]))
    compound_order, rna_order = (rng.permutation(n) for n in (compounds, rnas))
    for c in range(0, compounds, COMPOUND_BATCH):
        # Vary block membership between epochs, and visit each labelled pair once.
        for r in range(0, rnas, RNA_BATCH):
            yield compound_order[c:c + COMPOUND_BATCH], rna_order[r:r + RNA_BATCH]


def prepare(root):
    if (root / "protocol.json").exists():
        check(root)
        return
    (root / "logs").mkdir(parents=True, exist_ok=True)
    data = catalogue()
    ids, labels = candidates(data)
    pos, neg = int(labels.sum()), int(labels.size - labels.sum())
    counts = np.zeros_like(labels, dtype=np.uint8)
    for c, r in blocks(*labels.shape, SEEDS[0], 1):
        counts[np.ix_(c, r)] += 1
    if not (counts == 1).all():
        raise ValueError("A full sweep must visit each compound/RNA pair exactly once")
    path = root / "candidates.npz"
    np.savez_compressed(path, compound_ids=ids, rna_ids=np.arange(labels.shape[1]), positive=labels)
    manifest = read_json(MATCHED / "protocol.json")
    files = {Path(__file__), SCRIPT, path, ROOT / "retrieval/catalogue_cv_models.py",
             ROOT / "retrieval/matched_cv_models.py", ROOT / "retrieval/matched_cv.py",
             ROOT / "retrieval/retrieval_validation_audit.py", ROOT / "retrieval/comparator_experiment.py",
             ROOT / "retrieval/encoders.py", ROOT / "retrieval/reranker.py",
             ROOT / "retrieval/comparator_models.py", OTHER / "scripts/train_smartbind_cv.py"}
    frozen = {str(p): sha(p) for p in files}
    shared = [ROOT / "data/SMRTnet_data.txt", *(ROOT / f"dataset_cv_best/smi_{s}1.txt" for s in ("train", "valid", "test"))]
    for p in shared:
        digest = sha(p)
        if manifest["inputs"][str(p)] != digest:
            raise ValueError(f"Changed shared input: {p}")
        frozen[str(p)] = digest
    reference = {str(seed): source_entry("model_c", FOLD, seed) for seed in SEEDS}
    reference_files = {p: sha(p) for run in reference.values() for p in run.values()}
    known_zero = sum(len(data["label0"].get(cid, ())) for cid in ids)
    dump(root / "protocol.json", dict(
        fold=FOLD, seeds=list(SEEDS), compounds=int(len(ids)), rnas=int(labels.shape[1]), test_compounds=49,
        total=int(labels.size), positive=pos, negative=neg, original_label0=known_zero,
        unlabelled_in_negative=neg - known_zero, learned_methods=list(METHODS),
        objective="Class-balanced BCE on all original positives and all other compound/RNA pair candidates",
        weights={"positive": labels.size / (2 * pos), "negative": labels.size / (2 * neg)},
        batching="Shuffled compound/RNA tiles each epoch. Encode each input once within a tile and reuse it across pairs.",
        blocks=dict(compounds=COMPOUND_BATCH, rna=RNA_BATCH, covers_all_pairs_each_epoch=True),
        model_notes={
            "smrtnet": "Train full architecture from the original pretrained language models.",
            "smartbind": "Train its cosine score on fixed pairs, with no extra sampled decoys.",
            "rnasmol": "Train the official encoders and the connected classifier; RNAfold, no augmentation.",
            "deeprna": "No Binding Site. Frozen RNA-FM/Mole-BERT run in evaluation mode so their outputs can be reused; train their projection and interaction layers.",
            "model_c": "Reuse existing all-catalogue per-positive training. The frozen upstream SMRTnet checkpoint and ranking loss are the existing reference conditions.",
        },
        checkpoint=dict(metric="validation macro Recall@100", patience=20, max_epochs=MAX_EPOCHS, ties="earliest"),
        inputs=frozen, smrtnet_weights=manifest["large_inputs"]["smrtnet"],
        references=reference, reference_files=reference_files))
    print(f"CV1 total={labels.size:,} positive={pos:,} negative={neg:,} label0={known_zero:,}", flush=True)


def check(root, method=None):
    plan = read_json(root / "protocol.json")
    inputs = plan["inputs"]
    if method == "smrtnet":
        inputs = {**inputs, **plan["smrtnet_weights"]}
    for path, digest in inputs.items():
        if sha(path) != digest:
            raise ValueError(f"Frozen input changed: {path}")
    return plan


def run(root, method, seed, pilot):
    import torch
    from retrieval.catalogue_cv_models import CatalogueLoss, build

    job_required(gpu=True)
    plan = check(root, method)
    data = catalogue()
    compounds, labels = candidates(data)
    with np.load(root / "candidates.npz") as fixed:
        np.testing.assert_array_equal(compounds, fixed["compound_ids"])
        np.testing.assert_array_equal(np.arange(labels.shape[1]), fixed["rna_ids"])
        np.testing.assert_array_equal(labels, fixed["positive"])
    digest = sha(root / "protocol.json")
    if not pilot:
        check_pilot = read_json(root / "pilot" / method / "summary.json")
        if check_pilot["status"] != "passed" or check_pilot["protocol_sha256"] != digest:
            raise ValueError(f"Full sweep pilot is required for {method}")
    out = root / ("pilot" if pilot else f"seed{seed}") / method
    out.mkdir(parents=True, exist_ok=True)
    if (out / "summary.json").is_file():
        return
    seed_all(seed)
    trainer = build(method, data, rows_for(data, FOLD), seed, out, MATCHED / "molformer_state.pt")
    threshold = CatalogueLoss(plan["positive"], plan["negative"])
    targets = torch.as_tensor(labels, device="cuda")
    history, best, chosen = [], -np.inf, 0
    split = data["splits"][FOLD]
    checkpoint = out / "best.pt"
    for epoch in range(1, (1 if pilot else MAX_EPOCHS) + 1):
        start = time.monotonic()
        trainer.begin()
        total = torch.zeros((), device="cuda")
        positives = torch.zeros((), dtype=torch.int64, device="cuda")
        rows = 0
        for step, (c, r) in enumerate(blocks(*labels.shape, seed, epoch), 1):
            y = targets[c[:, None], r[None, :]]
            total += trainer.block(compounds[c], r, y, threshold)
            positives += y.sum()
            rows += y.numel()
            if step % 100 == 0:
                print(f"{method} seed={seed} epoch={epoch} tiles={step} rows={rows:,}", flush=True)
        trainer.end()
        pos, neg = int(positives), rows - int(positives)
        if (pos, neg) != (plan["positive"], plan["negative"]):
            raise ValueError(f"Incorrect number of consumed training pairs: {pos}/{neg}")
        loss = float(total / rows)
        if not np.isfinite(loss):
            raise ValueError("Nonfinite training loss")
        scores = trainer.score(split["validation"], verify=True)
        recall = metrics(scores, split["validation"], data)[0]["recall100"]
        if recall > best:
            best, chosen = recall, epoch
            temp = checkpoint.with_suffix(".tmp")
            torch.save(trainer.model.state_dict(), temp)
            temp.replace(checkpoint)
        row = dict(epoch=epoch, positive=pos, negative=neg, training_loss=loss, validation_recall100=recall,
                   seconds=time.monotonic() - start, peak_gpu_bytes=torch.cuda.max_memory_allocated())
        history.append(row)
        dump(out / "history.json", history)
        print(f"{method} seed={seed} {row}", flush=True)
        if epoch - chosen >= 20:
            break
    selection = early_selection(history, "validation_recall100")
    if (selection["selected_epoch"], selection["stop_epoch"]) != (chosen, epoch):
        raise ValueError("Early-stopping replay mismatch")
    trainer.model.load_state_dict(torch.load(checkpoint, map_location="cuda", weights_only=True), strict=True)
    if hasattr(trainer, "adapter"):
        trainer.adapter.invalidate()
    replay = trainer.score(split["validation"], verify=True)
    if metrics(replay, split["validation"], data)[0]["recall100"] != best:
        raise ValueError("Reloaded checkpoint did not reproduce the selected validation recall")
    report = dict(status="passed", fold=FOLD, seed=seed, method=method, **selection, positive=pos, negative=neg,
                  protocol_sha256=digest, checkpoint_sha256=sha(checkpoint), job_id=os.environ["JOB_ID"],
                  gpu=torch.cuda.get_device_name())
    if not pilot:
        scores = out / "test_scores.npz"
        test = trainer.score(split["test"])
        np.savez_compressed(scores, scores=test, compound_ids=split["test"], rna_ids=np.arange(plan["rnas"]))
        report["scores_sha256"] = sha(scores)
    dump(out / "summary.json", report)


def collect(root):
    plan = check(root)
    data = catalogue()
    expected_ids = data["splits"][FOLD]["test"]
    digest = sha(root / "protocol.json")
    for p, value in plan["reference_files"].items():
        if sha(p) != value:
            raise ValueError(f"Model C reference artifact changed: {p}")
    rows, missing = [], []
    for method in (*METHODS, "model_c"):
        for seed in SEEDS:
            if method == "model_c":
                reference = plan["references"][str(seed)]
                scores, ids = local_scores(reference["checkpoint"], reference["rna"], reference["compound"])
            else:
                directory = root / f"seed{seed}" / method
                path = directory / "summary.json"
                if not path.is_file():
                    missing.append(dict(method=method, seed=seed))
                    continue
                item = read_json(path)
                score_path = directory / "test_scores.npz"
                if ((item["status"], item["method"], item["seed"], item["positive"], item["negative"]) !=
                    ("passed", method, seed, plan["positive"], plan["negative"]) or item["protocol_sha256"] != digest
                        or sha(score_path) != item["scores_sha256"] or sha(directory / "best.pt") != item["checkpoint_sha256"]):
                    raise ValueError(f"Unverified training/test output: {directory}")
                with np.load(score_path) as saved:
                    np.testing.assert_array_equal(saved["rna_ids"], np.arange(plan["rnas"]))
                    scores, ids = saved["scores"], saved["compound_ids"].tolist()
            if ids != expected_ids:
                raise ValueError("Held-out query IDs changed")
            values = metrics(scores, ids, data)[0]
            rows.append(dict(method=method, seed=seed, **{k: values[k] for k in FIELDS}))
    write_csv(root / "per_seed.csv", rows)
    results = []
    for method in (*METHODS, "model_c"):
        selected = [r for r in rows if r["method"] == method]
        if len(selected) == len(SEEDS):
            results.append(dict(method=method, **{k: float(np.mean([r[k] for r in selected])) for k in FIELDS}))
    write_csv(root / "summary.csv", results)
    dump(root / "status.json", dict(status="partial" if missing else "complete", verified=len(rows),
                                    expected=len(SEEDS) * (len(METHODS) + 1), results=results, missing=missing))
    print(f"Verified {len(rows)}/{len(SEEDS) * (len(METHODS) + 1)} results.", flush=True)


def submit(root):
    check(root)
    path = root / "jobs.json"
    jobs = read_json(path) if path.is_file() else {}

    def submit_job(name, args, hold=None, array=False, gpu=True):
        if name in jobs:
            return jobs[name]["job_id"]
        hours = 168 if array else 12 if gpu else 2
        resources = f"mem_req=8g,h_vmem=32g,h_rt={hours}:00:00" + (",gpu=1" if gpu else "")
        cmd = ["qsub", "-terse", "-cwd", "-N", f"catalogue_cv1_{name}", "-q", "h.q" if gpu else "tsmall",
               "-pe", "OpenMP", "2", "-l", resources, "-j", "y", "-o", str(root / "logs")]
        if array:
            cmd += ["-t", f"1-{len(SEEDS)}", "-tc", "1"]
        if hold:
            cmd += ["-hold_jid", hold]
        cmd += [str(SCRIPT), *args, "--root", str(root)]
        answer = subprocess.check_output(cmd, cwd=ROOT, text=True).strip()
        job = answer.split(".")[0]
        if not job.isdecimal():
            raise ValueError(f"Invalid qsub answer: {answer}")
        jobs[name] = dict(job_id=job, response=answer, command=cmd)
        dump(path, jobs)
        print(name, answer, flush=True)
        return job

    pilot_jobs = {method: submit_job(f"pilot_{method}", ["pilot", method]) for method in METHODS}
    trials = [submit_job(method, ["train", method], hold=pilot_jobs[method], array=True) for method in METHODS]
    submit_job("collect", ["collect"], hold=",".join(trials), gpu=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "submit", "pilot", "train", "collect"))
    parser.add_argument("method", choices=METHODS, nargs="?")
    parser.add_argument("--root", type=Path, default=DEFAULT)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.action == "prepare":
        prepare(root)
        collect(root)
    elif args.action == "submit":
        submit(root)
    elif args.action == "collect":
        collect(root)
    else:
        seed = SEEDS[0] if args.action == "pilot" else SEEDS[int(os.environ["SGE_TASK_ID"]) - 1]
        run(root, args.method, seed, args.action == "pilot")
