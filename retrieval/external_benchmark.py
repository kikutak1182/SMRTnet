"""Full-source refits and an untouched, cleaned external pair-classification test.

Model execution and dataset preparation are scheduler jobs. This module's plan
and submit commands do not import a model or read external prediction scores.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import time

REPO = Path(__file__).resolve().parents[1]
OTHER = REPO.parent / "rna-retrieval"
COMPARATOR = REPO / "retrieval/runs/comparator_cv_20261109"
DEFAULT_ROOT = REPO / "retrieval/runs/external_benchmark_20261117_r2"
METHODS = ("model_c", "smartbind", "rnasmol", "deeprna")
SEEDS = (42, 43, 44)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def require_job(gpu=False):
    if not os.environ.get("JOB_ID"):
        raise RuntimeError("Submit dataset preparation/model execution through qsub")
    if gpu:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("Scheduled GPU is unavailable")
        torch.set_num_threads(int(os.environ.get("NSLOTS", "2")))
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


def task_id(stage, explicit=None, environment=None):
    if explicit is not None:
        return explicit
    value = (os.environ if environment is None else environment).get("SGE_TASK_ID", "undefined")
    if value.isdigit() and int(value) > 0:
        return int(value)
    if stage in ("pilot", "reference", "collect"):
        return 1
    raise ValueError(f"{stage} requires a positive SGE array task ID")


def read_tsv(path):
    with Path(path).open(newline="") as stream:
        return list(csv.reader(stream, delimiter="\t"))


@lru_cache(None)
def canonical(smiles):
    from rdkit import Chem
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError("Invalid SMILES")
    return Chem.MolToSmiles(molecule, isomericSmiles=True)


def rna(sequence):
    return sequence.upper().replace("T", "U")


def clean_test(training, external):
    """Choose one unambiguous parent pair; exclude any same-molecule train window.

    Labels are used only for consistency checks, never to choose among conflicts.
    No affinity threshold or negative sampling is introduced.
    """
    train_pairs = {(canonical(s), rna(q)) for s, q, _, _ in training}
    train_molecules = {s for s, _ in train_pairs}
    labels, structures = defaultdict(set), defaultdict(set)
    parsed = []
    for index, smiles, sequence, structure, label in external:
        key = canonical(smiles), rna(sequence)
        labels[key].add(label)
        structures[key].add(structure)
        parsed.append(dict(source_index=int(index), smiles=key[0], sequence=key[1],
                           structure=structure, label=int(label), key=key))
    kept, audit, representatives = [], [], {}
    for row in parsed:
        key = row.pop("key")
        reasons = []
        if set(row["sequence"]) - set("ACGU") or len(row["sequence"]) < 31:
            reasons.append("unsupported_sequence")
        if len(row["sequence"]) != len(row["structure"]) or set(row["structure"]) - set("()."):
            reasons.append("invalid_structure")
        if len(labels[key]) != 1:
            reasons.append("conflicting_pair_labels")
        if len(structures[key]) != 1:
            reasons.append("ambiguous_pair_structures")
        overlap = any((row["smiles"], row["sequence"][i:i + 31]) in train_pairs
                      for i in range(max(0, len(row["sequence"]) - 30)))
        if overlap:
            reasons.append("same_molecule_training_31nt_window")
        if not reasons and key in representatives:
            representatives[key]["source_indices"].append(row["source_index"])
            reasons.append("duplicate_parent_pair")
        if not reasons:
            row.update(pair_id=f"external_{row['source_index']:04d}",
                       source_indices=[row["source_index"]],
                       unseen_compound=row["smiles"] not in train_molecules)
            representatives[key] = row
            kept.append(row)
        audit.append(dict(source_index=row["source_index"], excluded=bool(reasons), reasons=reasons))
    if {r["label"] for r in kept} != {0, 1}:
        raise ValueError("Both experimental label classes must remain")
    if len(kept) != len({(r["smiles"], r["sequence"]) for r in kept}):
        raise ValueError("Parent pair duplicates remain")
    counts = Counter(reason for row in audit for reason in row["reasons"])
    return kept, audit, dict(raw_rows=len(external), clean_pairs=len(kept),
        excluded_rows=sum(row["excluded"] for row in audit),
        raw_labels=dict(Counter(row[4] for row in external)),
        clean_labels=dict(Counter(str(row["label"]) for row in kept)),
        exclusion_flags_nonadditive=dict(counts),
        unseen_compound_pairs=sum(row["unseen_compound"] for row in kept))


def epoch_budgets():
    from retrieval.retrieval_validation_audit import early_selection
    budgets, references = {}, {}
    for method in METHODS:
        selections = []
        for fold in range(1, 6):
            for seed in SEEDS:
                if method in ("rnasmol", "deeprna"):
                    path = COMPARATOR / method / f"cv{fold}/seed{seed}/history.json"
                    selection = early_selection(read_json(path), "validation_recall100")
                elif method == "model_c":
                    path = REPO / f"retrieval/runs/local_cv200_20261025/fold{fold}/C_seed{seed}/history.json"
                    selection = early_selection(read_json(path), "recall@100")
                else:
                    path = REPO / f"retrieval/runs/early_stopping_validation_20261106/SMARTBind_online/cv{fold}/seed{seed}/early_selection.json"
                    selection = read_json(path)
                references[str(path)] = sha(path)
                selections.append(int(selection["selected_epoch"]))
        budgets[method] = dict(epochs=int(statistics.median(selections)),
            validation_selected_epochs=selections, rule="median of 15 existing CV validation-selected epochs")
    return budgets, references


def plan(root):
    if (root / "protocol.json").exists():
        raise FileExistsError("Protocol exists; use a new experiment directory")
    budgets, references = epoch_budgets()
    code = [REPO / f"retrieval/{name}" for name in
        ("external_benchmark.py", "external_benchmark_models.py", "run_external_benchmark.sh",
         "comparator_experiment.py", "comparator_models.py", "local_encoder.py", "local_graph.py", "losses.py", "reranker.py")]
    code += [OTHER / "scripts/train_smartbind_cv.py", OTHER / "scripts/compare_smartbind.py"]
    inputs = [REPO / "data/SMRTnet_data.txt", REPO / "data/SMRTnet_benchmark.txt"]
    root.mkdir(parents=True, exist_ok=True)
    (root / "logs").mkdir(exist_ok=True)
    value = dict(status="planned", seeds=list(SEEDS), refit_methods=list(METHODS), budgets=budgets,
        smrtnet="fixed public CV1--5 ensemble reference; NOT a full-data refit",
        model_c="frozen public CV1 backbone; fresh C heads/local branch refitted on all source compounds",
        training="all 24687 original rows, including old CV train/validation/test; source labels unchanged",
        test="cleaned external parent pairs; original 2011-row source retained unchanged",
        cleanup="canonical isomeric molecules; T->U; exclude conflicting labels/structures, invalid inputs and any same-molecule source 31nt substring; deduplicate parent pairs",
        windows="31nt, stride 1, all windows; maximum window score per parent pair; no positive window labels",
        selection="fixed method-specific epoch budgets from existing validation histories; no external early stopping, threshold tuning or model selection",
        metrics=["AUROC", "average_precision (AP)", "AP baseline = positive prevalence"],
        secondary="same frozen scores on the unseen-compound subset; no metric-driven filtering",
        aggregation="mean of three seed metrics, sample SD; SMRTnet median of five fold probabilities at each window then parent maximum",
        limitations=["External labels are as reported by the paper; assay-level nonbinding thresholds not reaudited",
            "Maximum-over-windows scores can depend on RNA length", "No RNA-family-disjoint claim",
            "Initial pretrained representations and training objectives differ across methods",
            "R-SIM full database and ARIEL are not newly acquired or used"],
        inputs={str(p):sha(p) for p in inputs}, code={str(p):sha(p) for p in code},
        validation_history_sha256=references)
    dump(root / "protocol.json", value)
    print(json.dumps(dict(root=str(root), budgets=budgets), indent=2), flush=True)


def check(root):
    protocol = read_json(root / "protocol.json")
    for path, digest in {**protocol["inputs"], **protocol["code"], **protocol["validation_history_sha256"]}.items():
        if sha(path) != digest:
            raise ValueError(f"Frozen input/code changed: {path}")
    return protocol


def prepare(root):
    require_job()
    check(root)
    if (root / "data/manifest.json").exists():
        raise FileExistsError("Prepared data already exists")
    training = read_tsv(REPO / "data/SMRTnet_data.txt")
    external = read_tsv(REPO / "data/SMRTnet_benchmark.txt")
    kept, audit, summary = clean_test(training, external)
    compounds = sorted({r["smiles"] for r in kept})
    windows = sorted({(r["sequence"][i:i + 31], r["structure"][i:i + 31])
                      for r in kept for i in range(len(r["sequence"]) - 30)})
    ci, wi = {s:i for i,s in enumerate(compounds)}, {s:i for i,s in enumerate(windows)}
    for row in kept:
        row["compound_id"] = ci[row["smiles"]]
        row["window_ids"] = [wi[row["sequence"][i:i + 31], row["structure"][i:i + 31]]
                             for i in range(len(row["sequence"]) - 30)]
    directory = root / "data"
    directory.mkdir(exist_ok=True)
    (directory / "train_all.txt").write_bytes((REPO / "data/SMRTnet_data.txt").read_bytes())
    with (directory / "test_clean.txt").open("w", newline="") as stream:
        csv.writer(stream, delimiter="\t").writerows(
            (r["source_index"], r["smiles"], r["sequence"], r["structure"], r["label"]) for r in kept)
    dump(directory / "test_catalogue.json", dict(compounds=compounds, windows=windows, pairs=kept))
    dump(directory / "exclusion_audit.json", audit)
    # Native RNAsmol folds each 31nt sequence after U->T. This is a model input,
    # not a replacement for the published structures used by SMRTnet / Model C.
    from retrieval.comparator_experiment import RNAFOLD
    sequences = sorted({q for q,_ in windows})
    result = subprocess.run([str(RNAFOLD), "-d2", "--noPS"],
        input="".join(f">seq_{i}\n{q.replace('U', 'T')}\n" for i,q in enumerate(sequences)),
        text=True, capture_output=True, check=True)
    lines, folded = result.stdout.splitlines(), {}
    for index,line in enumerate(lines):
        if line.startswith(">seq_"):
            sequence = sequences[int(line[5:])]
            structure = lines[index + 2].split()[0]
            if len(structure) != 31 or set(structure) - set("()."):
                raise ValueError("RNAfold returned invalid structure")
            folded[sequence] = structure
    if set(folded) != set(sequences):
        raise ValueError("Incomplete external RNAfold coverage")
    dump(directory / "rnasmol_folded.json", folded)
    files = [p for p in directory.iterdir() if p.is_file()]
    dump(directory / "manifest.json", dict(status="passed", job_id=os.environ["JOB_ID"],
        **summary, train_rows=len(training), train_positive_rows=sum(r[3]=="1" for r in training),
        unique_external_compounds=len(compounds), unique_external_windows=len(windows),
        parent_window_occurrences=sum(len(r["window_ids"]) for r in kept),
        files={str(p):sha(p) for p in files}, protocol_sha256=sha(root / "protocol.json")))
    print(json.dumps(read_json(directory / "manifest.json"), ensure_ascii=False, indent=2), flush=True)


def data_check(root):
    protocol = check(root)
    manifest = read_json(root / "data/manifest.json")
    if manifest["status"] != "passed" or manifest["protocol_sha256"] != sha(root / "protocol.json"):
        raise ValueError("Prepared data belongs to a different protocol")
    for path,digest in manifest["files"].items():
        if sha(path) != digest:
            raise ValueError(f"Prepared data changed: {path}")
    return protocol


def submit(root, stage):
    check(root)
    path = root / "jobs.json"
    jobs = read_json(path) if path.exists() else []
    if any(j["stage"] == stage for j in jobs):
        raise RuntimeError(f"Stage {stage} already submitted; inspect it before resubmitting")
    def launch(name, runtime, args, *, holds=(), array=None, gpu=False, hours=1, memory=4):
        command = ["qsub", "-terse", "-N", name, "-q", "h.q" if gpu else "tsmall",
            "-pe", "OpenMP", "2", "-l", f"mem_req={memory}g,h_vmem=32g,h_rt={hours:02d}:00:00" + (",gpu=1" if gpu else ""),
            "-cwd", "-j", "y", "-o", str(root / "logs" / (name + (".$TASK_ID.log" if array else ".log"))),
            "-v", f"SMRTNET_ROOT={REPO},EXTERNAL_ROOT={root}"]
        if holds:
            command += ["-hold_jid", ",".join(holds)]
        if array:
            command += ["-t", array, "-tc", "1"]
        command += [str(REPO / "retrieval/run_external_benchmark.sh"), runtime, *args]
        answer = subprocess.check_output(command, text=True).strip()
        job = dict(stage=stage, name=name, job_id=answer.split(".")[0], response=answer,
                   command=command, holds=list(holds), submitted_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
        jobs.append(job)
        dump(path, jobs)
        print(f"{name}: {answer}", flush=True)
        return job["job_id"]
    if stage == "prepare":
        launch("ext_prepare", "local", ["prepare"], hours=2)
    elif stage == "pilot":
        data_check(root)
        for method in METHODS:
            launch(f"ext_{method}_pilot", method, ["pilot", "--method", method], gpu=True, memory=8)
    elif stage == "run":
        data_check(root)
        for method in METHODS:
            pilot = read_json(root / method / "pilot.json")
            if pilot["status"] != "passed" or pilot["protocol_sha256"] != sha(root / "protocol.json"):
                raise ValueError(f"Unverified pilot: {method}")
        feature = launch("ext_smrt_features", "local", ["features"], array="1-5", gpu=True, hours=72, memory=8)
        reference = launch("ext_smrtnet", "local", ["reference"], holds=[feature], hours=2)
        workers = []
        for method in METHODS:
            workers.append(launch(f"ext_{method}", method, ["worker", "--method", method],
                array="1-3", gpu=True, hours=168, memory=8))
        scorers = []
        for method,worker in zip(METHODS,workers):
            scorers.append(launch(f"ext_{method}_score", method, ["score", "--method", method],
                holds=[worker, feature], array="1-3", gpu=True, hours=48, memory=8))
        launch("ext_collect", "local", ["collect"], holds=[reference,*scorers], hours=2)
    else:
        raise ValueError(stage)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "prepare", "pilot", "worker", "features", "reference", "score", "collect", "submit"))
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--method", choices=METHODS)
    parser.add_argument("--submit-stage", choices=("prepare", "pilot", "run"))
    parser.add_argument("--task", type=int)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.stage == "plan":
        plan(root)
    elif args.stage == "prepare":
        prepare(root)
    elif args.stage == "submit":
        submit(root, args.submit_stage)
    else:
        require_job(gpu=args.stage not in ("collect", "reference"))
        protocol = data_check(root)
        from retrieval import external_benchmark_models as models
        task = task_id(args.stage, args.task)
        getattr(models, args.stage)(root, args.method, task, protocol)


if __name__ == "__main__":
    main()
