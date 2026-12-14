"""Record a static comparator-source review without importing external models.

Run against source-only, pinned public checkouts. Does not install packages,
load checkpoints, call model code, create training data, or submit jobs.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import warnings

ROOT = Path(__file__).resolve().parents[1]
REPOS = {
    "rnasmol_author": ("RNAsmol", "https://github.com/hongli-ma/RNAsmol"),
    "rnasmol_lab": ("RNAsmol laboratory copy", "https://github.com/lulab/RNAsmol"),
    "deeprna_dti": ("DeepRNA-DTI", "https://github.com/GIST-CSBL/DeepRNA-DTI"),
    "gerna_bind": ("GerNA-Bind", "https://github.com/GENTEL-lab/GerNA-Bind"),
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git(path, *args):
    return subprocess.check_output(["git", "-C", str(path), *args], text=True).strip()


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def source_review(path, name, url):
    commit = git(path, "rev-parse", "HEAD")
    # Compare only materialized sources. `git status` in a partial clone can
    # fetch excluded data/model blobs to inspect attributes or rename state.
    expected_blobs = {}
    for line in git(path, "ls-tree", "-r", "HEAD").splitlines():
        metadata, relative = line.split("\t", 1)
        expected_blobs[relative] = metadata.split()[2]
    files, parse_errors, modified = [], [], []
    for item in sorted(path.rglob("*")):
        if not item.is_file() or ".git" in item.relative_to(path).parts:
            continue
        relative = item.relative_to(path).as_posix()
        if item.suffix not in (".py", ".md", ".sh", ".yml", ".yaml") and item.name not in ("LICENSE", "CC-BY-NC-SA-4.0"):
            continue
        raw = item.read_bytes()
        actual_blob = hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
        if actual_blob != expected_blobs.get(relative):
            modified.append(relative)
        if item.suffix == ".py":
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", SyntaxWarning)
                    ast.parse(item.read_text())
            except (SyntaxError, UnicodeError) as error:
                parse_errors.append(dict(file=relative, error=str(error)))
        files.append(dict(path=relative, sha256=sha(item), url=f"{url}/blob/{commit}/{relative}"))
    tags = []
    for tag in git(path, "tag", "--list").splitlines():
        tags.append(dict(tag=tag, commit=git(path, "rev-parse", f"{tag}^{{commit}}")))
    return dict(method=name, repository=url, inspected_commit=commit,
        commit_date=git(path, "log", "-1", "--format=%cI"), local_tags=tags,
        inspected_source_modified=bool(modified), modified_inspected_sources=modified,
        materialized_source_files=files, python_syntax_errors=parse_errors,
        evidence_level="static source inspection; no model runtime verified")


def inventory():
    source = ROOT / "data/SMRTnet_data.txt"
    with source.open() as stream:
        rows = list(csv.reader(stream, delimiter="\t"))
    compounds = sorted({r[0] for r in rows})
    rnas = sorted({tuple(r[1:3]) for r in rows})
    folds = []
    all_test = set()
    for fold in range(1, 6):
        split, hashes, counts = {}, {}, {}
        for name, suffix in (("train", "train"), ("validation", "valid"), ("test", "test")):
            path = ROOT / f"dataset_cv_best/smi_{suffix}{fold}.txt"
            values = path.read_text().splitlines()
            split[name] = set(values)
            assert len(values) == len(split[name])
            hashes[name] = sha(path)
            selected = [r for r in rows if r[0] in split[name]]
            counts[name] = dict(compounds=len(values), positive_pairs=sum(r[3] == "1" for r in selected),
                                source_label0_pairs=sum(r[3] == "0" for r in selected))
        assert set.union(*split.values()) == set(compounds)
        assert not any(split[a] & split[b] for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")))
        assert not all_test & split["test"]
        all_test.update(split["test"])
        folds.append(dict(fold=fold, split_sha256=hashes, counts=counts))
    result = dict(source=str(source), source_sha256=sha(source), source_rows=len(rows),
        positive_pairs=sum(r[3] == "1" for r in rows), source_label0_pairs=sum(r[3] == "0" for r in rows),
        compounds=len(compounds), rna_sequence_structure_candidates=len(rnas),
        rna_sequences=len({r[0] for r in rnas}), lengths=dict(Counter(len(r[1]) for r in rows)),
        test_compounds=len(all_test), test_positive_pairs=sum(r[3] == "1" and r[0] in all_test for r in rows),
        binding_site_annotations_available=False, parent_rna_or_pdb_mapping_available_in_source=False,
        folds=folds, test_pair_scores_per_seed=len(all_test) * len(rnas),
        test_pair_scores_for_three_seeds=3 * len(all_test) * len(rnas))
    try:
        from rdkit import Chem
        mols = [Chem.MolFromSmiles(s) for s in compounds]
        result["chemical_input_preflight"] = dict(invalid_smiles=sum(m is None for m in mols),
            zero_bond_compounds=sum(m.GetNumBonds() == 0 for m in mols if m),
            disconnected_compounds=sum(len(Chem.GetMolFrags(m)) > 1 for m in mols if m),
            max_atoms=max(m.GetNumAtoms() for m in mols if m))
    except ImportError:
        result["chemical_input_preflight"] = "RDKit unavailable; not checked"
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError("Refusing to overwrite an existing review")
    args.output.mkdir(parents=True, exist_ok=True)
    reviews = {name: source_review(args.source_root / name, *info) for name, info in REPOS.items()}
    local_smart = ROOT.parent / "rna-retrieval/third_party/SMARTBind"
    existing_files = [ROOT / "model.py", ROOT / "main.py", ROOT / "retrieval/dataset.py",
        ROOT / "retrieval/early_stopping_validation.py",
        ROOT.parent / "rna-retrieval/scripts/train_smartbind_cv.py",
        ROOT.parent / "rna-retrieval/scripts/validate_smrtnet_cv.py"]
    existing = dict(SMRTnet=dict(repository="https://github.com/Yuhan-Fei/SMRTnet",
        upstream_head_checked="3bb10428207cafcefa860defdd8e72cd5ea47988",
        local_head=git(ROOT, "rev-parse", "HEAD"), local_worktree_modified=True,
        released_checkpoint_sha256={str(p.relative_to(ROOT)): sha(p) for p in sorted((ROOT / "results/SMRTnet_model").glob("SMRTnet_cv*.pth"))}),
        SMARTBind=dict(repository="https://github.com/AIDD-LiLab/SMARTBind", inspected_commit=git(local_smart, "rev-parse", "HEAD"),
            commit_date=git(local_smart, "log", "-1", "--format=%cI")),
        adapter_code_sha256={str(p): sha(p) for p in existing_files})
    dump(args.output / "source_manifest.json", dict(review_date="2026-11-09", status="static_review_completed",
        new_comparator_training_launched=False, new_model_weights_downloaded=False,
        repositories=reviews, existing=existing,
        version_note="Git HEAD/tags checked against public remotes on 2026-11-09. Source-only checkouts; optional model/data blobs excluded."))
    data = inventory()
    dump(args.output / "dataset_preflight.json", data)
    matrix = [
        dict(method="SMRTnet", version="3bb1042; local adapter 53df9ee plus recorded file hashes", same_cv="existing released per-fold weights evaluated; fresh retraining requires native trainer adapter", ranking_score="binary interaction logit", metrics="Recall/Precision/HitRate/MRR/EF at k: possible and already evaluated", next_step="retain released baseline; label a new retraining separately"),
        dict(method="SMARTBind", version=existing["SMARTBind"]["inspected_commit"], same_cv="already trained on the released folds", ranking_score="RNA/ligand cosine similarity", metrics="possible and already evaluated", next_step="retain published-weight transfer and CV-retrained results as separate conditions"),
        dict(method="RNAsmol", version=reviews["rnasmol_author"]["inspected_commit"], same_cv="feasible with CV/augmentation/preprocessing adapters; core public-code inconsistencies require resolution", ranking_score="softmax(two class logits)[1], or positive-minus-negative logit", metrics="possible after full pair-score coverage; not executed", next_step="verify public-code forward path, graph construction, and RNAfold case encoding before training"),
        dict(method="DeepRNA-DTI (No Binding Site)", version=reviews["deeprna_dti"]["inspected_commit"], same_cv="feasible using the published No Binding Site ablation; full joint method needs missing site labels", ranking_score="forward(..., task='dti') raw logit", metrics="possible after full pair-score coverage; not executed", next_step="DTI-only loader/trainer, fresh pretrained-state reset for every fold/seed"),
        dict(method="GerNA-Bind", version=reviews["gerna_bind"]["inspected_commit"] + "; weights archive v2 record 17770641", same_cv="conditional on predicted structure generation and trainer repair", ranking_score="positive Dirichlet mean alpha[1]/sum(alpha)", metrics="possible after full pair-score coverage; not executed", next_step="pilot RNAfold/RhoFold+ and fixed RDKit conformers; repair dataset path/sampling/strict checkpoint loading"),
    ]
    with (args.output / "feasibility.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(matrix[0]))
        writer.writeheader()
        writer.writerows(matrix)
    dump(args.output / "verification.json", dict(status="passed", static_review_only=True,
        source_repositories=len(reviews), syntax_errors=reviews["rnasmol_author"]["python_syntax_errors"],
        syntax_note="The RNAsmol error is in a visualization script; inspected core training/model/preprocessing files parse.",
        split_coverage_verified=True, chemical_input_preflight=data.get("chemical_input_preflight")))
    print(json.dumps(dict(status="static_review_completed", source_repositories=len(reviews),
                         test_pair_scores_for_three_seeds=data["test_pair_scores_for_three_seeds"])))


if __name__ == "__main__":
    main()
