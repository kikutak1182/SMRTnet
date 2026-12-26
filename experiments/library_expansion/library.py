"""Build nested, unlabelled RNA and compound libraries shared by all folds."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from retrieval.retrieval_validation_audit import OTHER, ROOT, catalogue, sha, write_csv, write_json

WINDOWS = ROOT / "retrieval/runs/real_rna_scale_20261117/data/windows.tsv"
ROBIN = (OTHER / "third_party/SMARTBind/reproduce/supplementary/robin/leakage/"
         "robin_official/robin_smm_nonbinders.smi")
SEED = 20261227


def _rna_rows(path, originals, count):
    known = {seq for seq, _ in originals}
    seen, rows = set(), []
    stats = dict(scanned=0, smrtnet_overlap=0, duplicate=0)
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            stats["scanned"] += 1
            seq, db = row["sequence"], row["structure"]
            if len(seq) != 31 or len(db) != 31 or set(seq) - set("ACGU") or set(db) - set("()."):
                raise ValueError(f"Invalid RNA window {row['window_id']}")
            if seq in known:
                stats["smrtnet_overlap"] += 1
            elif seq in seen:
                stats["duplicate"] += 1
            else:
                seen.add(seq)
                rows.append(dict(sequence=seq, structure=db, window_id=row["window_id"], urs=row["urs"]))
                if len(rows) == count:
                    break
    if len(rows) != count:
        raise ValueError(f"Only {len(rows)} distinct non-overlapping RNA windows available")
    return rows, dict(**stats, count=len(rows), smrtnet_sequences=len(known),
                      selection="RNAcentral 28.0, first unique 31-nt sequences in windows.tsv order, "
                                "excluding all SMRTnet sequences regardless of structure",
                      structure="RNAfold on each isolated window")


def _compound_rows(path, originals, count):
    from rdkit import Chem, rdBase

    known = {Chem.MolToInchiKey(Chem.MolFromSmiles(s)).split("-")[0] for s in originals}
    if "" in known:
        raise ValueError("An SMRTnet compound lacks a standard InChIKey")
    seen, rows = set(), []
    stats = dict(scanned=0, invalid=0, disconnected=0, smrtnet_overlap=0, duplicate=0)
    with path.open() as stream:
        for line_no, line in enumerate(stream, 1):
            stats["scanned"] += 1
            mol = Chem.MolFromSmiles(line.strip())
            if mol is None or not mol.GetNumAtoms():
                stats["invalid"] += 1
                continue
            if len(Chem.GetMolFrags(mol)) != 1:
                stats["disconnected"] += 1
                continue
            key = Chem.MolToInchiKey(mol)
            connectivity = key.split("-")[0]
            if not connectivity:
                stats["invalid"] += 1
            elif connectivity in known:
                stats["smrtnet_overlap"] += 1
            elif connectivity in seen:
                stats["duplicate"] += 1
            else:
                seen.add(connectivity)
                rows.append(dict(smiles=Chem.MolToSmiles(mol, isomericSmiles=True),
                                 inchikey=key, source_line=line_no))
    if not rows:
        raise ValueError("No eligible ROBIN compounds")
    indices = np.random.default_rng(SEED).permutation(len(rows))[:count]
    return [rows[i] for i in indices], dict(
        **stats, eligible=len(rows), requested=count, count=len(indices), seed=SEED,
        smrtnet_connectivities=len(known), rdkit=rdBase.rdkitVersion, numpy=np.__version__,
        selection="ROBIN SMM nonbinders, valid single-component compounds, first occurrence by "
                  "standard InChIKey connectivity block, excluding SMRTnet connectivity matches, "
                  "NumPy default_rng permutation without replacement",
        representation="RDKit canonical isomeric SMILES")


def prepare(root: Path, rna_count=100000, compound_count=20000):
    """Save both ordered libraries and their provenance. Smaller panels use prefixes."""
    if min(rna_count, compound_count) < 1:
        raise ValueError("Library sizes must be positive")
    data = catalogue()
    rnas, rna_stats = _rna_rows(WINDOWS, data["rnas"], rna_count)
    compounds, compound_stats = _compound_rows(ROBIN, data["compounds"], compound_count)
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    write_csv(root / "rna.csv", rnas)
    write_csv(root / "compound.csv", compounds)
    inputs = (ROOT / "data/SMRTnet_data.txt", WINDOWS, ROBIN)
    manifest = dict(
        inputs={str(p.relative_to(ROOT.parent)): sha(p) for p in inputs},
        outputs={name: sha(root / name) for name in ("rna.csv", "compound.csv")},
        rna=rna_stats, compound=compound_stats,
        labels="All added candidates are unlabelled for SMRTnet queries.")
    write_json(root / "library.json", manifest)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--rna-count", type=int, default=100000)
    parser.add_argument("--compound-count", type=int, default=20000)
    args = parser.parse_args()
    info = prepare(args.root, args.rna_count, args.compound_count)
    print("Selected", info["rna"]["count"], "RNAs and", info["compound"]["count"], "compounds")
