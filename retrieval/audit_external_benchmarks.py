"""Audit released external benchmark identity and 31nt overlap; no model work."""
from collections import Counter, defaultdict
import csv
from functools import lru_cache
import hashlib
import json
from pathlib import Path

from rdkit import Chem

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "reports/external_dataset_review_20261116"


@lru_cache(None)
def canonical(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError("Invalid SMILES")
    return Chem.MolToSmiles(mol, isomericSmiles=True)


def read(path):
    with path.open(newline="") as stream:
        return list(csv.reader(stream, delimiter="\t"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    source = ROOT / "data/SMRTnet_data.txt"
    original = read(source)
    raw_keys = {tuple(row[:3]) for row in original}
    keys = {(canonical(s), q, t) for s, q, t, _ in original}
    seq_keys = {(canonical(s), q) for s, q, _, _ in original}
    positives = {(canonical(s), q) for s, q, _, y in original if y == "1"}
    compounds = {canonical(row[0]) for row in original}
    prior_test_compounds = set()
    for fold in range(1, 6):
        prior_test_compounds.update(canonical(s) for s in (ROOT / f"dataset_cv_best/smi_test{fold}.txt").read_text().splitlines())
    results, details = {}, []
    for path in sorted((ROOT / "data").glob("SMRTnet_benchmark*.txt")):
        source_rows = read(path)
        rows = [r[1:] for r in source_rows]
        counts = Counter()
        labels = defaultdict(set)
        for original_row, (smiles, sequence, structure, label) in zip(source_rows, rows):
            can = canonical(smiles)
            labels[can, sequence, structure].add(label)
            sequence_hits, structure_hits, positive_hits = [], [], []
            if can in compounds:
                for start in range(max(0, len(sequence) - 30)):
                    fragment = sequence[start:start + 31]
                    if (can, fragment) in seq_keys:
                        sequence_hits.append(start)
                    if label == "1" and (can, fragment) in positives:
                        positive_hits.append(start)
                    if len(sequence) == len(structure) and (can, fragment, structure[start:start + 31]) in keys:
                        structure_hits.append(start)
            flags = dict(raw_full_input_matches_source=(smiles, sequence, structure) in raw_keys,
                canonical_full_input_matches_source=(can, sequence, structure) in keys,
                canonical_full_sequence_pair_matches_source=(can, sequence) in seq_keys,
                contains_source_sequence_pair_31nt=bool(sequence_hits),
                contains_source_sequence_structure_pair_31nt=bool(structure_hits),
                positive_contains_source_positive_sequence_pair_31nt=bool(positive_hits))
            counts.update(k for k, value in flags.items() if value)
            if any(flags.values()):
                details.append(dict(file=path.name, source_row=int(original_row[0]), label=label,
                    canonical_smiles=can, sequence_length=len(sequence), **flags,
                    sequence_window_start_zero_based=sequence_hits, structure_window_start_zero_based=structure_hits,
                    positive_window_start_zero_based=positive_hits))
        mols = {canonical(row[0]) for row in rows}
        results[path.name] = dict(rows=len(rows), labels=dict(Counter(r[3] for r in rows)),
            sha256=digest(path), canonical_compounds=len(mols),
            canonical_compounds_shared_with_source=len(mols & compounds),
            canonical_compounds_shared_with_previous_test=len(mols & prior_test_compounds),
            duplicate_rows_excluding_index=len(rows)-len(set(map(tuple, rows))),
            conflicting_canonical_input_keys=sum(len(v)>1 for v in labels.values()),
            sequence_structure_length_mismatch_rows=sum(len(r[1])!=len(r[2]) for r in rows),
            invalid_structure_character_rows=sum(bool(set(r[2])-set("().")) for r in rows),
            **{key:counts[key] for key in flags},
            rna_length_min=min(len(r[1]) for r in rows),rna_length_max=max(len(r[1]) for r in rows))
        for flag in ["canonical_full_input_matches_source", "contains_source_sequence_pair_31nt", "contains_source_sequence_structure_pair_31nt"]:
            matched = [source_rows[item["source_row"]-1] for item in details if item["file"]==path.name and item[flag]]
            results[path.name][flag+"_unique_benchmark_inputs"] = len({(canonical(v[1]),v[2],v[3]) for v in matched})
    full = read(ROOT / "data/SMRTnet_benchmark.txt")
    full_sequence_keys = {(canonical(r[1]),r[2],r[4]) for r in full}
    rsim = read(ROOT / "data/SMRTnet_benchmark_RSIM.txt")
    result = dict(date="2026-11-16",source=str(source),source_sha256=digest(source),
        source_pairs=len(original), source_positive_pairs=sum(r[3]=="1" for r in original),
        datasets=results, rsim_subset_rows_found_in_full_ignoring_structure=sum((canonical(r[1]),r[2],r[4]) in full_sequence_keys for r in rsim),
        definitions=dict(source="Whole original dataset; a conservative union across folds, not one fold's train",
            canonicalization="RDKit isomeric canonical SMILES; salts, charges and stereochemistry retained",
            window_overlap="Same canonical molecule with an exact 31nt substring; same-structure overlap checked separately",
            caveat="No parent-RNA/PDB/source-paper provenance in original TSV; substring matching does not establish independent experiments"),
        new_model_training_or_scoring=False)
    metadata = OUTPUT / "remote_sources.json"
    if metadata.exists():
        result.update(json.loads(metadata.read_text()))
    (OUTPUT / "local_benchmark_overlap.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    (OUTPUT / "overlap_rows.json").write_text(json.dumps(details,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
