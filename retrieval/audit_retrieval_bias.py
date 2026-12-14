"""Describe query-size, chemical-similarity, and shared-RNA evaluation biases."""
import argparse
from collections import Counter
import csv
from pathlib import Path

import numpy as np

from retrieval.retrieval_validation_audit import ROOT, catalogue, write_json, write_csv


def main(baseline, output):
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import AllChem
    from rdkit.Chem.Scaffolds import MurckoScaffold
    RDLogger.DisableLog("rdApp.warning")
    data = catalogue()
    molecules = [Chem.MolFromSmiles(s) for s in data["compounds"]]
    if any(m is None for m in molecules):
        raise ValueError("Invalid source SMILES")
    canonical = [Chem.MolToSmiles(m, canonical=True) for m in molecules]
    scaffold = [MurckoScaffold.MurckoScaffoldSmiles(mol=m) for m in molecules]
    fps = [AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048) for m in molecules]
    source_rna = [set() for _ in molecules]
    rna_index = {r: i for i, r in enumerate(data["rnas"])}
    ci = {s: i for i, s in enumerate(data["compounds"])}
    for smi, seq, struct, _ in data["rows"]:
        source_rna[ci[smi]].add(rna_index[seq, struct])
    metadata, per_fold = [], []
    for fold in range(1, 6):
        train, test = data["splits"][fold]["train"], data["splits"][fold]["test"]
        train_canonical, train_scaffold = {canonical[i] for i in train}, {scaffold[i] for i in train if scaffold[i]}
        train_rna = set.union(*(source_rna[i] for i in train))
        train_positive_rna = set.union(*(data["positive"][i] for i in train))
        subset = []
        for cid in test:
            positives = data["positive"][cid]
            similar = DataStructs.BulkTanimotoSimilarity(fps[cid], [fps[i] for i in train])
            count = len(positives)
            row = dict(fold=fold, compound_id=cid, num_positives=count,
                positive_count_group="1" if count == 1 else "2-5" if count <= 5 else "6-20" if count <= 20 else ">20",
                canonical_seen_in_train=canonical[cid] in train_canonical,
                nonempty_scaffold_seen_in_train=bool(scaffold[cid]) and scaffold[cid] in train_scaffold,
                max_train_morgan_tanimoto=max(similar),
                positive_rnas_seen_in_train_inputs=len(positives & train_rna),
                positive_rnas_positive_for_train_compounds=len(positives & train_positive_rna))
            metadata.append(row)
            subset.append(row)
        per_fold.append(dict(fold=fold, test_compounds=len(test),
            canonical_overlap=sum(r["canonical_seen_in_train"] for r in subset),
            scaffold_overlap=sum(r["nonempty_scaffold_seen_in_train"] for r in subset),
            nearest_train_tanimoto_ge08=sum(r["max_train_morgan_tanimoto"] >= .8 for r in subset),
            positive_pairs=sum(r["num_positives"] for r in subset),
            positive_pairs_rna_seen_in_train=sum(r["positive_rnas_seen_in_train_inputs"] for r in subset),
            positive_pairs_rna_positive_in_train=sum(r["positive_rnas_positive_for_train_compounds"] for r in subset)))
    with (baseline / "query_metrics.csv").open() as stream:
        metrics = list(csv.DictReader(stream))
    by_query = {(r["fold"], r["compound_id"]): r for r in metadata}
    groups = []
    for model in sorted({r["model"] for r in metrics}):
        part = [r for r in metrics if r["model"] == model]
        for label in ("1", "2-5", "6-20", ">20"):
            queries = [r for r in part if by_query[int(r["fold"]), int(r["compound_id"])]["positive_count_group"] == label]
            groups.append(dict(model=model, group=label,
                queries=len({(r["fold"], r["compound_id"]) for r in queries}),
                pooled_macro_recall100=float(np.mean([float(r["recall100"]) for r in queries])),
                mean_positives_in_top100=float(np.mean([float(r["positives_in_top100"]) for r in queries]))))
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / "query_metadata.csv", metadata)
    write_csv(output / "positive_count_strata.csv", groups)
    positive_counts = [r["num_positives"] for r in metadata]
    sequence_counts = Counter(r[0] for r in data["rnas"])
    write_json(output / "bias_audit.json", dict(folds=per_fold,
        positive_count_distribution=dict(min=min(positive_counts), median=float(np.median(positive_counts)), max=max(positive_counts),
            single_positive_queries=sum(c == 1 for c in positive_counts), positive_queries_gt100=sum(c > 100 for c in positive_counts)),
        distinct_rna_sequences=len(sequence_counts), candidate_sequence_structure_pairs=len(data["rnas"]),
        sequences_with_multiple_structures=sum(c > 1 for c in sequence_counts.values()),
        caveat="Exact chemical disjointness does not establish scaffold or parent-RNA independence. No parent RNA identifiers exist in the source TSV.",
        stratification_aggregation="Pooled query macro average after equal seed averaging; descriptive, no model selection"))
    print(per_fold)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    main(args.baseline, args.output)
