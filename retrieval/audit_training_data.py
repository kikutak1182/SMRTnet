"""Read-only inventory of training inputs, split diversity, and local datasets.

Never edits labels/inputs, infers binding sites, or scores held-out models.
Canonical SMILES and Murcko scaffolds are diagnostic keys, not replacement IDs.
"""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem
from rdkit.Chem.Scaffolds import MurckoScaffold

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_rows(path, columns):
    with path.open(newline='') as handle:
        rows = list(csv.reader(handle, delimiter='\t'))
    if any(len(row) != columns for row in rows):
        raise ValueError(f'Expected {columns} columns in {path}')
    return rows


def summary(values):
    if not values:
        return {'count':0}
    data = np.asarray(values)
    return dict(count=len(values),min=float(data.min()),median=float(np.median(data)),
                p90=float(np.quantile(data,.9)),max=float(data.max()))


def structure_info(structure):
    opens = closes = internal = 0
    for char in structure:
        if char == '(':
            opens += 1
        elif char == ')':
            if opens:
                opens -= 1
                internal += 1
            else:
                closes += 1
    return dict(unmatched_open=opens,unmatched_close=closes,internal_pairs=internal)


def chemical_info(smiles):
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return None
    scaffold = MurckoScaffold.GetScaffoldForMol(molecule)
    return dict(canonical=Chem.MolToSmiles(molecule,isomericSmiles=True),
        scaffold=Chem.MolToSmiles(scaffold,isomericSmiles=True),
        generic_scaffold=Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(scaffold)),
        disconnected_components=len(Chem.GetMolFrags(molecule)),heavy_atoms=molecule.GetNumHeavyAtoms())


def inventory(rows):
    molecules = sorted({row[0] for row in rows})
    rnas = sorted({(row[1],row[2]) for row in rows})
    positives = [row for row in rows if row[3]=='1']
    labels = defaultdict(set)
    sequence_labels = defaultdict(set)
    by_compound = Counter(row[0] for row in positives)
    negatives_by_compound = Counter(row[0] for row in rows if row[3]=='0')
    by_sequence = defaultdict(set)
    for molecule,sequence,structure,label in rows:
        labels[(molecule,sequence,structure)].add(label)
        sequence_labels[(molecule,sequence)].add(label)
        by_sequence[sequence].add(structure)
    structures = [structure_info(structure) for _,structure in rnas]
    unbalanced = sum(bool(row['unmatched_open'] or row['unmatched_close']) for row in structures)
    chem = {smiles:chemical_info(smiles) for smiles in molecules}
    valid = [entry for entry in chem.values() if entry is not None]
    return dict(rows=len(rows),label_counts=dict(Counter(row[3] for row in rows)),
        unique_compounds_exact=len(molecules),unique_compounds_canonical=len({r['canonical'] for r in valid}),
        invalid_smiles=[smiles for smiles,entry in chem.items() if entry is None],
        invalid_sequence_character_rows=sum(bool(set(row[1])-set('AUCG')) for row in rows),
        invalid_structure_character_rows=sum(bool(set(row[2])-set('.()')) for row in rows),
        sequence_structure_length_mismatches=sum(len(row[1])!=len(row[2]) for row in rows),
        invalid_label_rows=sum(row[3] not in ('0','1') for row in rows),
        rows_with_empty_fields=sum(any(not field for field in row) for row in rows),
        unique_rna_sequence_structure=len(rnas),unique_rna_sequences=len(by_sequence),
        exact_duplicate_rows=len(rows)-len(set(map(tuple,rows))),
        conflicting_exact_input_pairs=sum(len(values)>1 for values in labels.values()),
        sequence_only_mixed_label_pairs=sum(len(values)>1 for values in sequence_labels.values()),
        sequence_only_mixed_label_note='Different structures may represent different conformations; do not collapse automatically',
        sequences_with_multiple_structures=sum(len(values)>1 for values in by_sequence.values()),
        structures_per_sequence=summary([len(values) for values in by_sequence.values()]),
        rna_lengths=summary([len(sequence) for sequence,_ in rnas]),
        unbalanced_fragment_structures=unbalanced,unbalanced_fraction=unbalanced/len(rnas),
        fragments_without_internal_pair=sum(row['internal_pairs']==0 for row in structures),
        observed_input_pairs=len(labels),possible_compound_rna_pairs=len(molecules)*len(rnas),
        observed_pair_fraction=len(labels)/(len(molecules)*len(rnas)),
        unique_nonempty_murcko_scaffolds=len({r['scaffold'] for r in valid if r['scaffold']}),
        unique_nonempty_generic_scaffolds=len({r['generic_scaffold'] for r in valid if r['generic_scaffold']}),
        compounds_without_ring_scaffold=sum(not r['scaffold'] for r in valid),
        compounds_with_disconnected_components=sum(r['disconnected_components']>1 for r in valid),
        positive_pairs_per_compound=summary([by_compound[molecule] for molecule in molecules]),
        negative_pairs_per_compound=summary([negatives_by_compound[molecule] for molecule in molecules]),
        top10_compounds_positive_pair_fraction=sum(count for _,count in by_compound.most_common(10))/len(positives),
        available_fields=['SMILES','Sequence','Structure','Label'],
        absent_fields=['parent_rna_id','pdb_id','chain_id','fragment_start','binding_site','assay_type',
                       'label_source','affinity_value','affinity_unit','publication','experimental_conditions'])


def split_audit(rows):
    chemicals = {row[0] for row in rows}
    parts = {name:set((ROOT/'dataset_cv_best'/f'smi_{suffix}1.txt').read_text().splitlines())
             for name,suffix in [('train','train'),('validation','valid'),('test','test')]}
    if set.union(*parts.values()) != chemicals or any(parts[left]&parts[right]
        for left,right in [('train','validation'),('train','test'),('validation','test')]):
        raise ValueError('CV1 lists must cover the chemicals without overlap')
    info = {smiles:chemical_info(smiles) for smiles in chemicals}
    fingerprints = {smiles:AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(smiles),2,nBits=2048)
                    for smiles in chemicals}
    train_molecules = sorted(parts['train'])
    train_fingerprints = [fingerprints[smiles] for smiles in train_molecules]
    result = {name:dict(compounds=len(ids),pairs=sum(row[0] in ids for row in rows),
        positive_pairs=sum(row[0] in ids and row[3]=='1' for row in rows)) for name,ids in parts.items()}
    for name in ('validation','test'):
        shared_scaffolds = {info[s]['scaffold'] for s in parts['train'] if info[s]['scaffold']}
        rna_sets = {part:{(row[1],row[2]) for row in rows if row[0] in parts[part]} for part in ('train',name)}
        positive_sets = {part:{(row[1],row[2]) for row in rows if row[0] in parts[part] and row[3]=='1'} for part in ('train',name)}
        neighbors = []
        for smiles in sorted(parts[name]):
            similarities = DataStructs.BulkTanimotoSimilarity(fingerprints[smiles],train_fingerprints)
            index = int(np.argmax(similarities))
            neighbors.append(dict(smiles=smiles,nearest_train_smiles=train_molecules[index],
                                  max_morgan_tanimoto=float(similarities[index])))
        result[name].update(canonical_compound_overlap_with_train=len(
            {info[s]['canonical'] for s in parts[name]} & {info[s]['canonical'] for s in parts['train']}),
            compounds_with_nonempty_scaffold_seen_in_train=sum(info[s]['scaffold'] in shared_scaffolds for s in parts[name]),
            exact_rna_overlap_with_train=len(rna_sets[name]&rna_sets['train']),
            exact_rna_total=len(rna_sets[name]),positive_rna_overlap_with_train=len(positive_sets[name]&positive_sets['train']),
            positive_rna_total=len(positive_sets[name]),nearest_train_tanimoto=summary([row['max_morgan_tanimoto'] for row in neighbors]),
            compounds_with_nearest_train_tanimoto_ge_08=sum(row['max_morgan_tanimoto']>=.8 for row in neighbors),
            nearest_train_neighbors=neighbors)
    return result


def local_additional_files(training):
    train_inputs = set(map(tuple,(row[:3] for row in training)))
    train_molecules = {chemical_info(row[0])['canonical'] for row in training}
    report = {}
    for path in sorted((ROOT/'data').glob('SMRTnet_benchmark*.txt')):
        rows = read_rows(path,5)
        inputs = [row[1:] for row in rows]
        result = inventory(inputs)
        result.update(sha256=digest(path),length_mismatches=sum(len(row[1])!=len(row[2]) for row in inputs),
            rows_shorter_than31=sum(len(row[1])<31 for row in inputs),
            exact_input_overlap_with_training=sum(tuple(row[:3]) in train_inputs for row in inputs),
            unique_canonical_compounds_shared_with_training=len({entry['canonical'] for entry in
                [chemical_info(smiles) for smiles in {row[0] for row in inputs}] if entry} & train_molecules),
            role='released evaluation data; no labels used for model evaluation or training in this audit')
        report[path.name]=result
    natural = ROOT/'data/natural_compounds.txt'
    rows = read_rows(natural,2)
    molecules = {row[1] for row in rows}
    entries = [chemical_info(smiles) for smiles in molecules]
    report[natural.name]=dict(rows=len(rows),unique_smiles=len(molecules),invalid_smiles=sum(entry is None for entry in entries),
        has_rna_or_binding_labels=False,role='unlabelled screening compounds; not supervised training pairs',sha256=digest(natural))
    return report


def benchmark_diagnostics(output_dir):
    """Keep source row numbers and the original strings for manual reconciliation."""
    files = {path.name:read_rows(path,5)
             for path in sorted((ROOT/'data').glob('SMRTnet_benchmark*.txt'))}
    issues = []
    for name,rows in files.items():
        labels = defaultdict(set)
        for row in rows:
            labels[tuple(row[1:4])].add(row[4])
        for index,row in enumerate(rows,1):
            reasons = []
            if len(row[2]) != len(row[3]):
                reasons.append('sequence_structure_length_mismatch')
            if set(row[2])-set('AUCG'):
                reasons.append('invalid_sequence_character')
            if set(row[3])-set('.()'):
                reasons.append('invalid_structure_character')
            if len(labels[tuple(row[1:4])])>1:
                reasons.append('conflicting_exact_input_labels')
            if reasons:
                issues.append([name,index,';'.join(reasons),row[0],row[1],len(row[2]),len(row[3]),
                               row[4],row[2],row[3]])
    with (output_dir/'benchmark_issues.tsv').open('w',newline='') as handle:
        writer = csv.writer(handle,delimiter='\t')
        writer.writerow(['file','row_number','issue','source_index','smiles','sequence_length',
                         'structure_length','label','sequence','structure'])
        writer.writerows(issues)

    full = files['SMRTnet_benchmark.txt']
    subsets = [row for name,rows in files.items() if name!='SMRTnet_benchmark.txt' for row in rows]
    full_counts = Counter(tuple(row[1:]) for row in full)
    subset_counts = Counter(tuple(row[1:]) for row in subsets)
    full_extra,subset_extra = full_counts-subset_counts,subset_counts-full_counts
    with (output_dir/'benchmark_full_subset_differences.tsv').open('w',newline='') as handle:
        writer = csv.writer(handle,delimiter='\t')
        writer.writerow(['side','file','row_number','source_index','smiles','sequence','structure','label'])
        for side,counts in [('full_only',full_extra),('subsets_only',subset_extra)]:
            remaining = counts.copy()
            for name,rows in files.items():
                if (name=='SMRTnet_benchmark.txt') != (side=='full_only'):
                    continue
                for index,row in enumerate(rows,1):
                    key = tuple(row[1:])
                    if remaining[key]:
                        writer.writerow([side,name,index,*row])
                        remaining[key]-=1
    return dict(flagged_rows_across_files=len(issues),full_rows=len(full),subset_rows=len(subsets),
        full_only_row_occurrences=sum(full_extra.values()),subset_only_row_occurrences=sum(subset_extra.values()),
        comparison_key=['SMILES','Sequence','Structure','Label'],
        note='Full benchmark and subsets describe overlapping data; do not add their row counts together',
        issue_file='benchmark_issues.tsv',full_subset_difference_file='benchmark_full_subset_differences.tsv')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=ROOT/'retrieval/runs/data_audit')
    args = parser.parse_args()
    source = ROOT/'data/SMRTnet_data.txt'
    rows = read_rows(source,4)
    report = dict(source=str(source),source_sha256=digest(source),script_sha256=digest(Path(__file__)),
        training=inventory(rows),cv1=split_audit(rows),additional_local_data=local_additional_files(rows),
        model_metrics_evaluated=False,test_performance_evaluated=False,source_inputs_modified=False,
        scaffold_note='Nonempty Murcko scaffolds only; acyclic chemicals are not counted as one scaffold family',
        missing_provenance_note='Fields are absent from the TSV; raw PDB or source publications may permit recovery')
    args.output_dir.mkdir(parents=True,exist_ok=False)
    report['benchmark_diagnostics'] = benchmark_diagnostics(args.output_dir)
    (args.output_dir/'data_audit.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps({key:report['training'][key] for key in ('rows','label_counts','unique_compounds_canonical',
        'unique_rna_sequence_structure','exact_duplicate_rows','conflicting_exact_input_pairs','unbalanced_fraction')},indent=2))
    print(f'Read-only audit saved to {args.output_dir}/data_audit.json')


if __name__=='__main__':
    main()
