"""Continue trained CV1 projections with paired frozen/terminal-tuning controls."""

import argparse
import gc
import json
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rna_retrieval import ModelBundle
from retrieval import cv1_baseline
from retrieval.compare_epochs import sha256
from retrieval.cv1_step2 import METRICS, compare_queries, selected_row, write_tsv
from retrieval.cv1_step4 import train_condition, verify_learned_inference
from retrieval.dataset import read_interactions, prepare_interaction_dataset, released_cv_split
from retrieval.terminal_encoders import load_terminal_checkpoint


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=REPO_ROOT/'retrieval/runs/cv1_terminal_continue')
    parser.add_argument('--source-suite', type=Path, default=REPO_ROOT/'retrieval/runs/cv1_step4')
    parser.add_argument('--model', type=Path, default=REPO_ROOT/'model_distribution/rna_compound_model_epoch20_v1_r2')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--seeds', type=int, nargs='+', default=[42,43,44])
    args = parser.parse_args(argv)
    if args.epochs < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error('epochs must be positive and seeds unique')
    for name in ('output_dir','source_suite','model'):
        setattr(args,name,getattr(args,name).expanduser().resolve())
    return args


def main(argv=None):
    args = parse_args(argv)
    started = time.monotonic()
    original = json.loads((args.source_suite/'suite_manifest.json').read_text())
    if original['status'] != 'completed' or original['test_evaluated']:
        raise ValueError('Use a completed validation-only upstream source')
    source = read_interactions(REPO_ROOT/'data/SMRTnet_data.txt')
    prepared, splits = prepare_interaction_dataset(source), released_cv_split(source)
    expected = cv1_baseline.make_manifest(cv1_baseline.parse_args(['--model',str(args.model)]),splits)
    for key in ('source_sha256','split_sha256','base_checkpoint_sha256','feature_runtime_fingerprint','feature_policy'):
        if original[key] != expected[key]:
            raise ValueError(f'Incompatible upstream source {key}')
    cache_path = args.source_suite/'upstream_inputs.npz'
    if sha256(cache_path) != original['upstream_cache_sha256']:
        raise ValueError('Upstream cache SHA mismatch')
    if json.loads((args.source_suite/'upstream_verification.json').read_text())['status'] != 'passed':
        raise ValueError('Unverified upstream features')
    rna_rows = prepared.drop_duplicates('RNAID').sort_values('RNAID')
    active = set(splits.train.CompoundID)|set(splits.validation.CompoundID)
    compound_rows = prepared[prepared.CompoundID.isin(active)].drop_duplicates('CompoundID').sort_values('CompoundID')
    with np.load(cache_path,allow_pickle=False) as data:
        if not np.array_equal(data['rna_ids'],rna_rows.RNAID) or not np.array_equal(data['compound_ids'],compound_rows.CompoundID):
            raise ValueError('Upstream RNA/compound catalog order mismatch')
        inputs = [data[name].copy() for name in ('rna','compound')]
    initial_path = args.source_suite/'terminal_lr1e-05_seed42/checkpoints/terminal_epoch0.pt'
    initial, initial_metadata = load_terminal_checkpoint(initial_path)
    if initial_metadata['epoch'] != 0 or initial_metadata['base_checkpoint_sha256'] != expected['base_checkpoint_sha256']:
        raise ValueError('Terminal template must be the unchanged CV1 initialization')
    templates = [initial.rna_terminal, initial.compound_terminal]
    for values, template, rows in zip(inputs,templates,(rna_rows,compound_rows)):
        if values.shape != (len(rows),sum(template.widths)) or values.dtype != np.float32 or not np.isfinite(values).all():
            raise ValueError('Invalid upstream input shape/dtype/values')
    warm_sources = {}
    for seed in args.seeds:
        run = args.source_suite/f'head_only_seed{seed}'
        manifest = json.loads((run/'run_manifest.json').read_text())
        if manifest['status'] != 'completed' or manifest['test_evaluated'] or manifest['training_seed'] != seed:
            raise ValueError('Invalid continuation checkpoint run')
        path = run/'checkpoints/projection_best.pt'
        payload = torch.load(path,map_location='cpu',weights_only=False)
        for key in ('base_checkpoint_sha256','source_sha256','split_sha256','feature_runtime_fingerprint'):
            if payload[key] != expected[key]:
                raise ValueError(f'Incompatible warm-start checkpoint {key}')
        if payload['loss_name'] != 'positive_mass' or payload['training_seed'] != seed or payload['projection_dim'] != 128:
            raise ValueError('Use the matched positive-mass CV1 control')
        warm_sources[seed] = (path,payload)
    args.output_dir.mkdir(parents=True,exist_ok=False)
    shutil.copy2(cache_path,args.output_dir/'upstream_inputs.npz')
    query_ids, labels = cv1_baseline.validation_relevance(splits.validation)
    positions = torch.full((int(prepared.CompoundID.max())+1,),-1,dtype=torch.long,device=args.device)
    positions[torch.tensor(compound_rows.CompoundID.to_numpy(),device=args.device)] = torch.arange(len(compound_rows),device=args.device)
    query_positions = [int(positions[cid].item()) for cid in query_ids]
    rna_ids = [f'rna_{int(rid):06d}' for rid in rna_rows.RNAID]
    context = (splits.train,templates,inputs,positions,labels,query_positions,rna_ids,expected)
    conditions = [('head_continue',0.,True),('terminal_lr1e-06',1e-6,False),('terminal_lr1e-05',1e-5,False)]
    metadata = {**expected,'experiment':'cv1_warm_start_terminal_finetuning','seeds':args.seeds,
        'additional_epochs':args.epochs,'projection_learning_rate':1e-4,'source_suite':str(args.source_suite),
        'upstream_cache_sha256':original['upstream_cache_sha256'],'terminal_template_sha256':sha256(initial_path),
        'job_id':os.environ.get('JOB_ID'),'device':args.device,'epoch0_eligible_for_selection':True,
        'warm_start_sources':{str(seed):{'path':str(path),'sha256':sha256(path),'epoch':payload['epoch'],
            'validation_metrics':payload['validation_metrics']} for seed,(path,payload) in warm_sources.items()},
        'code_sha256':{name:sha256(REPO_ROOT/'retrieval'/name) for name in ('cv1_terminal_continue.py','cv1_step4.py','terminal_encoders.py')},
        'optimizer_restarted':True,'fresh_projection_initialization':False}
    cv1_baseline.write_json(args.output_dir/'suite_manifest.json',{**metadata,'status':'running'})
    seed_rows, reports = [], {}
    for seed in args.seeds:
        control = args.output_dir/f'head_continue_seed{seed}'
        path, warm = warm_sources[seed]
        for condition,lr,freeze in conditions:
            run = args.output_dir/f'{condition}_seed{seed}'
            train_condition(args,run,seed,lr,context,warm_start=path,projection_lr=1e-4,freeze_terminal=freeze)
            row, baseline = selected_row(run),selected_row(control)
            change = compare_queries(control,run)
            reports[run.name] = change
            seed_rows.append({'condition':condition,'seed':seed,'encoder_lr':lr,'best_additional_epoch':row['epoch'],
                **{key:row[key] for key in METRICS},'original_recall@100':warm['validation_metrics']['recall@100'],
                'delta_vs_original_recall@100':row['recall@100']-warm['validation_metrics']['recall@100'],
                'delta_vs_continuation_recall@100':row['recall@100']-baseline['recall@100'],
                **{key:change[key] for key in ('improved_queries','worsened_queries','unchanged_queries')},'run_dir':str(run)})
            write_tsv(args.output_dir/'seed_results.tsv',seed_rows)
            print(f"Selected {run.name}: Recall@100={row['recall@100']:.6f}; delta vs continuation={row['recall@100']-baseline['recall@100']:.6f}",flush=True)
            gc.collect()
    aggregates = []
    for condition,lr,_ in conditions:
        values = [row for row in seed_rows if row['condition']==condition]
        row = {'condition':condition,'encoder_lr':lr,'num_seeds':len(values)}
        for key in METRICS:
            row[f'mean_{key}'] = float(np.mean([item[key] for item in values]))
            row[f'std_{key}'] = float(np.std([item[key] for item in values],ddof=1)) if len(values)>1 else 0.
        for key in ('delta_vs_original_recall@100','delta_vs_continuation_recall@100'):
            row[f'mean_{key}'] = float(np.mean([item[key] for item in values]))
        row['seeds_better_than_continuation'] = sum(item['delta_vs_continuation_recall@100']>1e-12 for item in values)
        aggregates.append(row)
    best = max(aggregates,key=lambda row:row['mean_recall@100'])
    fine = max(aggregates[1:],key=lambda row:row['mean_recall@100'])
    candidate = max((row for row in seed_rows if row['condition']==fine['condition']),key=lambda row:row['recall@100'])
    bundle = ModelBundle.load(args.model,device=args.device)
    cv1_baseline.write_json(args.output_dir/'runtime_verification.json',bundle.verify())
    verification = verify_learned_inference(Path(candidate['run_dir']),bundle._backend,inputs,rna_rows,compound_rows,query_positions,labels,rna_ids)
    summary = {**metadata,'status':'completed','rows':aggregates,'seed_rows':seed_rows,
        'best_mean_condition':best['condition'],'learned_inference_verification':verification,
        'same_initialization_verified':True,'elapsed_seconds':time.monotonic()-started}
    write_tsv(args.output_dir/'summary.tsv',aggregates)
    cv1_baseline.write_json(args.output_dir/'summary.json',summary)
    cv1_baseline.write_json(args.output_dir/'query_comparisons.json',reports)
    cv1_baseline.write_json(args.output_dir/'suite_manifest.json',summary)
    print(f"Completed continuation comparison: best mean={best['condition']}; test withheld",flush=True)


if __name__=='__main__':
    main()
