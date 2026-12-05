"""CV1 experiments: more negatives, all positives, and refreshed hard mining."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))

from retrieval import cv1_baseline as base
from retrieval.cv1_step2 import (METRICS, compare_queries, selected_row, verify_control_replay,
                                verify_same_initialization, write_tsv)
from retrieval.compare_epochs import evaluate_embeddings, project_features, sha256
from retrieval.dataset import prepare_interaction_dataset, read_interactions, released_cv_split
from retrieval.search_candidates import CONDITIONS, TrainingCandidates, batch_masks, rank_pools


def initialize(hidden, dimension, seed, device):
    from rna_model_runtime.runtime import _ProjectionHead
    torch.manual_seed(seed)
    if device.type=='cuda':
        torch.cuda.manual_seed_all(seed)
    heads = [_ProjectionHead(256,hidden,dimension) for _ in range(2)]
    return base.CachedProjectionModel(*heads,.07).to(device)


def payload(model, manifest, hidden, dimension, epoch, steps, metrics, condition):
    return dict(rna_projection={k:v.detach().cpu() for k,v in model.rna_projection.state_dict().items()},
        compound_projection={k:v.detach().cpu() for k,v in model.compound_projection.state_dict().items()},
        logit_scale=model.logit_scale.detach().cpu(),projection_dim=dimension,projection_hidden_dim=hidden,
        **{key:manifest[key] for key in ('base_checkpoint','base_checkpoint_sha256','split_policy',
            'split_sha256','backbone_cv_fold','training_seed','feature_policy','feature_runtime_fingerprint',
            'feature_cache_sha256','source_sha256')},
        seed=manifest['training_seed'],epoch=epoch,steps=steps,validation_metrics=metrics,
        condition=asdict(condition),loss_name=condition.loss,hyperparameters=manifest['hyperparameters'])


def train_condition(run, condition, seed, args, expected, cache, prepared, splits):
    rna_features,compound_features,hidden,dimension,compound_ids = cache
    device = torch.device(args.device)
    run.mkdir(parents=True,exist_ok=False)
    (run/'checkpoints').mkdir()
    (run/'validation').mkdir()
    start = time.monotonic()
    manifest = {**expected,'experiment':'cv1_search_objectives','condition':asdict(condition),
        'training_seed':seed,'feature_source_run':str(args.feature_run),
        'feature_cache_sha256':sha256(args.feature_run/'features.npz'),
        'unknown_pairs_treated_as_weak_negatives':condition.scope=='catalogue',
        'known_positive_exclusion':'all train positives excluded from negatives, including single-positive runs',
        'mining_policy':'current model in eval mode, refreshed before each epoch, train queries/labels only',
        'source_inputs_modified':False,'runtime_verification_status':'passed',
        'hyperparameters':dict(epochs=args.epochs,compounds_per_batch=2,learning_rate=.001,
            weight_decay=.0001,temperature=.07,max_grad_norm=1.),
        'code_sha256':{name:sha256(ROOT/'retrieval'/name) for name in (
            'cv1_search_objectives.py','search_candidates.py','losses.py','train.py','cv1_baseline.py')}}
    base.write_json(run/'run_manifest.json',{**manifest,'status':'running'})
    model = initialize(hidden,dimension,seed,device)
    rna_tensor = torch.from_numpy(rna_features).to(device)
    compound_tensor = torch.from_numpy(compound_features).to(device)
    positions = {int(cid):index for index,cid in enumerate(compound_ids)}
    candidates = TrainingCandidates(splits.train,len(rna_features))
    validation_ids,labels = base.validation_relevance(splits.validation)
    query_features = compound_features[[positions[cid] for cid in validation_ids]]
    rna_names = [f'rna_{index:06d}' for index in range(len(rna_features))]
    optimizer = torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    rows, sampling_rows, mining_rows = [],[],[]
    steps = 0
    best = None
    sampling_hash = hashlib.sha256()
    base.write_json(run/'training_candidate_inventory.json',[
        dict(compound_id=int(cid),known_positive_count=len(candidates.positive[int(cid)]),
             original_label0_count=len(candidates.label0[int(cid)]),
             eligible_negative_count=len(candidates.pool(int(cid),condition.scope)))
        for cid in candidates.compound_ids])

    def record(epoch, mean_loss):
        nonlocal best
        model.eval()
        rna = project_features(model.rna_projection,rna_features,dimension)
        compounds = project_features(model.compound_projection,query_features,dimension)
        metrics,queries = evaluate_embeddings(rna,compounds,rna_names,labels)
        row = dict(epoch=epoch,steps=steps,train_loss=mean_loss,**metrics)
        rows.append(row)
        base.write_json(run/'validation'/f'epoch{epoch}_queries.json',queries)
        checkpoint = payload(model,manifest,hidden,dimension,epoch,steps,metrics,condition)
        if epoch==0:
            torch.save(checkpoint,run/'checkpoints/projection_epoch0.pt')
        if epoch>0 and (best is None or metrics['recall@100']>best['recall@100']):
            best = row
            torch.save(checkpoint,run/'checkpoints/projection_best.pt')
        base.write_json(run/'summary.json',dict(split='validation',candidate_scope='all_rna',
            test_evaluated=False,selection_metric='recall@100',best_epoch=None if best is None else best['epoch'],
            rows=rows,elapsed_seconds=time.monotonic()-start))
        write_tsv(run/'summary.tsv',rows)
        print(f'{condition.name} seed={seed} epoch={epoch} steps={steps} loss={mean_loss} '
              f'R100={metrics["recall@100"]:.6f} H100={metrics["hit_rate@100"]:.6f}',flush=True)

    with torch.random.fork_rng(devices=[device.index or 0] if device.type=='cuda' else []):
        record(0,None)
    for epoch in range(1,args.epochs+1):
        ranks = None
        if condition.selection=='hard_random':
            model.eval()
            with torch.no_grad():
                # Mining runs through the deployment projection path, not training dropout.
                rna = project_features(model.rna_projection,rna_features,dimension)
                compounds = project_features(model.compound_projection,
                    compound_features[[positions[int(cid)] for cid in candidates.compound_ids]],dimension)
                scores = compounds@rna.T
            ranks = rank_pools(scores,candidates,condition.scope)
            mining_rows.append(dict(epoch=epoch,train_compound_count=len(candidates.compound_ids),
                rna_count=len(rna_features),rank_sha256=hashlib.sha256(
                    b''.join(ranks[int(cid)].tobytes() for cid in candidates.compound_ids)).hexdigest()))
        order = np.random.default_rng(np.random.SeedSequence([seed,epoch,11])).permutation(candidates.compound_ids)
        losses = []
        positive_counts,negative_counts,hard_counts,unknown_counts = [],[],[],[]
        snapshots = []
        model.train()
        for offset in range(0,len(order),2):
            cids = order[offset:offset+2]
            selections = []
            for cid in cids:
                cid = int(cid)
                rng = np.random.default_rng(np.random.SeedSequence([seed,epoch,cid,22]))
                chosen = candidates.select(cid,condition,rng,None if ranks is None else ranks[cid])
                selections.append(chosen)
                pos,neg,hard = chosen
                positive_counts.append(len(pos)); negative_counts.append(len(neg)); hard_counts.append(len(hard))
                unknown_counts.append(len(np.setdiff1d(neg,candidates.label0[cid])))
                sampling_hash.update(np.asarray([epoch,cid,len(pos),len(neg)],dtype=np.int64).tobytes())
                sampling_hash.update(pos.tobytes()); sampling_hash.update(neg.tobytes())
                if epoch in (1,args.epochs):
                    snapshots.append(dict(compound_id=cid,positive_ids=pos.tolist(),
                        negative_ids=neg.tolist() if condition.selection!='all' else None,
                        negative_count=len(neg),negative_sha256=hashlib.sha256(neg.tobytes()).hexdigest(),
                        negative_rule='entire eligible pool' if condition.selection=='all' else 'explicit ids',
                        hard_ids=hard.tolist()))
            rna_ids = (np.arange(len(rna_features)) if condition.selection=='all' else
                np.unique(np.concatenate([values for pos,neg,_ in selections for values in (pos,neg)])))
            positives,negatives = batch_masks(selections,rna_ids,device)
            compound_index = torch.tensor([positions[int(cid)] for cid in cids],device=device)
            rna_index = torch.tensor(rna_ids,device=device)
            optimizer.zero_grad(set_to_none=True)
            logits = model.scores(model.compound_projection(compound_tensor[compound_index]),
                                  model.rna_projection(rna_tensor[rna_index]))
            loss = base.LOSSES[condition.loss](logits,positives,negatives)
            if not bool(torch.isfinite(loss)):
                raise RuntimeError('Nonfinite candidate loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
            steps+=1
            losses.append(float(loss.item()))
        sampling_rows.append(dict(epoch=epoch,compound_visits=len(order),
            mean_positives=float(np.mean(positive_counts)),mean_negatives=float(np.mean(negative_counts)),
            min_negatives=min(negative_counts),max_negatives=max(negative_counts),
            mean_hard_negatives=float(np.mean(hard_counts)),
            mean_unknown_weak_negatives=float(np.mean(unknown_counts)),
            unknown_fraction_of_selected_negatives=sum(unknown_counts)/sum(negative_counts)))
        if snapshots:
            base.write_json(run/f'selected_candidates_epoch{epoch}.json',snapshots)
        write_tsv(run/'sampling_by_epoch.tsv',sampling_rows)
        with torch.random.fork_rng(devices=[device.index or 0] if device.type=='cuda' else []):
            record(epoch,sum(losses)/len(losses))
    base.write_json(run/'mining_audit.json',dict(scope=condition.scope,training_queries_only=True,
        uses_validation_labels=False,uses_test_labels=False,epochs=mining_rows))
    base.write_json(run/'run_manifest.json',{**manifest,'status':'completed',
        'best_epoch':best['epoch'],'best_validation_metrics':{k:best[k] for k in METRICS},
        'sampling_sha256':sampling_hash.hexdigest(),'elapsed_seconds':time.monotonic()-start,
        'torch_version':str(torch.__version__),
        'gpu_name':torch.cuda.get_device_name(device) if device.type=='cuda' else None,
        'peak_gpu_allocated_bytes':torch.cuda.max_memory_allocated(device) if device.type=='cuda' else None})


def verify_reload(run, cache, splits, prepared):
    """Independent CPU checkpoint load and exact full-catalogue validation."""
    rna_features,compound_features,hidden,dimension,compound_ids = cache
    checkpoint = torch.load(run/'checkpoints/projection_best.pt',map_location='cpu',weights_only=False)
    model = initialize(hidden,dimension,checkpoint['training_seed'],torch.device('cpu'))
    model.rna_projection.load_state_dict(checkpoint['rna_projection'],strict=True)
    model.compound_projection.load_state_dict(checkpoint['compound_projection'],strict=True)
    model.logit_scale.data.copy_(checkpoint['logit_scale'])
    model.eval()
    positions = {int(cid):index for index,cid in enumerate(compound_ids)}
    ids,labels = base.validation_relevance(splits.validation)
    rna = project_features(model.rna_projection,rna_features,dimension)
    compound = project_features(model.compound_projection,compound_features[[positions[cid] for cid in ids]],dimension)
    metrics,_ = evaluate_embeddings(rna,compound,[f'rna_{i:06d}' for i in range(len(rna_features))],labels)
    for key,value in metrics.items():
        if not np.isclose(value,checkpoint['validation_metrics'][key],rtol=0,atol=1e-8):
            raise ValueError(f'CPU checkpoint reload changed {key}')
    base.write_json(run/'checkpoint_reload_verification.json',dict(status='passed',device='cpu',
        epoch=checkpoint['epoch'],checkpoint_sha256=sha256(run/'checkpoints/projection_best.pt'),
        full_catalogue_metrics=metrics,test_evaluated=False))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--feature-run',type=Path,default=ROOT/'retrieval/runs/cv1_baseline_seed42')
    parser.add_argument('--output-dir',type=Path,default=ROOT/'retrieval/runs/cv1_search_objectives')
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--epochs',type=int,default=20)
    parser.add_argument('--seeds',type=int,nargs='+',default=[42,43,44])
    parser.add_argument('--conditions',nargs='+',choices=[c.name for c in CONDITIONS],default=[c.name for c in CONDITIONS])
    args = parser.parse_args(argv)
    if args.epochs<1 or len(set(args.seeds))!=len(args.seeds) or any(s<0 for s in args.seeds):
        parser.error('Positive epochs and distinct nonnegative seeds required')
    if len(set(args.conditions))!=len(args.conditions):
        parser.error('Conditions must be unique')
    args.feature_run=args.feature_run.resolve(); args.output_dir=args.output_dir.resolve()
    return args


def main(argv=None):
    args = parse_args(argv)
    device = torch.device(args.device)
    if device.type=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('Submit through the GPU qsub wrapper')
    base_args = base.parse_args(['--feature-run',str(args.feature_run),'--epochs',str(args.epochs)])
    source = read_interactions(base_args.data)
    prepared = prepare_interaction_dataset(source)
    splits = released_cv_split(source,base_args.split_dir,fold=1)
    expected = base.make_manifest(base_args,splits)
    rna_ids = prepared.drop_duplicates('RNAID').sort_values('RNAID').RNAID.to_numpy(dtype=np.int64)
    if not np.array_equal(rna_ids,np.arange(len(rna_ids))):
        raise ValueError('Catalogue IDs must be contiguous')
    active = set(splits.train.CompoundID)|set(splits.validation.CompoundID)
    compound_ids = prepared[prepared.CompoundID.isin(active)].drop_duplicates('CompoundID').sort_values('CompoundID').CompoundID.to_numpy(dtype=np.int64)
    cache = (*base.load_feature_cache(args.feature_run,expected,rna_ids,compound_ids),compound_ids)
    args.output_dir.mkdir(parents=True,exist_ok=False)
    started = time.monotonic()
    conditions = [c for c in CONDITIONS if c.name in args.conditions]
    metadata = dict(experiment='cv1_negative_scope_multi_positive_hard_mining',seeds=args.seeds,
        epochs=args.epochs,conditions=[asdict(c) for c in conditions],feature_source=str(args.feature_run),
        feature_cache_sha256=sha256(args.feature_run/'features.npz'),
        **{k:expected[k] for k in ('source_sha256','split_sha256','base_checkpoint_sha256','feature_policy')},
        job_id=os.environ.get('JOB_ID'),device=args.device,test_evaluated=False,
        selection_metric='recall@100',source_inputs_modified=False,
        code_sha256={n:sha256(ROOT/'retrieval'/n) for n in ('cv1_search_objectives.py','search_candidates.py')})
    base.write_json(args.output_dir/'suite_manifest.json',{**metadata,'status':'running'})
    seed_rows,query_reports = [],{}
    for seed in args.seeds:
        control = args.output_dir/f'baseline_seed{seed}'
        base.main(['--feature-run',str(args.feature_run),'--output-dir',str(control),
            '--device',args.device,'--seed',str(seed),'--epochs',str(args.epochs)])
        old_control = ROOT/'retrieval/runs/cv1_step2'/f'mass_p1_seed{seed}'
        if args.epochs==20 and old_control.exists():
            verify_control_replay(old_control,control)
        for condition in [None,*conditions]:
            if condition is None:
                run,name = control,'baseline'
            else:
                run,name = args.output_dir/f'{condition.name}_seed{seed}',condition.name
                if device.type=='cuda':
                    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
                train_condition(run,condition,seed,args,expected,cache,prepared,splits)
            verify_same_initialization(control,run)
            before_rows = json.loads((control/'summary.json').read_text())['rows'][0]
            after_rows = json.loads((run/'summary.json').read_text())['rows'][0]
            if before_rows!=after_rows:
                raise ValueError('Initial full-catalogue validation differs from the control')
            row = selected_row(run); baseline = selected_row(control)
            change = compare_queries(control,run)
            query_reports[f'{name}_seed{seed}']=change
            seed_rows.append(dict(condition=name,seed=seed,best_epoch=row['epoch'],
                **{k:row[k] for k in METRICS},delta_recall100=row['recall@100']-baseline['recall@100'],
                **{k:change[k] for k in ('improved_queries','worsened_queries','unchanged_queries')},run_dir=str(run)))
            write_tsv(args.output_dir/'seed_results.tsv',seed_rows)
            print(f'Selected {name} seed={seed} epoch={row["epoch"]} R100={row["recall@100"]:.6f}',flush=True)
            gc.collect()
    aggregate = []
    for name in ['baseline',*[c.name for c in conditions]]:
        values = [r for r in seed_rows if r['condition']==name]
        row = dict(condition=name,num_seeds=len(values))
        for key in METRICS:
            row[f'mean_{key}']=float(np.mean([r[key] for r in values]))
            row[f'std_{key}']=float(np.std([r[key] for r in values],ddof=1)) if len(values)>1 else 0.
        row['mean_delta_recall100']=float(np.mean([r['delta_recall100'] for r in values]))
        row['seeds_better_than_baseline']=sum(r['delta_recall100']>1e-12 for r in values)
        aggregate.append(row)
    best = max(aggregate,key=lambda r:r['mean_recall@100'])
    verification_seed = args.seeds[0]
    best_run = args.output_dir/f'{best["condition"]}_seed{verification_seed}'
    if best['condition']=='baseline':
        best_run = args.output_dir/f'baseline_seed{verification_seed}'
    verify_reload(best_run,cache,splits,prepared)
    comparisons = []
    pairs = [('label0_random2_p1','label0_all_p1'),('label0_all_p1','catalogue_all_p1'),
        ('label0_all_p1','label0_all_mass'),('catalogue_all_p1','catalogue_all_mass'),
        ('label0_all_mass','label0_all_per_positive'),('catalogue_all_mass','catalogue_all_per_positive'),
        ('label0_random160','label0_hard32_random128'),('catalogue_random160','catalogue_hard32_random128')]
    for reference,candidate in pairs:
        if not all(any(r['condition']==n for r in seed_rows) for n in (reference,candidate)):
            continue
        changes = []
        for seed in args.seeds:
            ref = args.output_dir/f'{reference}_seed{seed}'; new = args.output_dir/f'{candidate}_seed{seed}'
            report = compare_queries(ref,new)
            comparisons.append(dict(reference=reference,candidate=candidate,seed=seed,
                delta_recall100=selected_row(new)['recall@100']-selected_row(ref)['recall@100'],
                **{k:report[k] for k in ('improved_queries','worsened_queries','unchanged_queries')}))
            changes.append(report)
        query_reports[f'paired_{reference}_to_{candidate}']=changes
    write_tsv(args.output_dir/'summary.tsv',aggregate)
    if comparisons:
        write_tsv(args.output_dir/'paired_comparisons.tsv',comparisons)
    base.write_json(args.output_dir/'query_comparisons.json',query_reports)
    result = dict(**metadata,status='completed',same_initialization_verified=True,
        initial_validation_verified=True,best_mean_condition=best['condition'],
        checkpoint_reload_verified=str(best_run),rows=aggregate,seed_rows=seed_rows,
        elapsed_seconds=time.monotonic()-started)
    base.write_json(args.output_dir/'summary.json',result)
    base.write_json(args.output_dir/'suite_manifest.json',result)
    print(f'Completed suite: {best["condition"]} mean R100={best["mean_recall@100"]:.6f}; test withheld',flush=True)


if __name__=='__main__':
    main()
