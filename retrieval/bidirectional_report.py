"""Recompute scores for both directions, independently auditing CV and aggregation."""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from retrieval.bidirectional_cv import (
    DEFAULT, LEGACY, PROTOCOLS, WEIGHTS, EPOCHS, PATIENCE, cold_splits, save_json,
)
from retrieval.retrieval_validation_audit import ROOT, SEEDS, catalogue, read_json, sha, write_csv

R_K = (1, 5, 10, 20)
C_K = (10, 100, 500)


def rank_metrics(scores, truth, ks):
    """One row per query. Order of columns is ascending global candidate ID."""
    if scores.shape != truth.shape or scores.ndim != 2 or not np.isfinite(scores).all():
        raise ValueError('Invalid score orientation or values')
    keep = truth.any(axis=1)
    if not keep.any() or max(ks)>scores.shape[1]:
        raise ValueError('Empty queries or invalid cutoff')
    positives = truth[keep].sum(axis=1)
    order = np.argsort(-scores[keep], axis=1, kind='stable')
    hits = np.take_along_axis(truth[keep], order, axis=1)
    first = np.argmax(hits, axis=1)+1
    qi, ci = np.nonzero(hits)
    idx = np.arange(len(ci)) - np.repeat(np.cumsum(positives)-positives, positives) + 1
    ap = np.bincount(qi, weights=idx/(ci+1))/positives
    metrics = dict(mrr=float(np.mean(1/first)), map=float(np.mean(ap)))
    for k in ks:
        n = hits[:, :k].sum(axis=1)
        rec = n / positives
        discount = 1/np.log2(np.arange(k)+2)
        ideal = np.cumsum(discount)[np.minimum(positives,k)-1]
        dcg = (hits[:, :k]*discount).sum(axis=1)
        values = dict(recall=rec.mean(), precision=n.mean()/k, hit=(n>0).mean(),
                      mrr=np.where(first<=k,1/first,0).mean(), ef=rec.mean()*scores.shape[1]/k,
                      ndcg=(dcg/ideal).mean(), micro_recall=n.sum()/positives.sum(),tp=n.mean())
        metrics.update({f'{field}{k}':float(v) for field,v in values.items()})
    return metrics


def measure(scores, truth, labelled):
    from sklearn.metrics import average_precision_score, roc_auc_score
    reverse = rank_metrics(scores.T, truth.T, R_K)
    forward = rank_metrics(scores, truth, C_K)
    y = truth[labelled]
    observed = scores[labelled]
    if len(np.unique(y))!=2:
        raise ValueError('Need both original labels for binary evaluation')
    return {**{'rna_'+k:v for k,v in reverse.items()},
            **{'compound_'+k:v for k,v in forward.items()},
            'labelled_auroc':float(roc_auc_score(y, observed)),
            'labelled_ap':float(average_precision_score(y, observed))}


def checked_scores(path, cids, rids, ident, expected_train):
    meta = read_json(path/'summary.json')
    if any(meta[k]!=v for k,v in ident.items()):
        raise ValueError(f'Mismatching metadata: {path}')
    if expected_train is not None:
        history = np.array(read_json(path/'history.json'))
        chosen = int(history[:,2].argmax())+1
        if (not np.isfinite(history).all() or not np.array_equal(history[:,0],np.arange(1,len(history)+1))
                or chosen!=meta['epoch'] or meta['validation_recall5']!=history[chosen-1,2]
                or len(history)!=meta['stop_epoch'] or len(history)!=min(EPOCHS, chosen+PATIENCE)
                or meta['train_shape']!=list(expected_train.shape)
                or meta['train_positive_count']!=int(expected_train.sum())):
            raise ValueError(f'Invalid selection, shape, or train positives: {path}')
        best=0
        for i,v in enumerate(history[:,2]):
            if v>history[best,2]:
                best=i
            if i-best>=PATIENCE and i!=len(history)-1:
                raise ValueError('Training continued past patience')
    if sha(path/'best.pt')!=meta['checkpoint_sha256'] or sha(path/'test_scores.npz')!=meta['scores_sha256']:
        raise ValueError(f'SHA mismatch: {path}')
    with np.load(path/'test_scores.npz') as z:
        np.testing.assert_array_equal(z['compound_ids'], cids)
        np.testing.assert_array_equal(z['rna_ids'], rids)
        scores=z['scores']
    if scores.shape!=(len(cids),len(rids)) or not np.isfinite(scores).all():
        raise ValueError('Invalid test scores')
    return meta,scores


def aggregate(rows, keys):
    groups=defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    metrics=[k for k in rows[0] if k.startswith(('rna_','compound_','labelled_'))]
    result=[]
    for ids, items in groups.items():
        values = {k:float(np.mean([row[k] for row in items])) for k in metrics}
        result.append({**dict(zip(keys,ids)),**values})
    return result


def summarize(folds):
    groups=defaultdict(list)
    for row in folds:
        groups[row['protocol'],row['method']].append(row)
    result=[]
    for (protocol,method),items in groups.items():
        items=sorted(items,key=lambda r:r['fold'])
        if [r['fold'] for r in items]!=[1,2,3,4,5]:
            raise ValueError('Expected five folds')
        for metric in items[0]:
            if metric in ('fold','method','protocol'):
                continue
            v=[i[metric] for i in items]
            result.append(dict(protocol=protocol,method=method,metric=metric,mean=float(np.mean(v)),
                               fold_sd=float(np.std(v,ddof=1)),**{f'fold{i+1}':n for i,n in enumerate(v)}))
    return result


def collect(root, output):
    p=read_json(root/'protocol.json')
    version=sha(root/'protocol.json')
    for name,digest in p['training_files'].items():
        if sha(ROOT/name)!=digest:
            raise ValueError(f'Frozen source changed: {name}')
    for name,digest in p['assets'].items():
        if sha(root/name)!=digest:
            raise ValueError(f'Frozen inputs changed: {name}')
    data=catalogue()
    splits=read_json(root/'splits.json')
    if (splits['public']!={str(k):v for k,v in data['splits'].items()}
            or splits['cold_rna']!={str(k):v for k,v in cold_splits(data['rnas']).items()}):
        raise ValueError('Split mismatch')
    truth=np.zeros((len(data['compounds']),len(data['rnas'])),bool)
    zeros=np.zeros_like(truth)
    for cid,rids in data['positive'].items():
        truth[cid,sorted(rids)]=True
    for cid,rids in data['label0'].items():
        zeros[cid,sorted(rids)]=True
    assert not (truth&zeros).any() and (truth|zeros).sum()==len(data['rows'])
    rows,counts,selection,ensembles=[],[],[],[]
    all_c, all_r = np.arange(truth.shape[0]),np.arange(truth.shape[1])
    jobs=set()
    for protocol in PROTOCOLS:
        public=protocol=='public'
        for fold in range(1,6):
            split=splits[protocol][str(fold)]
            cids,rids=(split['test'],all_r) if public else (all_c,split['test'])
            train=truth[split['train'],:] if public else truth[:,split['train']]
            test=truth[np.ix_(cids,rids)]
            labelled=(truth | zeros)[np.ix_(cids,rids)]
            if public:
                train_r = (truth|zeros)[split['train']].any(0).nonzero()[0]
                valid_r = (truth|zeros)[split['validation']].any(0).nonzero()[0]
            else:
                train_r,valid_r=split['train'],split['validation']
            seq=lambda ids: {data['rnas'][i][0] for i in ids}
            st,sv,se=seq(train_r),seq(valid_r),seq(np.array(rids)[test.any(0)])
            overlaps=[len(st&sv),len(st&se),len(sv&se)]
            if not public and any(overlaps):
                raise ValueError('Cold RNA sequence overlap')
            counts.append(dict(protocol=protocol,fold=fold,train_sequences=len(st),validation_sequences=len(sv),
                test_query_sequences=len(se),train_validation_overlap=overlaps[0],train_test_overlap=overlaps[1],
                validation_test_overlap=overlaps[2],train_positives=int(train.sum()),
                test_positives=int(test.sum()),test_label_zero=int(labelled.sum()-test.sum()),
                rna_queries=int(test.any(0).sum()),compound_candidates=len(cids),
                compound_queries=int(test.any(1).sum()),rna_candidates=len(rids)))
            methods=[f'w{w}' for w in WEIGHTS]+(['historical_concat'] if public else [])
            for method in methods:
                values=[]
                for seed in SEEDS:
                    common=dict(fold=fold,seed=seed)
                    if method=='historical_concat':
                        path=LEGACY/f'rna_fusion_cv_20261120/fold{fold}/seed{seed}'
                        meta,scores=checked_scores(path,cids,rids,dict(**common,status='passed'),None)
                    else:
                        path=root/f'train/{protocol}/fold{fold}/seed{seed}/{method}'
                        ident=dict(**common,protocol=protocol,reverse_percent=int(method[1:]),protocol_sha256=version)
                        meta,scores=checked_scores(path,cids,rids,ident,train)
                        jobs.add(meta['job_id'])
                        selection.append(dict(protocol=protocol,method=method,**common,
                            **{k:meta[k] for k in ('epoch','stop_epoch','validation_recall5','checkpoint_sha256','scores_sha256')}))
                    values.append(scores)
                    rows.append(dict(protocol=protocol,method=method,**common,**measure(scores,test,labelled)))
                ensembles.append(dict(protocol=protocol,method=method+'_ensemble',fold=fold,
                                      **measure(np.mean(values,axis=0),test,labelled)))
            if not public:
                # Same ranked list for every test RNA, computed using train positives only.
                scores=np.broadcast_to(train.sum(1)[:,None],test.shape)
                rows.append(dict(protocol=protocol,method='train_frequency',fold=fold,seed=0,
                                 **measure(scores,test,labelled)))
            print('Checked',protocol,fold,flush=True)
    if len(selection)!=len(PROTOCOLS)*len(SEEDS)*5*len(WEIGHTS):
        raise ValueError('Incomplete model coverage')
    folds=aggregate(rows,['protocol','method','fold'])
    summary=summarize(folds+ensembles)
    # Cross-check the independent implementations on the same saved test scores.
    import csv
    with (ROOT/'reports/rna_fusion_cv_20261120/summary.csv').open() as f:
        original=next(row for row in csv.DictReader(f) if row['method']=='pre_projection_concat')
    checked=0
    for row in summary:
        if row['method']=='historical_concat':
            name=row['metric'].replace('rna_','reverse_').replace('compound_','forward_')
            if name in original:
                np.testing.assert_allclose(row['mean'],float(original[name]),rtol=0,atol=1e-12)
                checked+=1
    assert checked>=25
    output.mkdir(parents=True,exist_ok=True)
    for name,table in [('summary',summary),('folds',folds+ensembles),('per_seed',rows),
                       ('splits',counts),('selection',selection)]:
        write_csv(output/(name+'.csv'),table)
    save_json(output/'verification.json',dict(protocol_sha256=version,verified_new_runs=len(selection),
        reused_runs=15,matched_historical_metrics=checked,aggregation='query -> seed -> equal folds',
        training_jobs=sorted(jobs),cold_rna_sequence_overlap=0,analysis_sha256=sha(Path(__file__))))
    print('Verified',len(selection),'new runs and',checked,'historical metrics')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=DEFAULT)
    parser.add_argument('--output',type=Path,default=DEFAULT/'audit')
    args=parser.parse_args()
    collect(args.root,args.output)
