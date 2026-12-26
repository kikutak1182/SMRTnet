"""Freeze all five validation choices, then evaluate the exact retrieval systems."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import os
from pathlib import Path
from time import perf_counter_ns

import faiss
import numpy as np
import torch

from retrieval.bidirectional_cv import save_json
from retrieval.bidirectional_report import measure
from retrieval.dual_index import IPIndex
from retrieval.dual_pack import DEFAULT, BASE, PRIMARY, checked_inputs, labels, recall
from retrieval.dual_portable import Encoder
from retrieval.retrieval_validation_audit import ROOT, catalogue, read_json, sha, write_csv

LEGACY = ROOT/'results/multiview_20261216/folds.csv'
BENCH = ('c200','top3','compact128','compact256',PRIMARY,'fusion')
METRICS = ('compound_recall100','compound_recall10','compound_recall500','compound_precision100',
           'compound_micro_recall100','compound_hit100','compound_mrr','compound_map',
           'rna_recall5','rna_hit1','rna_mrr','labelled_auroc','labelled_ap')


def protocol(root):
    selections = {}
    for f in range(1,6):
        directory = root/f'fold{f}'
        path = directory/'selection.json'
        selection = read_json(path)
        if selection['fold'] != f or selection['primary'] != PRIMARY:
            raise ValueError('Wrong selection')
        for name, digest in selection['files'].items():
            if sha(directory/name) != digest:
                raise ValueError(f'Changed export: {directory/name}')
        for name, digest in selection['sources'].items():
            if sha(ROOT/'retrieval'/name) != digest:
                raise ValueError(f'Changed encoder: {name}')
        selections[str(f)] = dict(sha256=sha(path), selected=selection['selected'],
                                  secondary=selection['secondary'], inputs=selection['inputs'])
    sources = [LEGACY,ROOT/'data/SMRTnet_data.txt',ROOT/'scripts/hpc/run_dual_final.sh',
               *(ROOT/'retrieval'/name for name in ('dual_report.py','bidirectional_report.py',
                 'retrieval_validation_audit.py','bidirectional_cv.py')),
               *(ROOT/f'dataset_cv_best/smi_{part}{f}.txt'
                 for f in range(1,6) for part in ('train','valid','test'))]
    return dict(primary=PRIMARY, baseline='c200', metric='compound_recall100',
                aggregation='macro within each public compound split, equal weights over 5 folds',
                ranking='all 6129 canonical input records, float32 dot descending then ascending ID',
                selection='top 3 of 11 by validation Recall@100 per fold, three seeds each, train RNA SVD',
                secondary='other dimensions, fusion, individual recipes, reverse public and labelled metrics',
                benchmark=list(BENCH), folds=selections,
                sources={str(p.relative_to(ROOT)):sha(p) for p in sources})


def load_fold(base, directory, data, f):
    split = data['splits'][f]
    selection = read_json(directory/'selection.json')
    pairs, paths, models = checked_inputs(base,f,split)
    if selection['split'] != split or selection['inputs'] != paths:
        raise ValueError('Fold or input mismatch')
    with np.load(directory/'vectors.npz') as vectors:
        for key in ('top3',PRIMARY,'fusion'):
            pairs[key] = vectors[key+'_compound'],vectors[key+'_rna']
    for dim in (128,256):
        pairs[f'compact{dim}'] = tuple(x[:,:dim].copy() for x in pairs[PRIMARY])
    va = split['validation']
    val = labels(data,va)
    scores = {name:recall(v,va,val) for name,v in pairs.items()}
    if scores.keys()!=selection['validation'].keys():
        raise ValueError('Changed model list')
    for name, score in scores.items():
        if abs(score-selection['validation'][name])>1e-8:
            raise ValueError(f'Validation replay mismatch for {name}, fold {f}')
    if sorted(models,key=lambda k:(-scores[k],k))[:3]!=selection['selected']:
        raise ValueError('Validation selection mismatch')
    return pairs,selection


def strata(data, train):
    seen = labels(data,train).any(0)
    seqs = [seq for seq,struct in data['rnas']]
    known = {seqs[i] for i in np.flatnonzero(seen)}
    windows = {s[i:i+30] for s in known for i in range(len(s)-29)}
    same = np.array([s in known for s in seqs])
    match = np.array([any(s[i:i+30] in windows for i in range(len(s)-29)) for s in seqs])
    return dict(same_input=seen, same_sequence_other_structure=~seen & same,
                other_sequence_shared_30nt=~same & match, rest=~same & ~match)


def benchmark(directory, data, f, method, pair, test, truth):
    c,r = pair
    idx = IPIndex.load(directory/'index') if method==PRIMARY else IPIndex(r,backend='faiss')
    np.testing.assert_array_equal(idx._vectors(),r)
    np.testing.assert_array_equal(idx.ids,np.arange(len(r)))
    q = c[test]
    row = dict(fold=f,method=method,**idx.verify(q,100),**idx.benchmark(q,100,repeats=80))
    row['faiss_recall100'] = float(np.mean(np.take_along_axis(
        truth,idx.search(q,100)[1],1).sum(1)/truth.sum(1)))
    row.update(smiles_median_ms=None,smiles_p95_ms=None,smiles_recall100=None,
               smiles_max_error=None,smiles_top100_overlap=None)
    if method == PRIMARY:
        model = Encoder(directory/'chem.pt')
        idx.search(model([data['compounds'][test[0]]]),100)
        times, vectors, hits = [], [], []
        for cid in test:
            start = perf_counter_ns()
            v = model([data['compounds'][cid]])
            _, ids = idx.search(v,100)
            times.append((perf_counter_ns()-start)/1e6)
            hits.append(ids[0])
            vectors.append(v[0])
        np.testing.assert_allclose(vectors,q,rtol=1e-4,atol=2e-4)
        expected = np.argsort(-(q @ r.T),kind='stable')[:,:100]
        overlap = sum(np.intersect1d(x,y).size for x,y in zip(expected,hits))/expected.size
        row.update(smiles_median_ms=float(np.median(times)),smiles_p95_ms=float(np.percentile(times,95)),
                   smiles_max_error=float(np.max(np.abs(np.array(vectors)-q))),
                   smiles_top100_overlap=overlap,
                   smiles_recall100=float(np.mean(np.take_along_axis(
                       truth,np.asarray(hits),1).sum(1)/truth.sum(1))))
    return row


def summarize(folds):
    rows = []
    for key in dict.fromkeys(r['method'] for r in folds):
        group = [r for r in folds if r['method']==key]
        if sorted(r['fold'] for r in group)!=list(range(1,6)):
            raise ValueError('Incomplete outer CV')
        row = dict(method=key,min_dim=min(r['dim'] for r in group),max_dim=max(r['dim'] for r in group))
        for metric in METRICS:
            values = [r[metric] for r in group]
            row[metric] = float(np.mean(values))
            row[metric+'_sd'] = float(np.std(values,ddof=1))
        rows.append(row)
    return rows


def score(root,base):
    torch.set_num_threads(1)
    faiss.omp_set_num_threads(1)
    plan = root/'protocol.json'
    if read_json(plan)['protocol']!=protocol(root):
        raise ValueError('Protocol changed')
    data = catalogue()
    with LEGACY.open() as fh:
        prior = {int(x['fold']):float(x['compound_recall100']) for x in csv.DictReader(fh)
                 if x['method']=='c200' and x['protocol']=='public'}
    out = root/'checked'
    results, checks, queries, runtime, groups, choices = [],[],[],[],[],[]
    for f,split in data['splits'].items():
        directory = root/f'fold{f}'
        pairs,sel = load_fold(base,directory,data,f)
        test = split['test']
        y = labels(data,test)
        labelled = y.copy()
        for i,cid in enumerate(test):
            labelled[i, sorted(data['label0'].get(cid,set()))] = True
        masks = strata(data,split['train'])
        np.testing.assert_array_equal(sum(masks.values()),np.ones(y.shape[1]))
        counts = {}
        for method,(c,r) in pairs.items():
            scores = c[test] @ r.T
            m = measure(scores,y,labelled)
            results.append(dict(method=method,fold=f,dim=c.shape[1],queries=len(test),
                                positives=int(y.sum()),**{k:m[k] for k in METRICS}))
            choices.append(dict(fold=f,method=method,validation=sel['validation'][method],
                                rank_selected=sel['selected'].index(method)+1 if method in sel['selected'] else '',
                                secondary_branch=sel['secondary']['branch'] if method=='fusion' else '',
                                secondary_weight=sel['secondary']['weight'] if method=='fusion' else ''))
            order = np.argsort(-scores,kind='stable')[:,:100]
            hits = np.zeros_like(y)
            np.put_along_axis(hits,order,True,axis=1)
            hits &= y
            counts[method] = hits.sum(1)
            np.testing.assert_allclose((hits.sum(1)/y.sum(1)).mean(),m['compound_recall100'])
            for name,mask in masks.items():
                groups.append(dict(fold=f,method=method,group=name,positives=int(y[:,mask].sum()),
                                   retrieved=int(hits[:,mask].sum())))
        for pos,cid in enumerate(test):
            n = int(y[pos].sum())
            a,b = int(counts['c200'][pos]),int(counts[PRIMARY][pos])
            queries.append(dict(fold=f,compound_id=cid,positives=n,c200_hits=a,compact320_hits=b,
                                c200_recall=a/n,compact320_recall=b/n,delta=(b-a)/n))
        c_replay = float((counts['c200']/y.sum(1)).mean())
        checks.append(dict(fold=f,prior_c200=prior[f],replay_c200=c_replay,
                           max_replay_error=sel['errors'],pack_job=sel['job']))
        print('Replayed fold',f,'C delta',c_replay-prior[f],flush=True)
        for name in BENCH:
            runtime.append(benchmark(directory,data,f,name,pairs[name],test,y))
    summary = summarize(results)
    if read_json(plan)['protocol'] != protocol(root):
        raise ValueError('Inputs changed during scoring')
    out.mkdir(exist_ok=False)
    for key,rows in dict(folds=results,summary=summary,queries=queries,benchmark=runtime,
                         support=groups,selection=choices).items():
        write_csv(out/(key+'.csv'),rows)
    cpu = next((line.split(':')[-1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines()
                if line.startswith('model name')),None)
    save_json(out/'verification.json',dict(folds=checks,job=os.getenv('JOB_ID'),cpu=cpu,
              faiss=faiss.__version__,numpy=np.__version__,torch=torch.__version__,
              protocol_sha256=sha(plan),checked={p.name:sha(p) for p in sorted(out.glob('*.csv'))}))
    for row in summary:
        print(row['method'],round(row['compound_recall100']*100,4))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('freeze','score'))
    p.add_argument('--root',type=Path,default=DEFAULT)
    p.add_argument('--base',type=Path,default=BASE)
    args = p.parse_args()
    if args.stage=='freeze':
        path = args.root/'protocol.json'
        if path.exists() or (args.root/'checked').exists():
            raise FileExistsError('Use a fresh export directory')
        save_json(path,dict(protocol=protocol(args.root),utc=datetime.now(timezone.utc).isoformat()))
        print('Frozen',path,sha(path))
    else:
        score(args.root,args.base)


if __name__=='__main__':
    main()
