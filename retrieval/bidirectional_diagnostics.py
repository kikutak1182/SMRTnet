"""Exact expected recall under random reassignment of RNA queries within each test fold."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from retrieval.bidirectional_cv import DEFAULT, LEGACY, PROTOCOLS, WEIGHTS
from retrieval.retrieval_validation_audit import SEEDS, catalogue, read_json, sha, write_csv


def permutation_control(scores, truth, ks=(5, 10)):
    """Inputs are eligible RNA queries x candidate compounds. No sampling or refitting."""
    if scores.shape != truth.shape or not truth.any(axis=1).all():
        raise ValueError('Each test RNA must have at least one eligible positive')
    ranks = np.argsort(-scores, axis=1, kind='stable')
    normalized = truth / truth.sum(axis=1, keepdims=True)
    positive_mass = normalized.mean(axis=0)
    rows = np.arange(len(truth))[:, None]
    result = {}
    for k in ks:
        if k>truth.shape[1]:
            raise ValueError('Cutoff above library size')
        top = ranks[:, :k]
        exposure = np.bincount(top.ravel(), minlength=truth.shape[1])/len(top)
        actual = float(normalized[rows, top].sum(axis=1).mean())
        # An independently permuted RNA ranking is assigned uniformly to each query.
        expected = float(exposure @ positive_mass)
        result.update({f'recall{k}':actual, f'permuted_recall{k}':expected,
                       f'within_rna_gain{k}':actual-expected, f'random_recall{k}':k/truth.shape[1],
                       f'max_candidate_share{k}':float(exposure.max())})
    return result


def run(root, output):
    import csv
    audit = read_json(output/'verification.json')
    if audit['protocol_sha256'] != sha(root/'protocol.json'):
        raise ValueError('Wrong output directory')
    with (output/'selection.csv').open() as stream:
        hashes={(r['protocol'],int(r['fold']),int(r['seed']),r['method']):r['scores_sha256']
                for r in csv.DictReader(stream)}
    with (output/'folds.csv').open() as stream:
        reference={(r['protocol'],int(r['fold']),r['method']):r for r in csv.DictReader(stream)}
    data=catalogue()
    splits=read_json(root/'splits.json')
    truth=np.zeros((len(data['rnas']),len(data['compounds'])),dtype=bool)
    for cid,rids in data['positive'].items():
        truth[sorted(rids),cid]=True
    output_rows=[]
    for (protocol,fold,method),ref in reference.items():
        if protocol not in PROTOCOLS:
            raise ValueError('Unknown protocol')
        split=splits[protocol][str(fold)]
        if protocol=='public':
            cids,rids=split['test'],np.arange(truth.shape[0])
        else:
            cids,rids=np.arange(truth.shape[1]),split['test']
        truth_all=truth[np.ix_(rids,cids)]
        keep=truth_all.any(axis=1)
        y=truth_all[keep]
        if method=='train_frequency':
            scores=[np.broadcast_to(truth[split['train']].sum(axis=0), y.shape)]
        else:
            scores=[]
            name=method.removesuffix('_ensemble')
            for seed in SEEDS:
                if name=='historical_concat':
                    directory=LEGACY/f'rna_fusion_cv_20261120/fold{fold}/seed{seed}'
                    digest=read_json(directory/'summary.json')['scores_sha256']
                else:
                    directory=root/f'train/{protocol}/fold{fold}/seed{seed}/{name}'
                    digest=hashes[protocol,fold,seed,name]
                path=directory/'test_scores.npz'
                if sha(path)!=digest:
                    raise ValueError('Score changed')
                with np.load(path) as z:
                    scores.append(z['scores'].T[keep])
            if method.endswith('_ensemble'):
                scores=[np.mean(scores,axis=0)]
        vals=[permutation_control(score,y) for score in scores]
        summary={k:float(np.mean([v[k] for v in vals])) for k in vals[0]}
        for k in (5,10):
            np.testing.assert_allclose(summary[f'recall{k}'],float(ref[f'rna_recall{k}']),atol=1e-12,rtol=0)
        output_rows.append(dict(protocol=protocol,method=method,fold=fold,**summary))
    write_csv(output/'rna_permutation.csv',output_rows)
    print('Checked',len(output_rows),'fold means')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=DEFAULT)
    parser.add_argument('--output',type=Path,default=DEFAULT/'audit')
    args=parser.parse_args()
    run(args.root,args.output)
