"""Paired compound resampling with fixed teachers, plus an audit against positive_pairs."""
from collections import defaultdict
import csv

import numpy as np
import torch
from torch.nn import functional as F

from experiments.riboprint_prefilter.cheap_query import (
    OUTPUT, SOURCE, catalogue, enc, load, rank, references, write_csv,
)

OUT = OUTPUT.parent
B = 20000


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    data = catalogue()
    x = F.normalize(enc.chemical_inputs(data['compounds']), dim=1)
    known = {(int(r['fold']), int(r['compound_id']), int(r['rna_id'])): r
             for r in read(SOURCE/'cases/positive_pairs.csv')}
    totals = {(r['method'], r['policy']): r for r in read(OUTPUT/'summary.csv')
              if r['direction'] == 'c2r'}
    changes, resample = [], []
    groups = defaultdict(lambda: defaultdict(int))
    deltas = defaultdict(list)
    for f, sp in data['splits'].items():
        te = sp['test']
        s = references(data, sp, *load(f, sp), x)[0]
        ranks = {k: rank(v[te]) for k, v in s.items()}
        similarity = (x @ x[sp['train']].T).amax(1).numpy()
        gate = similarity[te] >= np.median(similarity[sp['validation']])
        base = ranks['teacher'] <= 100
        y = np.zeros_like(base)
        for i, cid in enumerate(te):
            y[i, list(data['positive'][cid])] = True
        for method, policy in [('raw', 'direct'), ('ridge', 'direct'), ('blend', 'direct'),
                               ('ridge', 'exit50'), ('ridge', 'top200')]:
            rank1 = ranks[method]
            keep = rank1 <= 100
            if policy == 'exit50':
                keep = np.where(gate[:, None], keep, base)
            if policy == 'top200':
                keep = rank(np.where(rank1 <= 200, -ranks['teacher'], -np.inf)) <= 100
            delta = ((y & keep).sum(1) - (y & base).sum(1)) / y.sum(1)
            deltas[method, policy].append(delta)
            for i, j in zip(*np.nonzero(y)):
                old = known[f, te[i], j]
                assert int(old['compound_to_rna_rank']) == ranks['teacher'][i, j]
                g = groups[method, policy, old['tier']]
                g['positives'] += 1
                g['original'] += int(base[i, j])
                g['final'] += int(keep[i, j])
                g['lost'] += int(base[i, j] and not keep[i, j])
                g['gained'] += int(keep[i, j] and not base[i, j])
                if keep[i, j] != base[i, j]:
                    changes.append(dict(fold=f, compound_id=te[i], rna_id=j, tier=old['tier'],
                                        method=method, policy=policy,
                                        change='lost' if base[i, j] else 'gained',
                                        full_rank=ranks['teacher'][i, j], proxy_rank=rank1[i, j]))
    for (method, policy), folds in deltas.items():
        # Keep each compound together with all its positive labels.
        rng = np.random.default_rng(20261225)
        boot = np.mean([d[rng.integers(len(d), size=(B, len(d)))].mean(1) for d in folds], axis=0)
        obs = np.mean([d.mean() for d in folds])
        ref = totals[method, policy]
        np.testing.assert_allclose(obs, float(ref['recall']) - float(totals['teacher','direct']['recall']))
        for key, field in [('lost', 'dropped'), ('gained', 'gained')]:
            assert sum(groups[method, policy, a][key] for a in "ABCD") == int(ref[field])
        d = np.concatenate(folds)
        lo, hi = np.quantile(boot, [.025, .975])
        resample.append(dict(method=method, policy=policy, queries=len(d), improved=(d>0).sum(),
                             worse=(d<0).sum(), same=(d==0).sum(), delta=obs, p025=lo, p975=hi))
    write_csv(OUT/'bootstrap.csv', resample)
    write_csv(OUT/'turnover.csv', changes)
    write_csv(OUT/'tiers.csv', [dict(method=m, policy=p, tier=a, **v)
              for (m, p, a), v in sorted(groups.items())])


if __name__ == '__main__':
    main()
