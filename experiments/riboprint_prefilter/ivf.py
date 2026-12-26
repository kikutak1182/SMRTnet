"""Approximate inverted-file and exact FAISS comparisons, same frozen inputs."""
from collections import defaultdict
import os
from pathlib import Path
import platform
from time import perf_counter

import faiss
import numpy as np

from experiments.riboprint_prefilter.benchmark import BIG, OUT, timed, vectors
from retrieval.retrieval_validation_audit import catalogue, read_json, sha, write_csv, write_json


def evaluate(label, fold, x, q, y, nlist, probes):
    t = perf_counter()
    flat = faiss.IndexFlatIP(256)
    flat.add(x)
    flat_s = perf_counter() - t
    reps = 3 if label == 'rna1m' else 9
    answers, flat_ms = timed(lambda v: flat.search(v[None], 100), q, reps)
    original = np.vstack([a[1] for a in answers])
    del flat
    t = perf_counter()
    quantizer = faiss.IndexFlatIP(256)
    ivf = faiss.IndexIVFFlat(quantizer, 256, nlist, faiss.METRIC_INNER_PRODUCT)
    ivf.cp.seed = 42
    ivf.cp.niter = 10
    ivf.train(x[:min(len(x), 65536)])
    ivf.add(x)
    build = perf_counter()-t
    size = np.array([ivf.invlists.list_size(i) for i in range(nlist)])
    assert size.sum() == len(x)
    print(label, fold, 'build', build)
    for p in [0, *probes]:
        if p:
            ivf.nprobe = p
            out, ms = timed(lambda v: ivf.search(v[None], 100), q, reps)
            results = np.vstack([a[1] for a in out])
            scanned = [size[quantizer.search(v[None], p)[1][0]].sum() for v in q]
            assert (results >= 0).all()
        else:
            results, ms, scanned = original, flat_ms, [len(x)]*len(q)
        for i, (a, b) in enumerate(zip(original, results)):
            lost = np.setdiff1d(a, b)
            yield dict(sample=label, fold=fold, nlist=nlist, probes=p, n=len(x),
                       build_s=build if p else flat_s, ms=ms[i], full_dots=scanned[i],
                       matched=100-len(lost), dropped=int(y[i, lost].sum()) if y is not None else 0,
                       recall=y[i, b].sum()/y[i].sum() if y is not None else 0)


def main():
    data = catalogue()
    faiss.omp_set_num_threads(1)
    groups = defaultdict(list)
    for f, sp in data['splits'].items():
        c, r = vectors(f, sp)
        test = sp['test']
        truth = np.zeros((len(test), len(r)), bool)
        for i, cid in enumerate(test):
            truth[i, sorted(data['positive'][cid])] = True
        for row in evaluate('c2r', f, r, c[test], truth, 64, [4, 8, 16, 32, 48]):
            groups[row['sample'], row['probes']].append(row)
    assert sha(BIG) == read_json(OUT/'scale_data/checks.json')['sha256']
    sp = data['splits'][1]
    c, _ = vectors(1, sp)
    for row in evaluate('rna1m', 1, np.load(BIG), c[sp['test']], None, 1024,
                        [4, 16, 32, 64, 128, 256, 512]):
        groups[row['sample'], row['probes']].append(row)
    results = []
    for (sample, probes), rows in groups.items():
        def col(key):
            return np.array([r[key] for r in rows])
        folds = np.unique(col('fold'))
        def macro(key):
            return np.mean([np.mean(col(key)[col('fold') == f]) for f in folds])
        results.append(dict(sample=sample, queries=len(rows), nlist=rows[0]['nlist'],
                            probes=probes or 'flat', mean_scanned=col('full_dots').mean(),
                            mean_build_s=macro('build_s'), median_ms=np.median(col('ms')),
                            p95_ms=np.percentile(col('ms'), 95), matched=col('matched').mean()/100,
                            worst=col('matched').min()/100, equal_sets=np.sum(col('matched')==100),
                            recall=macro('recall') if sample=='c2r' else '',
                            dropped=col('dropped').sum() if sample=='c2r' else ''))
    write_csv(OUT/'ivf.csv', results)
    write_json(OUT/'ivf.json', dict(job=os.getenv('JOB_ID'), host=platform.node(),
               faiss=faiss.__version__, script=sha(Path(__file__)), output=sha(OUT/'ivf.csv')))


if __name__ == '__main__':
    main()
