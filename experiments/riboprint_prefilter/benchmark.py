"""Benchmark single-query search. No training or query encoding in the timer."""
from collections import defaultdict
import os
import platform
from pathlib import Path
from time import perf_counter, perf_counter_ns

import faiss
import numpy as np

from experiments.riboprint_prefilter.index import Index, DEFAULT_LIB
from retrieval.retrieval_validation_audit import (ROOT, catalogue, read_json, sha, write_csv,
                                                   write_json)

OUT = ROOT / 'results/riboprint_prefilter'
BIG = ROOT / 'runs/riboprint_prefilter/rna_1m.npy'


def vectors(f, split):
    path = ROOT / f'runs/dual_inductive_20261216/fold{f}.npz'
    meta = read_json(path.with_suffix('.json'))
    assert meta['split'] == split and sha(path) == meta['embeddings_sha256']
    off = 256 * meta['selected'].index('masked')
    with np.load(path) as z:
        c, r = [z[name][:, off:off+256].copy() for name in ('compound', 'rna')]
    return c, r


def timed(fn, queries, repeats):
    # Median for each query, then summarize across queries. No I/O or label reads.
    fn(queries[0])
    fn(queries[1])
    times = np.zeros((repeats, len(queries)))
    output = []
    for rep in range(repeats):
        for i, q in enumerate(queries):
            t = perf_counter_ns()
            result = fn(q)
            times[rep, i] = (perf_counter_ns() - t) * 1e-6
            if not rep:
                output.append(result)
    return output, np.median(times, axis=0)


def run(f, label, train, x, q, qids, k, y, rows, builds, batches):
    large = label == 'rna1m'
    reverse = label == 'r2c'
    n = len(x)
    reps = 3 if large or reverse else 9
    print('Start', f, label, n, len(q), flush=True)
    t = perf_counter()
    flat = faiss.IndexFlatIP(256)
    flat.add(x)
    builds.append(dict(fold=f, sample=label, method='faiss', seconds=perf_counter()-t,
                       extra_bytes=0))
    def faiss_one(v):
        s, i = flat.search(v[None], k)
        return s[0], i[0], n
    brute, flat_ms = timed(faiss_one, q, reps)
    batch, batch_ms = timed(lambda z: flat.search(z, k), [q, q], 2)
    batches.append(dict(fold=f, sample=label, queries=len(q), method='faiss',
                        ms_per_query=float(batch_ms.mean()/len(q))))
    del flat
    ref = None

    def record(method, answers, ms, faithful=False):
        nonlocal ref
        if ref is None:
            ref = answers
        for i, (score, ids, count) in enumerate(answers):
            rp, original, _ = ref[i]
            if faithful:
                np.testing.assert_array_equal(ids, original)
                np.testing.assert_array_equal(score, rp)
            same = np.isin(ids, original)
            row = dict(sample=label, fold=f, method=method, query_id=int(qids[i]),
                       k=k, n=n, full_dots=count, matched=int(same.sum()),
                       ordered=int(np.array_equal(ids, original)), ms=ms[i],
                       positives=0, hits=0, dropped=0, added=0, passed_positives=0)
            if y is not None:
                base = y[i, original].sum()
                row.update(positives=int(y[i].sum()), hits=int(y[i, ids].sum()),
                           dropped=int(base-y[i, ids[same]].sum()), added=int(y[i, ids[~same]].sum()))
                if method in ('faiss', 'full'):
                    row['passed_positives'] = int(y[i].sum())
                else:
                    a, b, visited = idx.search(q[i], k, audit=True, **opt)
                    np.testing.assert_array_equal(ids, b)
                    assert len(np.unique(visited)) == count
                    row['passed_positives'] = int(y[i, visited].sum())
            rows.append(row)

    variants = [('identity', 256)]
    if not reverse:
        variants += [('balanced', 64), ('catalogue', 64), ('joint', 64)]
        variants += [('balanced', w) for w in [16, 32, 48, 96, 128]]
    for proj, width in variants:
        name = proj + str(width)
        t = perf_counter()
        idx = Index(x, train, width, 'joint' if width == 256 else proj)
        builds.append(dict(fold=f, sample=label, method=name, seconds=perf_counter()-t,
                           extra_bytes=idx.extra_bytes))
        if ref is None:
            answers, ms = timed(lambda v: idx.search(v, k, mode='flat'), q, reps)
            record('full', answers, ms)
            record('faiss', brute, flat_ms)
            print('VNNI', idx.vnni, 'flat/FAISS ms', np.median(ms), np.median(flat_ms))
        budgets = [None]
        if not reverse and proj in ('balanced', 'identity') and width in (16, 32, 48, 64, 256):
            budgets += [128, 256, 512] if large else [100, 128, 160, 256]
        for budget in budgets:
            opt = {} if budget is None else dict(mode='approx', budget=budget)
            method = name if budget is None else name + f'_top{budget}'
            answers, ms = timed(lambda v: idx.search(v, k, **opt), q, reps if not budget else 3)
            record(method, answers, ms, budget is None)
            print(f'{method} {np.median(ms):.4f} ms, full dots {np.mean([a[2] for a in answers]):.1f}',
                  flush=True)
        del idx


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r['sample'], r['method']].append(r)
    for (label, method), rr in groups.items():
        def col(key):
            return np.array([r[key] for r in rr])
        t, count = col('ms'), col('full_dots')
        base_ms = [np.median([r['ms'] for r in groups[label, m]]) for m in ('full', 'faiss')]
        rec = []
        if label != 'rna1m':
            for f in range(1, 6):
                select = col('fold') == f
                rec.append(np.mean(col('hits')[select] / col('positives')[select]))
        yield dict(sample=label, method=method, queries=len(t), k=rr[0]['k'],
                   median_ms=np.median(t), p95_ms=np.percentile(t, 95),
                   mean_ms=t.mean(), vs_full=base_ms[0]/np.median(t),
                   vs_faiss=base_ms[1]/np.median(t), mean_full=count.mean(),
                   p95_full=np.percentile(count, 95), max_full=count.max(),
                   full_dot_reduction=1-count.sum()/col('n').sum(),
                   matched_fraction=col('matched').mean()/rr[0]['k'],
                   equal_sets=np.sum(col('matched') == rr[0]['k']), ordered=col('ordered').sum(),
                   recall=np.mean(rec) if rec else '',
                   **{key: col(key).sum() if rec else '' for key in
                      ('positives', 'passed_positives', 'hits', 'dropped', 'added')})


def main():
    data = catalogue()
    faiss.omp_set_num_threads(1)
    OUT.mkdir(exist_ok=True, parents=True)
    env = dict(job=os.getenv("JOB_ID"), host=platform.node(), python=platform.python_version(),
               numpy=np.__version__, faiss=faiss.__version__, compiler=os.getenv('COMPILER'),
               vnni=Index(np.zeros((1, 256))).vnni, faiss_options=faiss.get_compile_options(),
               cpu=next(l.split(':', 1)[1].strip() for l in Path('/proc/cpuinfo').read_text().splitlines()
                        if 'model name' in l))
    print(env, flush=True)
    rows, builds, batches = [], [], []
    for f, split in data['splits'].items():
        c, r = vectors(f, split)
        test = split['test']
        q = c[test]
        train = c[split['train']]
        truth = np.zeros((len(q), len(r)), bool)
        for i, cid in enumerate(test):
            truth[i, sorted(data['positive'][cid])] = True
        valid = np.flatnonzero(truth.any(0))
        run(f, 'c2r', train, r, q, test, 100, truth, rows, builds, batches)
        # The reverse training query sample is restricted to train-supported RNAs.
        tr = sorted(set.union(*(data['positive'][i] for i in split['train'])))
        run(f, 'r2c', r[tr], q, r[valid], valid, 5, truth.T[valid], rows, builds, batches)
    write_csv(OUT/'search.csv', summarize(rows))
    cf1 = data['splits'][1]
    c, _ = vectors(1, cf1)
    assert sha(BIG) == read_json(OUT/'scale_data/checks.json')['sha256']
    x = np.load(BIG)
    run(1, 'rna1m', c[cf1['train']], x, c[cf1['test']], cf1['test'], 100, None,
        rows, builds, batches)
    write_csv(OUT/'search.csv', summarize(rows))
    write_csv(OUT/'build.csv', builds)
    write_csv(OUT/'batch.csv', batches)
    write_csv(OUT/'timings.csv', [r for r in rows if '_top' not in r['method']])
    env['sha256'] = {p.name: sha(p) for p in [Path(__file__), Path(__file__).with_name('index.py'),
                   Path(__file__).with_name('scan.cpp'), DEFAULT_LIB, OUT/'search.csv',
                   OUT/'build.csv', OUT/'batch.csv', OUT/'timings.csv']}
    write_json(OUT/'search.json', env)


if __name__ == '__main__':
    main()
