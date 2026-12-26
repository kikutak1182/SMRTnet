"""Second pass with randomized, interleaved search and a fixed d=48."""
import os
from pathlib import Path
import platform
from time import perf_counter_ns

import faiss
import numpy as np

from experiments.riboprint_prefilter.benchmark import BIG, OUT, vectors
from experiments.riboprint_prefilter.index import Index, DEFAULT_LIB
from retrieval.retrieval_validation_audit import catalogue, read_json, sha, write_csv, write_json


def run(label, f, x, q, train, ids):
    t = perf_counter_ns()
    flat = faiss.IndexFlatIP(256)
    flat.add(x)
    flat_build = (perf_counter_ns()-t) * 1e-6
    t = perf_counter_ns()
    idx = Index(x, train, 48, 'balanced')
    build = (perf_counter_ns()-t) * 1e-6
    methods = [lambda v: flat.search(v[None], 100)[1][0], lambda v: idx.search(v, 100)[1]]
    for fn in methods:
        for v in q[:2]:
            fn(v)
    rng = np.random.default_rng(42 + f)
    nrep = 6 if label != 'c2r' else 12
    times = np.zeros((len(q), nrep, 2))
    for r in range(nrep):
        for pos, i in enumerate(rng.permutation(len(q))):
            order = (0, 1) if (r+pos) % 2 else (1, 0)
            output = []
            for m in order:
                fn, v = methods[m], q[i]
                start = perf_counter_ns()
                ans = fn(v)
                times[i, r, m] = (perf_counter_ns()-start) * 1e-6
                output.append(ans)
            assert set(output[0]) == set(output[1])
    print(label, f, np.median(times, axis=(0, 1)), flush=True)
    ref = np.argsort(-(q @ x.T), axis=1, kind='stable')[:, :100] if label == 'c2r' else None
    for i, cid in enumerate(ids):
        a, b = np.median(times[i], axis=0)
        order = methods[1](q[i])
        if ref is not None:
            assert set(ref[i]) == set(order)
        yield dict(sample=label, fold=f, compound_id=cid, repeats=nrep,
                   flat_ms=a, filter_ms=b, flat_build_ms=flat_build, build_ms=build,
                   agrees_with_numpy_order=int(np.array_equal(ref[i], order)) if ref is not None else '')


def main():
    faiss.omp_set_num_threads(1)
    data = catalogue()
    rows = []
    for f, split in data["splits"].items():
        c, x = vectors(f, split)
        test = split["test"]
        rows.extend(run('c2r', f, x, c[test], c[split['train']], test))
    assert sha(BIG) == read_json(OUT/'scale_data/checks.json')['sha256']
    sp = data['splits'][1]
    c, _ = vectors(1, sp)
    x = np.load(BIG)
    for size in (100_000, 1_000_000):
        rows.extend(run(str(size), 1, x[:size], c[sp['test']], c[sp['train']], sp['test']))
    results = []
    for label in dict.fromkeys(r["sample"] for r in rows):
        def col(key):
            return np.array([r[key] for r in rows if r["sample"] == label])
        a, b = col('flat_ms'), col('filter_ms')
        inc = col('build_ms')-col('flat_build_ms')
        results.append(dict(sample=label, queries=len(a), flat_ms=np.median(a), filter_ms=np.median(b),
                            flat_p95=np.percentile(a, 95), filter_p95=np.percentile(b, 95),
                            median_ratio=np.median(a)/np.median(b), mean_ratio=a.mean()/b.mean(),
                            faster=int((a>b).sum()), avg_incremental_build_ms=inc.mean(),
                            amortized_queries=int(np.ceil(inc.mean() / (a-b).mean())),
                            ordered_numpy=col("agrees_with_numpy_order").sum() if label=='c2r' else ''))
    write_csv(OUT/'paired.csv', results)
    write_csv(OUT/'paired_queries.csv', rows)
    write_json(OUT/'paired.json', dict(job=os.getenv('JOB_ID'), host=platform.node(),
               faiss=faiss.__version__, script=sha(Path(__file__)), output=sha(OUT/'paired.csv'),
               library=sha(DEFAULT_LIB), cpu=next(l.split(':', 1)[1].strip() for l in
                     Path('/proc/cpuinfo').read_text().splitlines() if 'model name' in l)))


if __name__ == '__main__':
    main()
