"""Compare exhaustive Top-500 scoring on cached representations, on one CPU host."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import socket
import time

import numpy as np

from retrieval.comparator_experiment import dump, sha
from retrieval.reverse_retrieval import source_entry
from retrieval.retrieval_validation_audit import catalogue, OLD


METHODS = ('model_c', 'smrtnet', 'smartbind', 'rnasmol', 'deeprna', 'rnamigos')
PAIR_BATCH = 256


def run(output, method):
    if not os.environ.get('JOB_ID'):
        raise RuntimeError('Run this benchmark via qsub')
    import torch
    from retrieval.rna_scale_model import memory

    threads = int(os.environ['NSLOTS'])
    torch.set_num_threads(threads)
    data = catalogue()
    ids = data['splits'][1]['test']
    baseline = memory()
    started = time.perf_counter()
    if method == 'model_c':
        entry = source_entry(method, 1, 42)
        with np.load(entry['rna']) as file:
            rna = file['rna'].copy()
        with np.load(entry['compound']) as file:
            assert file['compound_ids'].tolist() == ids
            features = torch.from_numpy(file['compound'].copy())
        head = torch.nn.Sequential(torch.nn.Linear(256, 256), torch.nn.GELU(),
                                   torch.nn.Dropout(.1), torch.nn.Linear(256, 128),
                                   torch.nn.LayerNorm(128)).eval()
        state = torch.load(entry['checkpoint'], map_location='cpu', weights_only=False)['state_dict']
        prefix = 'compound_projection.layers.'
        head.load_state_dict({k.removeprefix(prefix): v for k, v in state.items() if k.startswith(prefix)})
        with torch.inference_mode():
            compounds = torch.cat([torch.nn.functional.normalize(head(row[None]), dim=-1)
                                   for row in features]).numpy()
        expected = compounds @ rna.T
        del head, state, features
        paths = list(entry.values())

        def score(i):
            return rna @ compounds[i]

    elif method == 'smrtnet':
        from rna_retrieval import ModelBundle
        from retrieval.reranker import SMRTnetFusionHead
        bundle_path = OLD.parents[1] / 'models/model_v2'
        bundle = ModelBundle.load(bundle_path, device='cpu')
        backbone = bundle._backend._backbone
        weights = Path(__file__).resolve().parents[1] / 'results/SMRTnet_model/SMRTnet_cv1.pth'
        state = torch.load(weights, map_location='cpu', weights_only=False)
        backbone.load_state_dict(state.get('state_dict', state), strict=True)
        head = SMRTnetFusionHead(backbone).eval()
        del bundle, backbone, state
        features = OLD / 'cv1/features.npz'
        reference = OLD / 'cv1/original_smrtnet/test.npz'
        with np.load(features) as file:
            np.testing.assert_array_equal(file['rna_ids'], np.arange(6129))
            np.testing.assert_array_equal(file['compound_ids'], np.arange(341))
            rna = torch.from_numpy(file['rna'].copy())
            compounds = torch.from_numpy(file['compound'][ids].copy())
        with np.load(reference) as file:
            np.testing.assert_array_equal(file['compound_ids'], ids)
            expected = file['scores'].copy()
        paths = [features, reference, weights]

        def score(i):
            compound = compounds[i][None]
            return torch.cat([head(chunk, compound.expand(len(chunk), -1))
                              for chunk in rna.split(PAIR_BATCH)]).numpy()

    else:
        from retrieval.thesis_search_comparators import prepare
        rna, compounds, score, expected, paths = prepare(method, data, ids, PAIR_BATCH)

    if len(rna) != 6129 or len(compounds) != 49:
        raise ValueError('Incomplete CV1 search catalogue')
    setup_seconds = time.perf_counter() - started
    samples = []
    max_error = 0.0
    min_reference_top500_overlap = 1.0
    with torch.inference_mode():
        score(0)
        ready = memory()
        print(f'{method}: scoring {len(ids)} queries after warmup', flush=True)
        for i in np.random.default_rng(42).permutation(len(ids)):
            start = time.perf_counter_ns()
            values = score(i)
            top = np.argsort(-values, kind='stable')[:500]
            elapsed = (time.perf_counter_ns() - start) / 1e6
            if not np.isfinite(values).all() or len(top) != 500:
                raise ValueError('Invalid search output')
            target = expected[i]
            # DeepRNA-DTI is also checked against its native 32-pair CPU path
            # during setup. Its historical reference was computed on a GPU.
            atol = 2e-3 if method == 'deeprna' else 2e-5
            np.testing.assert_allclose(values, target, atol=atol, rtol=2e-5)
            if method == 'deeprna':
                reference_top = np.argsort(-target, kind='stable')[:500]
                overlap = len(np.intersect1d(top, reference_top)) / len(top)
                if overlap < .99:
                    raise ValueError(f'DeepRNA-DTI Top-500 overlap is {overlap:.3f} for {ids[i]}')
                min_reference_top500_overlap = min(min_reference_top500_overlap, overlap)
            max_error = max(max_error, float(np.max(np.abs(values - target))))
            samples.append(dict(compound_id=ids[i], ms=elapsed))
            if len(samples) % 10 == 0 or len(samples) == len(ids):
                print(f'{method}: {len(samples)}/{len(ids)} queries', flush=True)
    ms = np.array([row['ms'] for row in samples])
    dump(output / f'{method}.json', dict(
        status='passed', method=method, host=socket.gethostname(), threads=threads,
        cpu=next((line.split(':', 1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines()
                  if line.startswith('model name')), 'unknown'),
        job_id=os.environ['JOB_ID'], queries=len(ids), candidates=len(rna), k=500,
        pair_batch=None if method in ('model_c', 'smartbind') else PAIR_BATCH,
        cpu_affinity=sorted(os.sched_getaffinity(0)), torch_version=torch.__version__,
        numpy_version=np.__version__, fold=1, seed=None if method == 'smrtnet' else 42,
        times=samples, total_scoring_seconds=float(ms.sum() / 1000),
        p50_ms=float(np.median(ms)), p95_ms=float(np.percentile(ms, 95)),
        setup_seconds=setup_seconds, baseline=baseline, ready=ready, memory=memory(),
        replay_max_abs_error=max_error,
        min_reference_top500_overlap=min_reference_top500_overlap if method == 'deeprna' else None,
        source_sha256={str(p): sha(p) for p in paths}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('method', choices=METHODS)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.output.resolve(), args.method)
