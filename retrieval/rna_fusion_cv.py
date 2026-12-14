"""Compare pre-projection RNA concatenation to the published local Model C run."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import time
from types import SimpleNamespace

import numpy as np

from retrieval.comparator_experiment import dump, job_required, metrics
from retrieval.retrieval_validation_audit import (
    ROOT, SEEDS, catalogue, early_selection, local_scores, read_json, sha, write_csv,
)
from retrieval.reverse_retrieval import evaluate as reverse_metrics, source_entry

RUNS = ROOT / 'retrieval/runs'
DEFAULT = RUNS / 'rna_fusion_cv_20261120'
FEATURES = RUNS / 'local_features'
GRAPHS = RUNS / 'local_structure_audit/graphs.pt'
SOURCE = ROOT / 'data/SMRTnet_data.txt'
EARLY = ROOT / 'reports/retrieval_validation_20261106/early_stopping'
REVERSE = ROOT / 'reports/reverse_retrieval_20261117'
SCRIPT = ROOT / 'retrieval/run_rna_fusion_cv.sh'
TASKS = tuple((fold, seed) for fold in range(1, 6) for seed in SEEDS)
FORWARD = ('recall100', 'precision100', 'hit100', 'recall500', 'mrr500')
REVERSE_METRICS = ('recall5', 'recall10', 'precision10', 'hit10', 'mrr', 'ef10')
PATIENCE = 20
MAX_EPOCHS = 200


def freeze(root):
    path = root / 'protocol.json'
    if path.exists():
        check(root)
        return
    data = catalogue()
    assert len(data['rnas']) == 6129
    references = []
    files = {SOURCE, GRAPHS, EARLY / 'summary.json', REVERSE / 'summary.json'}
    audits = read_json(EARLY / 'verification.json')
    assert audits['status'] == 'passed'
    for fold, seed in TASKS:
        reference = source_entry('model_c', fold, seed)
        audit = next(r for r in audits['runs'] if
                     (r['model'], r['fold'], r['seed']) == ('Proposed_local_C', fold, seed))
        if audit['status'] != 'passed' or sha(reference['checkpoint']) != audit['checkpoint_sha256']:
            raise ValueError(f'Unverified Model C checkpoint for fold {fold}, seed {seed}')
        references.append(dict(fold=fold, seed=seed, **reference))
        files.update(Path(p) for p in reference.values())
    for fold in range(1, 6):
        files.update(FEATURES / f'fold{fold}' / name for name in ('features.npz', 'manifest.json'))
        files.update(ROOT / f'dataset_cv_best/smi_{part}{fold}.txt' for part in ('train', 'valid', 'test'))
        files.add(ROOT / f'results/SMRTnet_model/SMRTnet_cv{fold}.pth')
    code = [SCRIPT, *[ROOT / 'retrieval' / name for name in (
        'rna_fusion_cv.py', 'rna_fusion_model.py', 'local_experiment.py', 'local_encoder.py',
        'local_graph.py', 'losses.py', 'retrieval_validation_audit.py', 'reverse_retrieval.py',
        'comparator_experiment.py', 'dataset.py')]]
    (root / 'logs').mkdir(parents=True, exist_ok=True)
    dump(path, dict(
        model='pre-projection concatenation of SMRTnet RNA features (256D) and R-GCN pooled RNA features (128D)',
        comparison='audited, frozen Model C patience20 checkpoints; no Model C selection changes',
        initialization='Model C shared seed initialization; appended 128 first-layer columns initialized to zero',
        projection='384 -> 256 -> 128, original GELU, Dropout(0.1), LayerNorm, L2 normalization',
        training=dict(loss='all catalogue candidates, all train positives, per-positive contrastive',
                      optimizer='AdamW', lr=.001, weight_decay=.0001, batch_compounds=2,
                      clip_norm=1., max_epochs=MAX_EPOCHS, patience=PATIENCE,
                      monitor='forward validation macro Recall@100, earliest tie'),
        score=float_policy(), rna_candidates=6129, compound_test_counts=[49, 40, 42, 44, 32],
        reverse='same checkpoint and score matrix, each fold test compounds only, positive RNA queries',
        aggregation='query macro mean, within-fold seed mean, five-fold equal mean',
        references=references, inputs={str(p): sha(p) for p in sorted(files)},
        code={str(p): sha(p) for p in code}))


def float_policy():
    return 'float32 normalized inner product, no TF32 during training, ties use ascending candidate ID'


def check(root):
    protocol = read_json(root / 'protocol.json')
    for path, digest in {**protocol['code'], **protocol['inputs']}.items():
        if sha(path) != digest:
            raise ValueError(f'Frozen file changed: {path}')
    return protocol


def training_data(fold):
    import torch
    from retrieval.dataset import prepare_interaction_dataset, read_interactions, released_cv_split
    from retrieval.local_experiment import feature_cache
    from retrieval.local_graph import DenseGraphs, load_cache

    source = read_interactions(SOURCE)
    prepared = prepare_interaction_dataset(source)
    splits = released_cv_split(source, fold=fold)
    args = SimpleNamespace(data=SOURCE, feature_root=FEATURES, fold=fold, device='cuda:0')
    cache, _ = feature_cache(args, prepared, splits)
    data = catalogue()
    graph = DenseGraphs.from_graphs(load_cache(GRAPHS, prepared)['graphs']).to('cuda:0')
    ids = cache['compound_ids'].tolist()
    split = data['splits'][fold]
    if ids != sorted(split['train'] + split['validation']):
        raise ValueError('Changed train/validation compound IDs')
    pos = np.zeros((len(ids), 6129), dtype=bool)
    for i, compound in enumerate(ids):
        if compound in split['train']:
            pos[i, sorted(data['positive'][compound])] = True
    train_positions = np.array([ids.index(c) for c in split['train']])
    val_positions = [ids.index(c) for c in split['validation']]
    if not pos[train_positions].any(axis=1).all():
        raise ValueError('Missing training positives')
    return (torch.from_numpy(cache['rna']).cuda(),
            torch.from_numpy(cache['compound']).cuda(),
            torch.from_numpy(pos).cuda(), graph, train_positions, val_positions, data)


def predict_scores(model, rna, compounds, graph):
    import torch
    from torch.nn import functional as F

    model.eval()
    with torch.inference_mode():
        # Match the Model C scoring arithmetic: per-input projection, CPU dot.
        local = torch.cat([model.local_encoder(graph.subset(slice(i, i + 256)))
                           for i in range(0, len(rna), 256)])
        features = torch.cat((rna, local), dim=-1)
        vector = torch.cat([model.rna_projection(row[None]) for row in features])
        r_vectors = F.normalize(vector, dim=-1).cpu().numpy()
        c_vectors = torch.cat([model.encode_compound(row[None]) for row in compounds]).cpu().numpy()
    return c_vectors @ r_vectors.T


def train(root, task, pilot=False):
    import socket
    import torch
    from retrieval.losses import masked_per_positive_info_nce
    from retrieval.local_encoder import LocalBiEncoder
    from retrieval.rna_fusion_model import PreProjectionConcat

    job_required()
    if not torch.cuda.is_available():
        raise RuntimeError('The worker must have a scheduled GPU allocation')
    check(root)
    if not pilot and read_json(root / 'pilot.json')['status'] != 'passed':
        raise ValueError('GPU pilot did not pass')
    fold, seed = TASKS[task - 1]
    output = root / ('pilot' if pilot else f'fold{fold}/seed{seed}')
    if (output / 'summary.json').exists():
        return
    output.mkdir(parents=True, exist_ok=False)
    rna, compounds, positives, graph, train_pos, val_pos, data = training_data(fold)
    split = data['splits'][fold]
    model = PreProjectionConcat(seed).cuda()
    if pilot:
        control = LocalBiEncoder(seed=seed, condition='C').cuda().eval()
        with torch.inference_mode():
            small_graph = graph.subset(slice(0, 64))
            before = control.encode_rna(rna[:64], small_graph)
            after = model.eval().encode_rna(rna[:64], small_graph)
            torch.testing.assert_close(before, after, atol=2e-6, rtol=2e-6)
            first = model.rna_projection.layers[0]
            assert first.in_features == 384 and torch.count_nonzero(first.weight[:, 256:]) == 0
        del control
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    history = []
    best = -float('inf')
    selected = 0
    start = time.monotonic()
    epochs = 2 if pilot else MAX_EPOCHS
    checkpoint = output / 'best.pt'
    for epoch in range(1, epochs + 1):
        model.train()
        ordering = np.random.default_rng(np.random.SeedSequence([seed, epoch, 11])).permutation(train_pos)
        total = torch.zeros((), device=rna.device)
        steps = 0
        for offset in range(0, len(ordering), 2):
            ids = ordering[offset:offset + 2]
            optimizer.zero_grad(set_to_none=True)
            query = model.encode_compound(compounds[ids])
            vectors = model.encode_rna(rna, graph)
            pos = positives[ids]
            loss = masked_per_positive_info_nce(model.scores(query, vectors), pos, ~pos)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            total += loss.detach()
            steps += 1
        val = predict_scores(model, rna, compounds[val_pos], graph)
        statistics, _ = metrics(val, split['validation'], data)
        r100 = statistics['recall100']
        if r100 > best:
            best, selected = r100, epoch
            temp = checkpoint.with_suffix('.tmp')
            torch.save(dict(state=model.state_dict(), epoch=epoch, fold=fold, seed=seed,
                            protocol_sha256=sha(root / 'protocol.json')), temp)
            temp.replace(checkpoint)
        row = dict(epoch=epoch, recall100=r100, loss=float(total / steps),
                   seconds=time.monotonic() - start)
        history.append(row)
        dump(output / 'history.json', history)
        print(f'fold={fold} seed={seed} epoch={epoch} validation R100={r100:.6f} '
              f'loss={row["loss"]:.6f} elapsed={row["seconds"]:.1f}s', flush=True)
        if epoch - selected >= PATIENCE:
            break

    if not np.isfinite(np.array([row['loss'] for row in history])).all():
        raise ValueError('Nonfinite loss')
    selection = early_selection(history, 'recall100', patience=PATIENCE)
    if (selection['selected_epoch'], selection['stop_epoch']) != (selected, epoch):
        raise ValueError('Checkpoint selection replay differs')
    fresh = PreProjectionConcat(seed).cuda()
    state = torch.load(checkpoint, map_location='cuda:0', weights_only=True)
    fresh.load_state_dict(state['state'], strict=True)
    replay = predict_scores(fresh, rna, compounds[val_pos], graph)
    value, _ = metrics(replay, split['validation'], data)
    if value['recall100'] != best:
        raise ValueError('Freshly loaded checkpoint cannot reproduce the selected score')
    report = dict(status='passed', fold=fold, seed=seed, **selection,
                  job_id=os.environ['JOB_ID'], host=socket.gethostname(),
                  gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                  elapsed_seconds=time.monotonic() - start,
                  peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),
                  checkpoint_reload_verified=True, checkpoint_sha256=sha(checkpoint),
                  protocol_sha256=sha(root / 'protocol.json'))
    if pilot:
        if not torch.count_nonzero(fresh.rna_projection.layers[0].weight[:, 256:]):
            raise ValueError('Local input columns did not learn')
        dump(root / 'pilot.json', dict(**report, initial_projection_matches_C=True,
                                      local_columns_updated=True, tested_heldout=False))
    else:
        # Only access test features after validation-based checkpoint selection.
        test = RUNS / f'local_cv/test/fold{fold}_test_features.npz'
        with np.load(test) as item:
            test_ids = item['compound_ids'].tolist()
            if test_ids != split['test']:
                raise ValueError('Changed test IDs')
            values = predict_scores(fresh, rna, torch.from_numpy(item['compound']).cuda(), graph)
        scores = output / 'test_scores.npz'
        np.savez_compressed(scores, scores=values, compound_ids=test_ids, rna_ids=np.arange(6129))
        report['scores_sha256'] = sha(scores)
    dump(output / 'summary.json', report)


def measure(scores, ids, data):
    forward, forward_queries = metrics(scores, ids, data)
    relevance = {}
    for cid in ids:
        for rid in data['positive'][cid]:
            relevance.setdefault(rid, set()).add(cid)
    reverse_queries = reverse_metrics(scores, ids, relevance)
    backward = {key: float(np.mean([row[key] for row in reverse_queries]))
                for key in reverse_queries[0] if key.startswith(('recall', 'precision', 'hit', 'ef')) or key == 'mrr'}
    return forward, backward, forward_queries, reverse_queries


def collect(root):
    job_required()
    protocol = check(root)
    data = catalogue()
    per_seed = []
    per_query = {'forward': [], 'reverse': []}
    environments = set()
    for reference in protocol['references']:
        fold, seed = reference['fold'], reference['seed']
        path = root / f'fold{fold}/seed{seed}'
        report = read_json(path / 'summary.json')
        if (report['status'] != 'passed' or (report['fold'], report['seed']) != (fold, seed)
                or report['protocol_sha256'] != sha(root / 'protocol.json')
                or report['checkpoint_sha256'] != sha(path / 'best.pt')
                or report['scores_sha256'] != sha(path / 'test_scores.npz')):
            raise ValueError(f'Unverified CV outputs for fold {fold}, seed {seed}')
        environments.add(report['gpu'])
        selection = early_selection(read_json(path / 'history.json'), 'recall100')
        for key in ('selected_epoch', 'stop_epoch', 'validation_recall100'):
            if report[key] != selection[key]:
                raise ValueError(f'Checkpoint selection mismatch: {key}')
        baseline, baseline_ids = local_scores(reference['checkpoint'], reference['rna'], reference['compound'])
        with np.load(path / 'test_scores.npz') as scores:
            ids, candidate = scores['compound_ids'].tolist(), scores['scores'].copy()
            np.testing.assert_array_equal(scores['rna_ids'], np.arange(6129))
        if ids != baseline_ids or ids != data['splits'][fold]['test']:
            raise ValueError('Different test candidates between models')
        for method, scores in (('model_c', baseline), ('pre_projection_concat', candidate)):
            forward, reverse, rows_f, rows_r = measure(scores, ids, data)
            identifiers = dict(method=method, fold=fold, seed=seed)
            per_seed.append(dict(**identifiers, **{f'forward_{k}': v for k, v in forward.items()},
                                 **{f'reverse_{k}': v for k, v in reverse.items()}))
            per_query['forward'].extend(dict(**identifiers, **row) for row in rows_f)
            per_query['reverse'].extend(dict(**identifiers, **row) for row in rows_r)

    keys = [k for k in per_seed[0] if k.startswith(('forward_', 'reverse_'))]
    fold_rows = []
    sum_rows = []
    for method in ('model_c', 'pre_projection_concat'):
        current = [r for r in per_seed if r['method'] == method]
        folds = [dict(method=method, fold=f, **{k: float(np.mean([r[k] for r in current if r['fold'] == f]))
                                                for k in keys}) for f in range(1, 6)]
        fold_rows.extend(folds)
        sum_rows.append(dict(method=method, **{k: float(np.mean([r[k] for r in folds])) for k in keys}))
    base, concat = sum_rows
    old_forward = next(r for r in read_json(EARLY / 'summary.json') if r['model'] == 'Proposed_local_C')
    old_reverse = next(r for r in read_json(REVERSE / 'summary.json') if r['method'] == 'model_c')
    for direction, old, selected_keys in (('forward', old_forward, FORWARD), ('reverse', old_reverse, REVERSE_METRICS)):
        for key in selected_keys:
            np.testing.assert_allclose(base[f'{direction}_{key}'], old[key], atol=1e-12, rtol=0)
    output = ROOT / 'reports' / root.name
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'per_seed.csv', per_seed)
    write_csv(output / 'per_fold.csv', fold_rows)
    write_csv(output / 'summary.csv', sum_rows)
    for direction, rows in per_query.items():
        write_csv(output / f'{direction}_queries.csv', rows)
    delta = {k: concat[k] - base[k] for k in keys}
    dump(output / 'summary.json', dict(status='passed', completed_comparisons=len(TASKS),
         model_c=base, pre_projection_concat=concat, difference=delta,
         protocol_sha256=sha(root / 'protocol.json'),
         baseline_replayed_against_verified_summaries=True,
         concat_gpus=sorted(environments), model_c_gpu='NVIDIA RTX 6000 Ada Generation'))
    lines = ['# RNA融合位置の比較', '',
             '公開5分割・各3seed。Model Cの検証選択済み重みを固定参照とし、投影前連結を同じ分割・損失・停止規則で学習した。',
             '正例は配布データの既知positive。棒グラフ用の分割別・seed別数値と全クエリの指標は同じフォルダに保存した。',
             'Model Cの学習GPUはRTX 6000 Ada。投影前連結の学習GPUは ' + ', '.join(sorted(environments)) + '。',
             '連結方式は投影層の入力次元も変えるため、差はこの二つの設計条件に対する比較として解釈する。']
    for direction, title, specs in (
        ('forward', '化合物→RNA（候補6,129）', [('recall100', 'Recall@100'), ('precision100', 'Precision@100'),
                                                ('hit100', 'HitRate@100'), ('recall500', 'Recall@500'), ('mrr500', 'MRR@500')]),
        ('reverse', 'RNA→化合物（候補32〜49）', [('recall5', 'Recall@5'), ('recall10', 'Recall@10'),
                                                 ('precision10', 'Precision@10'), ('hit10', 'HitRate@10'), ('mrr', 'MRR')]),
    ):
        lines += ['', f'## {title}', '', '| 指標 | Model C | 投影前連結 | 差 |', '|---|---:|---:|---:|']
        for key, label in specs:
            full = f'{direction}_{key}'
            if key.startswith(('recall', 'precision', 'hit')):
                lines.append(f'| {label} | {base[full]:.2%} | {concat[full]:.2%} | {delta[full]*100:+.2f} pt |')
            else:
                lines.append(f'| {label} | {base[full]:.4f} | {concat[full]:.4f} | {delta[full]:+.4f} |')
    (output / 'report.md').write_text('\n'.join(lines) + '\n')
    print(output / 'report.md', flush=True)


def submit(root, queue, concurrent):
    freeze(root)
    path = root / 'jobs.json'
    jobs = read_json(path) if path.exists() else {}
    for stage in ('pilot', 'train', 'collect'):
        if stage in jobs:
            continue
        gpu = stage != 'collect'
        command = ['qsub', '-terse', '-N', f'rna_fusion_{stage}', '-q', queue if gpu else 'tsmall',
                   '-pe', 'OpenMP', '2', '-l', 'mem_req=4g,h_vmem=16g,h_rt=02:00:00' + (',gpu=1' if gpu else ''),
                   '-cwd', '-j', 'y', '-o', str(root / 'logs')]
        if stage == 'train':
            command += ['-t', '1-15', '-tc', str(concurrent), '-hold_jid', jobs['pilot']['id']]
        if stage == 'collect':
            command += ['-hold_jid', jobs['train']['id']]
        command += [str(SCRIPT), stage, '--root', str(root)]
        answer = subprocess.check_output(command, cwd=ROOT, text=True).strip()
        job = answer.split('.')[0]
        if not job.isdecimal():
            raise ValueError(f'Unrecognized qsub response: {answer!r}')
        jobs[stage] = dict(id=job, response=answer, command=command)
        dump(path, jobs)
        print(stage, answer, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('submit', 'pilot', 'train', 'collect'))
    parser.add_argument('--root', type=Path, default=DEFAULT)
    parser.add_argument('--queue', default='fsmall')
    parser.add_argument('--concurrent', type=int, default=4)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.stage == 'submit':
        submit(root, args.queue, args.concurrent)
    elif args.stage == 'collect':
        collect(root)
    else:
        pilot = args.stage == 'pilot'
        train(root, 1 if pilot else int(os.environ['SGE_TASK_ID']), pilot=pilot)


if __name__ == '__main__':
    main()
