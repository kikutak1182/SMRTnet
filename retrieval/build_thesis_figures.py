"""Render the thesis figures from completed, verified experiment artifacts."""
from __future__ import annotations

import argparse
import csv
from itertools import chain
from pathlib import Path
import json
import math
import os

import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import numpy as np

from retrieval.figure_inputs import FigureInputs, fields, selected_rows, sha256

ROOT = Path(__file__).resolve().parents[1]
ORIGINAL_OUTPUT = ROOT / 'result/thesis_20261120'
RUNS = Path('runs')
REPORTS = Path('reports')
AUDIT = REPORTS / 'retrieval_validation_20261106'
NATIVE = REPORTS / 'rnamigos_cv_20261117'
REVERSE = REPORTS / 'reverse_retrieval_20261117'
EXTERNAL = RUNS / 'external_benchmark_20261117_r2'
SCALE = RUNS / 'real_rna_scale_20261117'
LEGACY = Path('reference')
TIMING = Path('timing')

METHODS = dict(model_c='RiboGraph', smrtnet='SMRTnet', smartbind='SMARTBind', rnasmol='RNAsmol',
               deeprna='DeepRNA-DTI', rnamigos='RNAmigos2-Compat')
# Older comparison reports and v1 figure-input archives use these display names.
REPORT_LABELS = {
    'Proposed Bi-encoder (Model C)': METHODS['model_c'],
    'Model C': METHODS['model_c'],
}
PLOT_LABELS = {
    'RNAmigos2-Compat': 'RNAmigos2',
    'DeepRNA-DTI (No Binding Site)': 'DeepRNA-DTI',
    'Window catalogue': 'RNA候補データ（TSV）',
    'Selected FASTA': 'ウィンドウ配列（FASTA）',
    'RNAfold output': '二次構造予測（RNAfold）',
    'Source parent inventory': '親RNA管理用データ（SQLite）',
}
BLUE, GRAY, INK = '#146775', '#b6c7d3', '#21333d'
MIB = 2**20
FOLDS = range(1, 6)


def table(output, name, rows):
    fields = list(dict.fromkeys(chain.from_iterable(rows)))
    with (output / 'data' / f'{name}.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def save(figure, output, name, *, folder='figures'):
    directory = output / folder
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f'{name}.png'
    temporary = target.with_suffix('.tmp.png')
    figure.savefig(temporary, dpi=300, bbox_inches='tight', facecolor='white')
    temporary.replace(target)
    plt.close(figure)


def bars(ax, labels, values, title, *, unit='', points=None, reference=None,
         log=False, colors=None, limit=None, value_labels=None):
    pos = np.arange(len(labels))
    colors = colors or [BLUE if label == METHODS['model_c'] else GRAY for label in labels]
    ax.barh(pos, values, color=colors, height=.60, zorder=2)
    ax.set_yticks(pos, [PLOT_LABELS.get(label, label) for label in labels])
    ax.invert_yaxis()
    if log:
        ax.set_xscale('log')
    if reference is not None:
        ax.axvline(reference, ls='--', lw=1.25, c='#a46112', zorder=3)
    if points is not None:
        for i, dots in enumerate(points):
            ax.scatter(dots, i + np.linspace(-.16, .16, len(dots)), s=13,
                       linewidth=.4, facecolor='white', edgecolor=INK, zorder=4)
    maximum = max([*values, reference or 0, *chain.from_iterable(points or [])])
    if not log:
        ax.set_xlim(0, limit or maximum * 1.22)
    else:
        ax.set_xlim(min(values) * .65, maximum * 2.5)
    for i, value in enumerate(values):
        if value_labels is not None:
            number = value_labels[i]
        else:
            number = f'{value:.2f}%' if unit == '%' else f'{value:.4g}'
        if points is not None:
            ax.text(.99, i, number, transform=ax.get_yaxis_transform(), ha='right',
                    color=INK, va='center', fontsize=8.5, zorder=5)
        else:
            ax.annotate(number, (value, i), xytext=(5, 0), textcoords='offset points',
                        color=INK, va='center', fontsize=8.5, zorder=5)
    ax.set_title(title, loc='left', pad=8, fontweight='semibold')
    ax.grid(axis='x', color='#e6eaed', linewidth=.6, zorder=0)
    ax.tick_params(axis='y', length=0)
    ax.tick_params(axis='x', labelsize=8)
    for side in ('top', 'right', 'left'):
        ax.spines[side].set_visible(False)


def grouped_accuracy(output, name, specs, values, *, reference=None, limits=None):
    figure, axes = plt.subplots(math.ceil(len(specs) / 2), 2, figsize=(11.5, 8.1),
                                layout='constrained', squeeze=False)
    rows = []
    for ax, (key, title, unit) in zip(axes.flat, specs):
        labels = list(values)
        scale = 100 if unit == '%' else 1
        groups = [[row[key] * scale for row in values[label]] for label in labels]
        means = [float(np.mean(g)) for g in groups]
        bars(ax, labels, means, title, unit=unit, points=groups,
             reference=(reference or {}).get(key), limit=(limits or {}).get(key))
        for label, mean, group in zip(labels, means, groups):
            rows.append(dict(method=label, metric=key, display_unit=unit or 'score',
                             mean=mean, fold_sample_sd=float(np.std(group, ddof=1)),
                             **{f'fold{i}': value for i, value in enumerate(group, 1)}))
    for ax in list(axes.flat)[len(specs):]:
        ax.remove()
    save(figure, output, name)
    table(output, name, rows)


def folds(rows, keys, *, seeds=3):
    if len(rows) != 5 * seeds:
        raise ValueError(f'Expected {5 * seeds} completed rows, got {len(rows)}')
    out = []
    for fold in FOLDS:
        group = [r for r in rows if int(r['fold']) == fold]
        if len(group) != seeds or len({int(r['seed']) for r in group}) != seeds:
            raise ValueError(f'Incomplete fold {fold}')
        out.append({key: float(np.mean([float(r[key]) for r in group])) for key in keys})
    return out


def cv_figures(output, inputs):
    specs = [('recall100', 'Recall@100（%）', '%'), ('precision100', 'Precision@100（%）', '%'),
             ('recall500', 'Recall@500（%）', '%'), ('hit100', 'HitRate@100（%）', '%'),
             ('mrr500', 'MRR@500', '')]
    keys = [key for key, _, _ in specs]
    columns = ('model', 'fold', 'seed', *keys)
    base = inputs.table(AUDIT / 'baseline/seed_metrics.csv', *columns)
    early = inputs.table(AUDIT / 'early_stopping/seed_metrics.csv', *columns)
    summary_names = {
        'smrtnet': 'SMRTnet',
        'smartbind': 'SMARTBind',
        'model_c': METHODS['model_c'],
        'rnasmol': 'RNAsmol',
        'deeprna': 'DeepRNA-DTI (No Binding Site)',
    }
    summary = inputs.json(
        REPORTS / 'comparator_validation_20261109/comparison.json',
        lambda rows: [fields(row, 'method', *keys) for row in rows
                      if REPORT_LABELS.get(row['method'], row['method']) in summary_names.values()],
    )
    native = inputs.verified(
        NATIVE / 'compat_cv_verification.json',
        lambda row: fields(row, 'status', 'complete_runs', 'full_rna_candidates', 'test_compounds'),
    )
    if (native['complete_runs'], native['full_rna_candidates'], native['test_compounds']) != (15, 6129, 207):
        raise ValueError('Incomplete RNAmigos2 CV')
    runs = {}
    for method, tag, source, seeds in (
        ('model_c', 'Proposed_local_C', early, 3), ('smrtnet', 'SMRTnet_public', base, 1),
        ('smartbind', 'SMARTBind_retrained', early, 3),
    ):
        runs[method] = folds([r for r in source if r['model'] == tag], keys, seeds=seeds)
    for method in ('rnasmol', 'deeprna'):
        paths = [RUNS / f'comparator_cv_20261109/{method}/cv{f}/seed{s}/summary.json'
                 for f in FOLDS for s in (42, 43, 44)]
        records = [inputs.verified(
            path, lambda row: dict(fields(row, 'status', 'fold', 'seed'),
                                   test=fields(row['test'], *keys))
        ) for path in paths]
        runs[method] = folds([dict(fold=r['fold'], seed=r['seed'], **r['test']) for r in records], keys)
    native_folds = inputs.json(NATIVE / 'compat_cv_folds.json', selected_rows('fold', 'seed', *keys))
    runs['rnamigos'] = folds(native_folds, keys)
    native_summary = inputs.json(
        NATIVE / 'compat_cv_summary.json',
        lambda row: dict(method=row['method'], forward=fields(row['forward'], *keys)),
    )
    summary_by_method = {REPORT_LABELS.get(row['method'], row['method']): row for row in summary}
    for method, name in summary_names.items():
        record = summary_by_method[name]
        np.testing.assert_allclose([np.mean([r[key] for r in runs[method]]) for key in keys],
                                   [record[key] for key in keys], rtol=0, atol=1e-10)
    np.testing.assert_allclose([np.mean([r[key] for r in runs['rnamigos']]) for key in keys],
                               [native_summary['forward'][key] for key in keys], rtol=0, atol=1e-10)
    grouped_accuracy(output, '01_compound_to_rna_cv', specs,
                     {label: runs[method] for method, label in METHODS.items()},
                     limits={'recall100': 100, 'recall500': 100, 'hit100': 100,
                             'precision100': 6, 'mrr500': .6})

    rev_specs = [('recall5', 'Recall@5（%）', '%'), ('recall10', 'Recall@10（%）', '%'),
                 ('precision10', 'Precision@10（%）', '%'),
                 ('hit10', 'HitRate@10（%）', '%'), ('mrr', 'MRR', ''),
                 ('ef10', 'EF@10', '')]
    rev_keys = [key for key, _, _ in rev_specs]
    inputs.verified(REVERSE / 'verification.json')
    source = inputs.json(REVERSE / 'per_run.json', selected_rows('method', 'fold', 'seed', *rev_keys))
    rev = {method: folds([r for r in source if r['method'] == method], rev_keys,
                         seeds=1 if method == 'smrtnet' else 3)
           for method in METHODS if method != 'rnamigos'}
    native_runs = []
    for fold in FOLDS:
        for seed in (42, 43, 44):
            path = RUNS / f'rnamigos_reverse_20261117/cv/fold{fold}/seed{seed}/reverse_queries.json'
            current = inputs.json(path, selected_rows(*rev_keys))
            native_runs.append(dict(fold=fold, seed=seed,
                                    **{key: float(np.mean([r[key] for r in current])) for key in rev_keys}))
    rev['rnamigos'] = folds(native_runs, rev_keys)
    expected_rev = inputs.json(NATIVE / 'reverse_comparison.json', selected_rows('method', *rev_keys))
    for row in expected_rev:
        method = 'rnamigos' if row['method'] == native_summary['method'] else row['method']
        np.testing.assert_allclose([np.mean([r[key] for r in rev[method]]) for key in rev_keys],
                                   [row[key] for key in rev_keys], rtol=0, atol=1e-10)
    random_r10 = float(np.mean([10/n for n in (49, 40, 42, 44, 32)]))
    grouped_accuracy(output, '02_rna_to_compound_cv', rev_specs,
                     {label: rev[method] for method, label in METHODS.items() if method in rev},
                     reference={'recall10': random_r10*100, 'recall5': random_r10*50, 'ef10': 1})
    return runs, rev


def ablation(output, inputs):
    root = RUNS / 'local_cv200_20261025/report'
    inputs.verified(root / 'summary_verification.json')
    source = inputs.table(root / 'test_fold_means.tsv', 'condition', 'fold',
                          'recall@100', 'recall@500', delimiter='\t')
    # RiboGraph is condition B in the thesis and C in the run records.
    conditions = [('A', 'A', 'A：局所構造分岐なし'), ('B', 'C', f"B：{METHODS['model_c']}（局所構造分岐あり）")]
    fold_rows = {}
    for condition, source_condition, _ in conditions:
        group = sorted((row for row in source if row['condition'] == source_condition),
                       key=lambda row: int(row['fold']))
        if [int(row['fold']) for row in group] != list(FOLDS):
            raise ValueError(f'Incomplete folds for ablation condition {source_condition}')
        fold_rows[condition] = group
    labels = [label for _, _, label in conditions]
    figure, axes = plt.subplots(1, 2, figsize=(11.5, 2.3), layout='constrained')
    data = []
    for ax, (key, title) in zip(axes, (('recall@100', 'Recall@100（%）'),
                                       ('recall@500', 'Recall@500（%）'))):
        values = [[100 * float(row[key]) for row in group] for group in fold_rows.values()]
        means = [float(np.mean(v)) for v in values]
        bars(ax, labels, means, title, unit='%', points=values, colors=[GRAY, BLUE], limit=100)
        data.extend(dict(condition=condition, metric=key, mean_percent=mean,
                         **{f'fold{i}': value for i, value in enumerate(group, 1)})
                    for condition, mean, group in zip(fold_rows, means, values))
    table(output, '03_rna_structure_ablation', data)
    save(figure, output, '03_rna_structure_ablation')


def external_inputs(value):
    subsets = ('all_clean_pairs', 'unseen_compounds')
    results = []
    for row in value['results']:
        runs = [{name: fields(run[name], 'auroc', 'average_precision', 'prevalence')
                 for name in subsets} for run in row['runs']]
        results.append(dict(method=row['method'], runs=runs, **fields(row, *subsets)))
    return dict(fields(value, 'status', 'independent_score_and_metric_recomputation'), results=results)


def external(output, inputs):
    path = EXTERNAL / 'results.json'
    if not inputs.available(path):
        return False
    result = inputs.verified(path, external_inputs)
    if not result['independent_score_and_metric_recomputation']:
        raise ValueError('External score replay missing')
    figure, axes = plt.subplots(2, 2, figsize=(11.5, 6.1), layout='constrained')
    data = []
    results = {r['method']: r for r in result['results']}
    order = [name for name in METHODS if name in results]
    for row_i, (subset, label) in enumerate((('all_clean_pairs', '全1,559ペア'),
                                             ('unseen_compounds', '学習データに同一化合物なし（1,433ペア）'))):
        for ax, key, metric in zip(axes[row_i], ('auroc', 'average_precision'), ('AUROC', 'AP')):
            values = [results[name][subset][key]['mean'] for name in order]
            points = [[r[subset][key] for r in results[name]['runs']] for name in order]
            base = .5 if key == 'auroc' else results['smrtnet']['runs'][0][subset]['prevalence']
            bars(ax, [METHODS[name] for name in order], values, f'{label} ／ {metric}',
                 points=points, reference=base, limit=1.11)
            data.extend(dict(method=METHODS[name], subset=subset, metric=key, mean=value,
                             baseline=base, **{f'run{i}': v for i, v in enumerate(group, 1)})
                        for name, value, group in zip(order, values, points))
    table(output, '04_external_benchmark', data)
    save(figure, output, '04_external_benchmark')
    return True


def timing_inputs(row):
    return dict(
        fields(row, 'status', 'method', 'cpu', 'threads', 'candidates', 'queries',
               'k', 'p50_ms', 'p95_ms', 'total_scoring_seconds'),
        times=[fields(hit, 'compound_id', 'ms') for hit in row['times']],
        ready=fields(row['ready'], 'rss_bytes'),
        memory=fields(row['memory'], 'rss_bytes', 'peak_rss_bytes'),
    )


def matched_scans(output, inputs):
    paths = [TIMING / f'{method}.json' for method in ('model_c', 'smrtnet')]
    if not all(inputs.available(path) for path in paths):
        return []
    rows = [inputs.verified(path, timing_inputs) for path in paths]
    for key in ('host', 'cpu', 'threads', 'candidates', 'queries', 'k'):
        if rows[0].get(key) != rows[1].get(key):
            raise ValueError(f'Unmatched scoring conditions: {key}')
    if [r['compound_id'] for r in rows[0]['times']] != [r['compound_id'] for r in rows[1]['times']]:
        raise ValueError('Unmatched search queries')
    data = []
    for r in rows:
        ms = np.array([s['ms'] for s in r['times']])
        np.testing.assert_allclose([np.median(ms), np.percentile(ms, 95), ms.sum()/1000],
                                   [r['p50_ms'], r['p95_ms'], r['total_scoring_seconds']])
        identity = {'method': r['method']}
        if 'host' in r:
            identity['host'] = r['host']
        identity.update(fields(r, 'cpu', 'threads', 'candidates', 'queries', 'k'))
        if 'job_id' in r:
            identity['job_id'] = r['job_id']
        data.append(dict(identity, p50_ms=r['p50_ms'], p95_ms=r['p95_ms'], total_s=r['total_scoring_seconds'],
                         ready_rss_mib=r['ready']['rss_bytes']/MIB,
                         final_rss_mib=r['memory']['rss_bytes']/MIB,
                         peak_rss_mib=r['memory']['peak_rss_bytes']/MIB))
    figure, axes = plt.subplots(2, 2, figsize=(10, 5.5), layout='constrained')
    for ax, key, title in zip(axes.flat, ('total_s', 'p50_ms', 'p95_ms', 'peak_rss_mib'),
                              ('49クエリの処理時間の合計（秒）', '検索時間の中央値（ms/クエリ）',
                               '検索時間のP95（ms/クエリ）', 'プロセスのピークRSS（MiB）')):
        bars(ax, [METHODS[r['method']] for r in data], [r[key] for r in data], title,
             log=key != 'peak_rss_mib')
    table(output, '05_exhaustive_cached_scoring', data)
    save(figure, output, '05_exhaustive_cached_scoring', folder='reference_figures')
    return data


def gpu_reference(output, inputs):
    record = inputs.json(
        LEGACY / 'gpu_fp32/report.json',
        lambda row: dict(fields(row, 'status', 'candidates', 'batch_size'),
                         environment=fields(row['environment'], 'gpu'),
                         actual_catalogue_scan=fields(row['actual_catalogue_scan'], 'samples',
                                                      'median_ms', 'p95_ms', 'mean_ms')),
    )
    if record['status'] != 'completed':
        raise ValueError('Incomplete SMRTnet GPU reference')
    aggregate = record['actual_catalogue_scan']
    data = [dict(method='SMRTnet', gpu=record['environment']['gpu'], queries=aggregate['samples'],
                 candidates=record['candidates'], batch_size=record['batch_size'],
                 p50_s=aggregate['median_ms']/1000, p95_s=aggregate['p95_ms']/1000,
                 sum_s=aggregate['mean_ms']*aggregate['samples']/1000)]
    figure, ax = plt.subplots(figsize=(6.6, 2.65), layout='constrained')
    bars(ax, ['中央値（P50）', '95パーセンタイル（P95）'], [data[0]['p50_s'], data[0]['p95_s']],
         'SMRTnetの全符号化・上位500件の取得（秒/クエリ）')
    table(output, '06_smrtnet_gpu_full_forward', data)
    save(figure, output, '06_smrtnet_gpu_full_forward', folder='reference_figures')


def database(output, inputs):
    inventory = inputs.verified(
        SCALE / 'data/inventory.json',
        lambda row: fields(row, 'status', 'unique_window_sequences', 'elapsed_seconds'),
    )
    prep = inputs.json(TIMING / 'scale_prepare_accounting.json',
                       lambda row: fields(row, 'exit_status', 'failed', 'ru_maxrss_kib'))
    job_id = inventory.get('job_id')
    if (job_id is not None and prep['job_id'] != str(job_id)) or prep['exit_status'] or prep['failed']:
        raise ValueError('RNA catalogue job accounting differs from inventory')
    docs = [('windows.tsv', 'Window catalogue'), ('selected_windows.fasta', 'Selected FASTA'),
            ('folded.txt', 'RNAfold output'), ('parents.sqlite', 'Source parent inventory')]
    identity = {'stage': 'RNA catalogue preparation'}
    if job_id is not None:
        identity['job_id'] = job_id
    rows = [dict(identity, windows=inventory['unique_window_sequences'],
                 elapsed_s=inventory['elapsed_seconds'], peak_rss_mib=prep['ru_maxrss_kib']/1024)]
    for file, name in docs:
        path = SCALE / 'data' / file
        rows.append(dict(stage=name, file=file, bytes=inputs.size(path)))
    figure, axes = plt.subplots(1, 3, figsize=(12.8, 3.1), layout='constrained',
                                gridspec_kw={'width_ratios': [1, 1, 2.1]})
    bars(axes[0], ['前処理'], [rows[0]['elapsed_s']/60], '処理時間（分）')
    bars(axes[1], ['前処理'], [rows[0]['peak_rss_mib']], 'ピークRSS（MiB）')
    bars(axes[2], [name for _, name in docs], [r['bytes']/MIB for r in rows[1:]],
         '生成ファイル容量（MiB）', log=True)
    table(output, '07_rna_catalogue_preparation', rows)
    save(figure, output, '07_rna_catalogue_preparation')


def index_reference(output, inputs):
    source = inputs.json(
        LEGACY / 'faiss_same_host.json',
        lambda result: {'test': [
            dict(fields(row, 'backend', 'options'),
                 quality=fields(row['quality'], 'num_queries', 'mean_recall', 'min_recall'),
                 latency=fields(row['latency'], 'single_median_ms', 'single_p95_ms'))
            for row in result['test']
        ]},
    )
    figure, axes = plt.subplots(1, 2, figsize=(10.2, 3.3), layout='constrained')
    data = []
    labels = []
    for r in source['test']:
        option = r['options']
        label = 'Flat' if r['backend'] == 'flat' else f"IVF Flat (nprobe={option['nprobe']})"
        labels.append('Flat（全件検索）' if r['backend'] == 'flat'
                      else f"IVF Flat（探索リスト{option['nprobe']}個）")
        data.append(dict(index=label, options=option, candidates=6129, queries=r['quality']['num_queries'],
                         p50_ms=r['latency']['single_median_ms'], p95_ms=r['latency']['single_p95_ms'],
                         overlap_percent=100*r['quality']['mean_recall'],
                         minimum_overlap_percent=100*r['quality']['min_recall']))
    bars(axes[0], labels, [r['p50_ms'] for r in data], '検索時間の中央値（ms/クエリ）')
    bars(axes[1], labels, [r['p95_ms'] for r in data], '検索時間のP95（ms/クエリ）')
    table(output, '08_index_reference_6129', data)
    save(figure, output, '08_index_reference_6129', folder='reference_figures')
    return data, labels


def retrieval_efficiency(output, scans, indexes, index_labels):
    """One chapter figure with separate panels for the two timing scopes."""
    figure = plt.figure(figsize=(10.4, 5.4), layout='constrained')
    grid = figure.add_gridspec(2, 2, height_ratios=(1, 1.25))
    scan_labels = [METHODS[row['method']] for row in scans]
    bars(figure.add_subplot(grid[0, 0]), scan_labels, [row['p50_ms'] for row in scans],
         '(a) 全候補の採点・順位付け\n時間の中央値（ms/クエリ、対数目盛）', log=True)
    bars(figure.add_subplot(grid[0, 1]), scan_labels, [row['peak_rss_mib'] for row in scans],
         '(b) 全候補の採点・順位付け\nピークRSS（MiB）')
    latencies = [row['p50_ms'] for row in indexes]
    bars(figure.add_subplot(grid[1, :]), index_labels, latencies,
         '(c) FAISS索引検索\n時間の中央値（ms/クエリ）と平均ANN-Recall@500（%）',
         limit=max(latencies)*1.55, colors=[GRAY, '#5879a4', '#5879a4'],
         value_labels=[f"{row['p50_ms']:.3f} ms ／ {row['overlap_percent']:.3f}%" for row in indexes])
    save(figure, output, '05_retrieval_efficiency')


def single_thread_speed(output, inputs):
    path = REPORTS / 'search_speed_20261126_1thread/summary.csv'
    if not inputs.available(path):  # The v1 archive omits these timings.
        return
    rows = inputs.table(path, 'method', 'queries', 'candidates', 'k', 'one_thread_p50_ms')
    if {(r['queries'], r['candidates'], r['k']) for r in rows} != {('49', '6129', '500')}:
        raise ValueError('Unexpected single-thread search conditions')
    labels = [REPORT_LABELS.get(r['method'], r['method']) for r in rows]
    values = [float(r['one_thread_p50_ms']) for r in rows]
    with plt.rc_context({'font.size': 18}):
        fig, ax = plt.subplots(figsize=(11.58, 8.151), layout='constrained')
        bars(ax, labels, values, '', log=True,
             value_labels=[f'{v:,.0f}' if v >= 100 else f'{v:.3g}' for v in values])
        fig.suptitle('CPU 1スレッドでの全候補採点・順位付け\n'
                     '事前計算済み特徴を使用、49化合物 × RNA候補6,129件、上位500件を取得',
                     fontsize=21)
        ax.set_xlabel('クエリあたりの時間の中央値（ms、対数目盛）')
        ax.set_xticks([1, 10, 100, 1000, 10000], ['1', '10', '100', '1,000', '10,000'])
        ax.tick_params(axis='x', labelsize=15)
        for label in ax.texts:
            label.set_fontsize(16)
        save(fig, output, '11_retrieval_speed_1thread')


def ann_index(path):
    relative = Path(*Path(path).parts[-3:])
    if len(relative.parts) != 3 or relative.parts[0] != 'ann' or relative.name != 'index.faiss':
        raise ValueError(f'Unexpected ANN index path: {path}')
    return relative


def ann_selection(row):
    return {'choices': {
        trial: {method: {'path': str(ann_index(build['path']))} for method, build in methods.items()}
        for trial, methods in row['choices'].items()
    }}


def full_scale(output, inputs):
    path = REPORTS / 'real_rna_scale_20261117'
    if not inputs.available(path / 'verification.json'):
        return False
    inputs.verified(path / 'verification.json')
    sizes = (100000, 300000, 1000000)
    methods = ('flat', 'hnsw', 'ivf')
    measured = inputs.table(path / 'index.csv', 'n', 'repeat', 'backend', 'threads',
                            'p50_ms', 'p95_ms', 'peak_rss_bytes', 'index_bytes', 'ann_recall100')
    online_measured = inputs.table(path / 'online.csv', 'n', 'repeat', 'backend',
                                   'device', 'p95_ms', 'peak_rss_bytes')
    rows = [r for r in measured if r['threads'] == '1']
    online = [r for r in online_measured if r['device'] == 'cpu']
    selection = inputs.json(SCALE / 'ann/selection.json', ann_selection)['choices']
    figures = []
    for r in rows:
        n, rep, method = int(r['n']), int(r['repeat']), r['backend']
        report = ann_index(selection[f'{n}_{rep}'][method]['path']).with_name('report.json')
        build = inputs.verified(SCALE / report, lambda row: fields(row, 'status', 'build_seconds'))
        match = next(o for o in online if (o['n'], o['repeat'], o['backend']) ==
                     (str(n), str(rep), method))
        figures.append(dict(n=n, repeat=rep, index=method, search_p50_ms=float(r['p50_ms']),
                            search_p95_ms=float(r['p95_ms']), cpu_online_p95_ms=float(match['p95_ms']),
                            index_peak_rss_mib=float(r['peak_rss_bytes'])/MIB,
                            online_peak_rss_mib=float(match['peak_rss_bytes'])/MIB,
                            index_mib=float(r['index_bytes'])/MIB, index_build_s=build['build_seconds'],
                            ann_recall100_percent=100*float(r['ann_recall100'])))
    table(output, '09_real_rna_scale', figures)
    specs = [('index_build_s', '索引構築時間（秒）'), ('index_mib', '索引ファイル容量（MiB）'),
             ('index_peak_rss_mib', '索引検索のピークRSS（MiB）'),
             ('online_peak_rss_mib', 'オンライン検索のピークRSS（MiB）'),
             ('search_p50_ms', '索引検索時間の中央値（ms/クエリ）'),
             ('search_p95_ms', '索引検索時間のP95（ms/クエリ）'),
             ('cpu_online_p95_ms', 'SMILES入力から結果返却までのP95（ms/クエリ）'),
             ('ann_recall100_percent', 'ANN-Recall@100（%）')]
    fig, axes = plt.subplots(4, 2, figsize=(11.3, 11.2), layout='constrained')
    palette = (BLUE, '#5879a4', '#b87940')
    index_labels = {'flat': 'Flat（全件検索）', 'hnsw': 'HNSW', 'ivf': 'IVF'}
    for ax, (key, title) in zip(axes.flat, specs):
        for j, method in enumerate(methods):
            for i, n in enumerate(sizes):
                vals = [r[key] for r in figures if r['index'] == method and r['n'] == n]
                if vals:
                    ax.bar(i+(j-1)*.24, np.mean(vals), width=.22, color=palette[j], zorder=2)
        ax.set_xticks(range(len(sizes)), ['10万件', '30万件', '100万件'])
        ax.set_title(title, loc='left', fontweight='semibold')
        ax.grid(axis='y', alpha=.2, zorder=0)
        ax.spines[['top', 'right']].set_visible(False)
        if key == 'index_build_s':
            ax.set_yscale('log')
    present = {row['index'] for row in figures}
    fig.legend(handles=[Patch(facecolor=color, label=index_labels[method])
                        for method, color in zip(methods, palette) if method in present],
               frameon=False, ncols=3, loc='outside upper center')
    save(fig, output, '09_real_rna_scale')
    embedding_rows = []
    for n in sizes:
        chunks = [inputs.verified(
            SCALE / f'chunks/chunk{i:02d}.json',
            lambda row: dict(fields(row, 'status', 'start', 'stop', 'seconds', 'torch_peak_allocated'),
                             memory=fields(row['memory'], 'peak_rss_bytes')),
        ) for i in range(1, n//50000 + 1)]
        if [(c['start'], c['stop']) for c in chunks] != [(i, i+50000) for i in range(0, n, 50000)]:
            raise ValueError('Incomplete embedding run coverage')
        embedding_rows.append(dict(windows=n, jobs=len(chunks),
                                   sum_encode_seconds=sum(c['seconds'] for c in chunks),
                                   max_chunk_peak_rss_mib=max(c['memory']['peak_rss_bytes'] for c in chunks)/MIB,
                                   max_chunk_gpu_allocated_mib=max(c['torch_peak_allocated'] for c in chunks)/MIB))
    table(output, '10_real_rna_embedding', embedding_rows)
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.2), layout='constrained')
    labels = [f"{r['windows']//10000}万件" for r in embedding_rows]
    for ax, (key, title) in zip(axes, (('sum_encode_seconds', '埋め込み生成時間の合計（秒）'),
                                      ('max_chunk_peak_rss_mib', 'タスク別ピークRSSの最大値（MiB）'),
                                      ('max_chunk_gpu_allocated_mib', 'GPU割当量のピーク（MiB）'))):
        bars(ax, labels, [r[key] for r in embedding_rows], title)
    save(fig, output, '10_real_rna_embedding')
    return True


def verify_csv(output, reference):
    manifest = json.loads((reference / 'manifest.json').read_text(encoding='utf-8'))
    original_data = Path('result') / manifest['source_snapshot'] / 'data'
    verified_tables = []
    for artifact in manifest['artifacts']:
        source = Path(artifact['source'])
        if source.parent != original_data or source.suffix != '.csv':
            continue
        expected = reference / artifact['file']
        if sha256(expected) != artifact['sha256']:
            raise ValueError(f'Published CSV checksum differs: {expected}')
        with (output / 'data' / source.name).open(encoding='utf-8', newline='') as stream:
            reader = csv.DictReader(stream)
            omitted = set(artifact.get('omitted_columns', ()))
            columns = [name for name in reader.fieldnames if name not in omitted]
            generated_rows = [fields(row, *columns) for row in reader]
        with expected.open(encoding='utf-8', newline='') as stream:
            reader = csv.DictReader(stream)
            if columns != reader.fieldnames or generated_rows != list(reader):
                raise ValueError(f'Regenerated CSV differs from {expected}: {source.name}')
        verified_tables.append(source.name)
    if not verified_tables:
        raise ValueError(f'No thesis CSV references found in {reference / "manifest.json"}')
    return verified_tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--inputs', type=Path, help='Replay a verified figure input archive (.json.gz)')
    group.add_argument('--export-inputs', type=Path, help='Save the inputs to a new .json.gz file')
    parser.add_argument('--output', type=Path, help='Directory for data, figures and status.json')
    parser.add_argument('--runs-dir', type=Path, default=ROOT / 'retrieval/runs')
    parser.add_argument('--reports-dir', type=Path, default=ROOT / 'reports')
    companion = Path(os.environ.get('RNA_RETRIEVAL_ROOT', ROOT.parent / 'rna-retrieval'))
    parser.add_argument('--reference-dir', type=Path,
                        default=companion / 'artifacts/smrtnet_pair_timing_20261019')
    parser.add_argument('--timing-dir', type=Path, help='Directory containing the three timing input JSON files')
    parser.add_argument('--font-file', type=Path, help='Path to a Japanese font file')
    parser.add_argument('--verify-against', type=Path, help='Verify regenerated CSVs against a results directory')
    args = parser.parse_args()
    if (args.inputs or args.export_inputs) and args.output is None:
        parser.error('--inputs and --export-inputs require --output')
    if args.export_inputs and args.export_inputs.exists():
        parser.error(f'Input archive already exists: {args.export_inputs}')
    output = (args.output or ORIGINAL_OUTPUT).resolve()
    timing = args.timing_dir
    if timing is None:
        timing = output / 'data'
        if not (timing / 'scale_prepare_accounting.json').is_file():
            timing = ORIGINAL_OUTPUT / 'data'
    inputs = FigureInputs(
        {'runs': args.runs_dir, 'reports': args.reports_dir, 'reference': args.reference_dir, 'timing': timing},
        archive=args.inputs, record=args.export_inputs is not None,
    )

    if args.font_file:
        font_manager.fontManager.addfont(args.font_file)
        font = font_manager.FontProperties(fname=args.font_file)
    else:
        font = font_manager.FontProperties(family=['Noto Sans CJK JP', 'IPAexGothic', 'Hiragino Sans', 'Meiryo'])
        try:
            font = font_manager.FontProperties(fname=font_manager.findfont(font, fallback_to_default=False))
        except ValueError as exc:
            raise RuntimeError('Install Noto Sans CJK JP or pass --font-file.') from exc
    family = font.get_name()
    plt.rcParams.update({'font.family': [family, 'DejaVu Sans'], 'font.size': 9.5, 'text.color': INK,
                         'axes.labelcolor': INK, 'axes.edgecolor': '#92a2ad'})
    for name in ('data', 'figures'):
        (output / name).mkdir(parents=True, exist_ok=True)
    cv_figures(output, inputs)
    ablation(output, inputs)
    external_done = external(output, inputs)
    scans = matched_scans(output, inputs)
    gpu_reference(output, inputs)
    database(output, inputs)
    indexes, index_labels = index_reference(output, inputs)
    if scans:
        retrieval_efficiency(output, scans, indexes, index_labels)
    scale_done = full_scale(output, inputs)
    single_thread_speed(output, inputs)
    status = dict(cv_six_methods='complete', ablation='complete', external_5_methods=external_done,
                  matched_cpu_scoring=bool(scans), large_db_preprocessing='complete',
                  large_db_search_and_index=scale_done,
                  figure_png_sha256={p.name: sha256(p) for p in sorted((output / 'figures').glob('*.png'))})
    if args.verify_against:
        status['verified_csv'] = verify_csv(output, args.verify_against)
    if args.inputs or args.export_inputs:
        if not (external_done and scans and scale_done):
            raise ValueError('A portable reproduction requires all thesis analysis inputs')
        if args.export_inputs:
            status['input_archive_sha256'] = inputs.export(args.export_inputs)
        else:
            status['input_archive_sha256'] = sha256(args.inputs)
    (output / 'status.json').write_text(json.dumps(status, indent=2)+'\n')
    print(json.dumps(status, indent=2))


if __name__ == '__main__':
    main()
