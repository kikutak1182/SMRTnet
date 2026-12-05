"""Render the thesis figures from completed, verified experiment artifacts."""
from __future__ import annotations

import argparse
import csv
from itertools import chain
from pathlib import Path
import json
import math

import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import numpy as np

from retrieval.comparator_experiment import sha

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / 'retrieval/runs'
REPORTS = ROOT / 'reports'
AUDIT = REPORTS / 'retrieval_validation_20261106'
NATIVE = REPORTS / 'rnamigos_cv_20261117'
REVERSE = REPORTS / 'reverse_retrieval_20261117'
EXTERNAL = RUNS / 'external_benchmark_20261117_r2'
SCALE = RUNS / 'real_rna_scale_20261117'
LEGACY = ROOT.parent / 'rna-retrieval/artifacts/smrtnet_pair_timing_20261019'

METHODS = dict(model_c='Model C', smrtnet='SMRTnet', smartbind='SMARTBind', rnasmol='RNAsmol',
               deeprna='DeepRNA-DTI', rnamigos='RNAmigos2-Compat')
PLOT_LABELS = {
    'Model C': '提案手法',
    'RNAmigos2-Compat': 'RNAmigos2',
    'Window catalogue': 'RNA候補データ（TSV）',
    'Selected FASTA': 'ウィンドウ配列（FASTA）',
    'RNAfold output': '二次構造予測（RNAfold）',
    'Source parent inventory': '親RNA管理用データ（SQLite）',
}
BLUE, GRAY, INK = '#146775', '#b6c7d3', '#21333d'
MIB = 2**20
FOLDS = range(1, 6)


def read(path):
    return json.loads(path.read_text())


def read_table(path, delimiter=','):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream, delimiter=delimiter))


def verified(path):
    value = read(path)
    if value['status'] != 'passed':
        raise ValueError(f'Unverified result: {path}')
    return value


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
    colors = colors or [BLUE if label == 'Model C' else GRAY for label in labels]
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


def cv_figures(output):
    specs = [('recall100', 'Recall@100（%）', '%'), ('precision100', 'Precision@100（%）', '%'),
             ('recall500', 'Recall@500（%）', '%'), ('hit100', 'HitRate@100（%）', '%'),
             ('mrr500', 'MRR@500', '')]
    keys = [key for key, _, _ in specs]
    base = read_table(AUDIT / 'baseline/seed_metrics.csv')
    early = read_table(AUDIT / 'early_stopping/seed_metrics.csv')
    summary = read(REPORTS / 'comparator_validation_20261109/comparison.json')
    native = verified(NATIVE / 'compat_cv_verification.json')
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
        records = [verified(p) for p in paths]
        runs[method] = folds([dict(fold=r['fold'], seed=r['seed'], **r['test']) for r in records], keys)
    runs['rnamigos'] = folds(read(NATIVE / 'compat_cv_folds.json'), keys)
    native_summary = read(NATIVE / 'compat_cv_summary.json')
    for method, record in zip(('smrtnet', 'smartbind', 'model_c', 'rnasmol', 'deeprna'), summary):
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
    verified(REVERSE / 'verification.json')
    source = read(REVERSE / 'per_run.json')
    rev = {method: folds([r for r in source if r['method'] == method], rev_keys,
                         seeds=1 if method == 'smrtnet' else 3)
           for method in METHODS if method != 'rnamigos'}
    native_runs = []
    for fold in FOLDS:
        for seed in (42, 43, 44):
            path = RUNS / f'rnamigos_reverse_20261117/cv/fold{fold}/seed{seed}/reverse_queries.json'
            current = read(path)
            native_runs.append(dict(fold=fold, seed=seed,
                                    **{key: float(np.mean([r[key] for r in current])) for key in rev_keys}))
    rev['rnamigos'] = folds(native_runs, rev_keys)
    expected_rev = read(NATIVE / 'reverse_comparison.json')
    for row in expected_rev:
        method = 'rnamigos' if row['method'] == native_summary['method'] else row['method']
        np.testing.assert_allclose([np.mean([r[key] for r in rev[method]]) for key in rev_keys],
                                   [row[key] for key in rev_keys], rtol=0, atol=1e-10)
    random_r10 = float(np.mean([10/n for n in (49, 40, 42, 44, 32)]))
    grouped_accuracy(output, '02_rna_to_compound_cv', rev_specs,
                     {label: rev[method] for method, label in METHODS.items() if method in rev},
                     reference={'recall10': random_r10*100, 'recall5': random_r10*50, 'ef10': 1})
    return runs, rev


def ablation(output):
    root = RUNS / 'local_cv200_20261025/report'
    verified(root / 'summary_verification.json')
    source = read_table(root / 'test_fold_means.tsv', '\t')
    # Condition B in the thesis figure corresponds to Model C in the run records.
    conditions = [('A', 'A', 'A：局所構造分岐なし'), ('B', 'C', 'B：局所構造分岐あり')]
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


def external(output):
    path = EXTERNAL / 'results.json'
    if not path.exists():
        return False
    result = verified(path)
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


def matched_scans(output):
    paths = [output / 'data' / f'{method}.json' for method in ('model_c', 'smrtnet')]
    if not all(p.exists() for p in paths):
        return []
    rows = [verified(p) for p in paths]
    for key in ('host', 'cpu', 'threads', 'candidates', 'queries', 'k'):
        if rows[0][key] != rows[1][key]:
            raise ValueError(f'Unmatched scoring conditions: {key}')
    if [r['compound_id'] for r in rows[0]['times']] != [r['compound_id'] for r in rows[1]['times']]:
        raise ValueError('Unmatched search queries')
    data = []
    for r in rows:
        ms = np.array([s['ms'] for s in r['times']])
        np.testing.assert_allclose([np.median(ms), np.percentile(ms, 95), ms.sum()/1000],
                                   [r['p50_ms'], r['p95_ms'], r['total_scoring_seconds']])
        data.append(dict(method=r['method'], host=r['host'], cpu=r['cpu'], threads=r['threads'],
                         candidates=r['candidates'], queries=r['queries'], k=r['k'], job_id=r['job_id'],
                         p50_ms=r['p50_ms'], p95_ms=r['p95_ms'], total_s=r['total_scoring_seconds'],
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


def gpu_reference(output):
    record = read(LEGACY / 'gpu_fp32/report.json')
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


def database(output):
    inventory = verified(SCALE / 'data/inventory.json')
    prep = read(output / 'data/scale_prepare_accounting.json')
    if prep['job_id'] != str(inventory['job_id']) or prep['exit_status'] or prep['failed']:
        raise ValueError('RNA catalogue job accounting differs from inventory')
    docs = [('windows.tsv', 'Window catalogue'), ('selected_windows.fasta', 'Selected FASTA'),
            ('folded.txt', 'RNAfold output'), ('parents.sqlite', 'Source parent inventory')]
    rows = [dict(stage='RNA catalogue preparation', job_id=inventory['job_id'],
                 windows=inventory['unique_window_sequences'], elapsed_s=inventory['elapsed_seconds'],
                 peak_rss_mib=prep['ru_maxrss_kib']/1024)]
    for file, name in docs:
        path = SCALE / 'data' / file
        rows.append(dict(stage=name, file=file, bytes=path.stat().st_size))
    figure, axes = plt.subplots(1, 3, figsize=(12.8, 3.1), layout='constrained',
                                gridspec_kw={'width_ratios': [1, 1, 2.1]})
    bars(axes[0], ['前処理'], [rows[0]['elapsed_s']/60], '処理時間（分）')
    bars(axes[1], ['前処理'], [rows[0]['peak_rss_mib']], 'ピークRSS（MiB）')
    bars(axes[2], [name for _, name in docs], [r['bytes']/MIB for r in rows[1:]],
         '生成ファイル容量（MiB）', log=True)
    table(output, '07_rna_catalogue_preparation', rows)
    save(figure, output, '07_rna_catalogue_preparation')


def index_reference(output):
    source = read(LEGACY / 'faiss_same_host.json')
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


def full_scale(output):
    path = REPORTS / 'real_rna_scale_20261117'
    if not (path / 'verification.json').exists():
        return False
    verified(path / 'verification.json')
    sizes = (100000, 300000, 1000000)
    methods = ('flat', 'hnsw', 'ivf')
    rows = [r for r in read_table(path / 'index.csv') if r['threads'] == '1']
    online = [r for r in read_table(path / 'online.csv') if r['device'] == 'cpu']
    selection = read(SCALE / 'ann/selection.json')['choices']
    figures = []
    for r in rows:
        n, rep, method = int(r['n']), int(r['repeat']), r['backend']
        build = verified(Path(selection[f'{n}_{rep}'][method]['path']).with_name('report.json'))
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
        chunks = [verified(SCALE / f'chunks/chunk{i:02d}.json') for i in range(1, n//50000 + 1)]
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'result/thesis_20261120')
    output = parser.parse_args().output.resolve()
    for name in ('data', 'figures'):
        (output / name).mkdir(parents=True, exist_ok=True)
    font = font_manager.FontProperties(family=['Noto Sans CJK JP', 'IPAexGothic', 'Hiragino Sans', 'Meiryo'])
    try:
        font_path = font_manager.findfont(font, fallback_to_default=False)
    except ValueError as exc:
        raise RuntimeError('Install a supported Japanese font, such as Noto Sans CJK JP, to render these figures.') from exc
    family = font_manager.FontProperties(fname=font_path).get_name()
    plt.rcParams.update({'font.family': [family, 'DejaVu Sans'], 'font.size': 9.5, 'text.color': INK,
                         'axes.labelcolor': INK, 'axes.edgecolor': '#92a2ad'})
    cv_figures(output)
    ablation(output)
    external_done = external(output)
    scans = matched_scans(output)
    gpu_reference(output)
    database(output)
    indexes, index_labels = index_reference(output)
    if scans:
        retrieval_efficiency(output, scans, indexes, index_labels)
    scale_done = full_scale(output)
    status = dict(cv_six_methods='complete', ablation='complete', external_5_methods=external_done,
                  matched_cpu_scoring=bool(scans), large_db_preprocessing='complete',
                  large_db_search_and_index=scale_done,
                  figure_png_sha256={p.name: sha(p) for p in sorted((output / 'figures').glob('*.png'))})
    (output / 'status.json').write_text(json.dumps(status, indent=2)+'\n')
    print(json.dumps(status, indent=2))


if __name__ == '__main__':
    main()
