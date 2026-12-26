"""Make the compact metric table and Japanese comparison figure from audited CSVs."""
import argparse
import csv
from pathlib import Path

from retrieval.retrieval_validation_audit import ROOT, write_csv


def build(path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    from matplotlib.lines import Line2D

    with (path / 'summary.csv').open(encoding='utf-8') as f:
        data = {}
        for r in csv.DictReader(f):
            key = (r['protocol'], r['method'])
            data.setdefault(key, {})[r['metric']] = float(r['mean'])
    names = ('rna_hit1', 'rna_recall5', 'rna_recall10', 'rna_precision10',
             'rna_hit10', 'rna_mrr', 'rna_ef10', 'rna_ndcg10', 'rna_map',
             'compound_recall100', 'compound_precision100', 'compound_hit100',
             'compound_recall500', 'compound_mrr500', 'labelled_auroc', 'labelled_ap')
    write_csv(path / 'comparison.csv', [
        dict(protocol=p, method=m, **{k: v[k] for k in names})
        for (p, m), v in data.items()
    ])

    ink, grid = '#173046', '#dce4e9'
    plt.rcParams.update({'font.family': ['Noto Sans CJK JP', 'DejaVu Sans'], 'font.size': 11,
                         'text.color': ink, 'axes.labelcolor': ink, 'xtick.color': ink,
                         'ytick.color': ink, 'axes.titleweight': 'bold'})
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.8), sharey=True)
    fig.subplots_adjust(top=.74, bottom=.24, left=.064, right=.97, wspace=.19)
    fig.text(.036, .917, 'RNAから化合物を検索したときの Recall@5', size=19, weight='bold')
    fig.text(.036, .85, '各点は5分割の等重み平均。λ はRNA→化合物の損失にかける重み。', size=11)
    weights = [0, 25, 50, 75, 100]
    designs = [('', '#00746D', 'o', '各seedの指標平均'),
               ('_ensemble', '#365DB2', 's', '3 seedのスコア平均')]
    for ax, p, title in zip(axes, ('public', 'cold_rna'),
            ('公開の化合物分割   /   候補32〜49件', 'Cold RNA   /   候補341件')):
        ax.set_title(title, loc='left', pad=11, fontsize=13)
        ax.set_ylim(0, .72)
        ax.set_yticks([0, .15, .3, .45, .6])
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_xticks(weights, ['0', '0.25', '0.50', '0.75', '1'])
        ax.set_xlim(-5, 105)
        ax.tick_params(length=0, pad=7, labelleft=True)
        ax.set_xlabel('λ', labelpad=3)
        ax.spines[:].set_visible(False)
        ax.grid(axis='y', color=grid, linewidth=.8)
        ax.set_axisbelow(True)
        for suffix, color, marker, label in designs:
            y = [data[p, f'w{w}{suffix}']['rna_recall5'] for w in weights]
            ax.plot(weights, y, marker=marker, color=color, linewidth=2, markersize=6, label=label)
            ax.annotate(f'{y[2]:.2%}', (50, y[2]), xytext=(0, 10 if suffix else -18),
                        textcoords='offset points', ha='center', color=color, weight='bold')
    level = data['cold_rna', 'train_frequency']['rna_recall5']
    axes[1].axhline(level, linestyle=(0, (4, 3)), color='#A9521C', lw=1.6, zorder=1)
    handles = axes[0].get_legend_handles_labels()[0]
    handles.append(Line2D([], [], color='#A9521C', ls='--', lw=1.6,
                          label=f'Cold RNAの頻度順   {level:.2%}'))
    fig.legend(handles=handles, frameon=False, loc='lower center', ncol=3, bbox_to_anchor=(.5,.016))
    fig.savefig(path / 'recall5.png', dpi=160)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--path', type=Path, default=ROOT / 'results/bidirectional_20261215')
    build(parser.parse_args().path)
