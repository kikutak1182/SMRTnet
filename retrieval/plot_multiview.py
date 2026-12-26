"""Plot fold means and individual folds of the fixed retrieval comparisons."""
import argparse
import csv
from pathlib import Path


def plot(path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    with (path / "summary.csv").open() as stream:
        data = {(r["protocol"], r["metric"], r["method"]): r for r in csv.DictReader(stream)}
    forward, reverse = "compound_recall100", "rna_recall5"
    common = [("one_side", "片側の特徴"), ("boost", "両側の特徴"), ("extended", "位置ずれなどを追加"),
              ("multiview", "提案法（2モデル平均）")]
    cold = [("frequency", "学習頻度順"), ("w100", "既存モデル λ=1"), ("joint_kmer", "配列＋構造のk-mer"),
            common[0], common[2], common[3]]
    panels = [
        ("public", forward, "化合物 → RNA　公開分割", "Recall@100　全6,129候補",
         [("c200", "RiboGraph（最大200 epoch）"), *common, ("hybrid_forward", "既存モデルと混合")]),
        ("public", reverse, "RNA → 化合物　公開分割", "Recall@5　32〜49候補",
         [("w75", "既存モデル λ=0.75"), *common, ("hybrid_reverse", "既存モデルと混合")]),
        ("cold_rna", reverse, "RNA → 化合物　配列の完全一致を除外", "Recall@5　全341候補", cold),
        ("grouped20", reverse, "RNA → 化合物　連続20塩基の一致を除外", "Recall@5　全341候補", cold),
    ]
    ink = "#183854"
    plt.rcParams.update({"font.family": ["Noto Sans CJK JP", "DejaVu Sans"], "font.size": 11,
                         "text.color": ink, "xtick.color": ink, "ytick.color": ink})
    fig, axes = plt.subplots(2, 2, figsize=(14.6, 8.3))
    fig.subplots_adjust(left=.18, bottom=.08, top=.788, right=.974, hspace=.62, wspace=.58)
    fig.text(.035, .93, "既知ペアと特徴量を使った検索精度", fontsize=21, weight="bold")
    fig.text(.035, .874, "丸は各分割の値、ひし形と右の数値は5分割の平均。各パネル内で比較してください。", size=12)
    for ax, (protocol, metric, title, subtitle, rows) in zip(axes.flat, panels):
        ax.text(0, 1.18, title, transform=ax.transAxes, fontsize=14, weight="bold")
        ax.text(0, 1.052, subtitle, transform=ax.transAxes, fontsize=11)
        ax.set_xlim(0, 1.23)
        ax.set_xticks([0, .2, .4, .6, .8, 1])
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_ylim(len(rows)-.5, -.5)
        ax.set_yticks(range(len(rows)), [v for _, v in rows])
        ax.tick_params(length=0, pad=6)
        ax.spines[:].set_visible(False)
        ax.grid(axis="x", color="#DDE5EB", lw=.8)
        for j, (method, _) in enumerate(rows):
            r = data[protocol, metric, method]
            v = [float(r[f"fold{k}"]) for k in range(1, 6)]
            avg = float(r["mean"])
            color = "#007A6A" if method == "multiview" else "#506F95"
            if method == "multiview":
                ax.axhspan(j-.46, j+.46, color="#E0F4EF", zorder=0)
            ax.plot([min(v), max(v)], [j]*2, lw=1.6, color=color, alpha=.5)
            ax.scatter(v, [j]*5, color=color, s=23, alpha=.55)
            ax.scatter([avg], [j], color=color, marker="D", s=68, edgecolor="white", lw=.9, zorder=3)
            ax.text(1.205, j, f"{avg:.2%}", va="center", ha="right", color=color, weight="bold")
    fig.savefig(path / "recall.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", type=Path, required=True)
    plot(parser.parse_args().path)
