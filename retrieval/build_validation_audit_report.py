"""Package the completed audit and stopping verification into readable outputs."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import shutil

import numpy as np

from retrieval.retrieval_validation_audit import ROOT, read_json, write_json, write_csv, catalogue

LABELS = {
    "SMRTnet_public": "SMRTnet public",
    "SMARTBind_retrained": "SMARTBind retrained",
    "Proposed_legacy": "Proposed legacy",
    "Proposed_matched_A": "Matched control A",
    "Proposed_local_C": "RiboGraph",
    "Train_RNA_popularity": "Train RNA popularity",
}


def main(output, experiment):
    baseline = read_json(output / "baseline/summary.json")
    early = read_json(experiment / "report/summary.json")
    verification = read_json(experiment / "report/verification.json")
    if verification["status"] != "passed" or len(verification["runs"]) != 45:
        raise ValueError("All 45 early-stopping selections must be verified")
    summary = baseline + early
    for row in summary:
        if row["model"] == "SMRTnet_public":
            row["policy"] = "published_fixed"
    write_csv(output / "comparison.csv", summary)
    write_json(output / "comparison.json", summary)
    target = output / "early_stopping"
    shutil.copytree(experiment / "report", target)
    for name in ("protocol.json", "jobs.json", "validation_patience_sensitivity.csv"):
        shutil.copyfile(experiment / name, target / name)
    selections = verification["runs"]
    write_csv(output / "stopping_epochs.csv", [dict(model=r["model"], fold=r["fold"], seed=r["seed"],
        selected_epoch=r["selected_epoch"], stop_epoch=r["stop_epoch"],
        validation_recall100=r["validation_recall100"], reused=bool(r["reused_checkpoint"]),
        mode=r.get("execution_mode", "verified_history_replay")) for r in selections])
    data = catalogue()
    details = []
    for path in (output / "baseline/query_metrics.csv", target / "query_metrics.csv"):
        with path.open() as stream:
            details.extend(csv.DictReader(stream))
    grouped = {}
    for row in details:
        key = row["model"], row["policy"], int(row["fold"]), int(row["compound_id"])
        grouped.setdefault(key, []).append(row)
    case_counts = []
    for (model, policy, fold, cid), rows in sorted(grouped.items()):
        values = [int(r["positives_in_top100"]) for r in rows]
        case_counts.append(dict(model=model, policy="published_fixed" if model == "SMRTnet_public" else policy,
            fold=fold, compound_id=cid, smiles=data["compounds"][cid], num_known_positives=len(data["positive"][cid]),
            mean_correct_in_top100=float(np.mean(values)), min_correct_in_top100=min(values), max_correct_in_top100=max(values),
            seed42=next((r["positives_in_top100"] for r in rows if r["seed"] == "42"), ""),
            seed43=next((r["positives_in_top100"] for r in rows if r["seed"] == "43"), ""),
            seed44=next((r["positives_in_top100"] for r in rows if r["seed"] == "44"), "")))
    write_csv(output / "per_compound_top100_counts.csv", case_counts)
    before, after = {r["model"]: r for r in baseline}, {r["model"]: r for r in early}
    lines = [
        "RNA検索精度の再検証（2026-11-06）", "",
        "元ラベル、全候補スコア、保存Top-100、分割、選択checkpointを照合した。既存評価のRecall@100は再現した。",
        "ただし高いmacro Recallは、上位100件の高い的中率や、未知RNAファミリーへの汎化を意味しない。", "",
        "1. 現在の計算", "",
        "化合物cの既知正例集合をP(c)、全6,129 RNA候補からの上位100件をT100(c)とすると、",
        "Recall@100(c)=|P(c)∩T100(c)|/|P(c)|、Precision@100(c)=|P(c)∩T100(c)|/100。",
        "化合物間で平均し、3seedをfold内で平均後、5foldを等重み平均する。seedのスコアensembleではない。",
        "例えば既知正例が2件で1件を回収すればRecallは50%、Precisionは1%。",
        "testは49/40/42/44/32化合物、計207化合物・3,843正例ペア。候補は配列＋構造で同定し、全候補から検索する。",
        "341化合物すべてが1回ずつtestになる通常の5fold分割ではなく、公開testで評価されるのは207種類のみ。公開分割を保つ比較として解釈する。",
        "Recall@500、HitRate@100、先頭正例順位のMRR@500も併記する。元論文の二値分類Recallとは評価課題が異なる。", "",
        "2. 保存結果の再計算", "",
        "| 方法 | Recall@100 | 上位100件の平均既知正解数 | Precision@100 | micro Recall@100 | Recall@500 | HitRate@100 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    order = ["SMRTnet_public", "SMARTBind_retrained", "Proposed_legacy", "Proposed_local_C", "Proposed_matched_A", "Train_RNA_popularity"]
    for name in order:
        row = before[name]
        lines.append(f"| {LABELS[name]} | {row['recall100']:.2%} | {row['positives_in_top100']:.3f}件 | {row['precision100']:.2%} | {row['micro_recall100']:.2%} | {row['recall500']:.2%} | {row['hit100']:.2%} |")
    lines += ["", "主表は5fold等重み。micro Recallはseed平均後の回収正例総数/3,843。重み付けが異なる。",
        "207化合物を各100件検索した計20,700枠での回収正例数（seed平均）は、SMRTnet 466件、SMARTBind 258.333件、旧提案832件、RiboGraph 962.333件。",
        "非整数は3seedの平均であり、個々のseed・化合物での件数は整数。全化合物を直接平均したprecisionもcomparison.csvに別列で保存した。", "",
        "3. 懸念点と確認できた範囲", "",
        "- fold内の化合物の完全一致・canonical SMILES重複は0件。元ラベルの重複・矛盾もなく、確認したRecall@100の集計ミスは見つからなかった。",
        "- RNAは共有候補集。testの3,843正例ペア中3,647件（94.90%）のRNA入力がtrainにもある。未知RNAへの汎化を測る分割ではない。",
        "- testの72/207化合物はtrainと非空Murcko scaffoldを共有し、29/207はtrain最近傍のMorgan Tanimotoが0.8以上。未知骨格への評価とも異なる。",
        "- 訓練正例で頻出するRNAを、化合物を見ずに全queryへ返すだけでRecall@100=23.37%。データ頻度の偏りがあり、ランダム順位の期待Recall@100=1.63%だけを基準にすると改善を大きく見せる。",
        "- 化合物ごとの正例数は1〜405、中央値7。正例数の少ない化合物も同じ重みでmacro平均する。RiboGraphのmacro Recallは51.47%だがmicroでは25.04%。単一指標で評価しない。",
        "- 6,129候補には4,838種類の配列しかなく、851配列が複数構造を持つ。SMARTBindは配列しか見ないため同点になる。構造を区別する現在の課題と各モデルの入力差を明示する必要がある。",
        "- 原論文では接触位置の前後15ntを切り出して31nt正例断片を作る。したがって中央±5ntのpoolingに有利な位置情報が入力設計に含まれる可能性がある、というのが今回の推論。任意の全長RNAで結合部位も未知の課題とは区別する。[SMRTnet原論文 Methods](https://www.nature.com/articles/s41587-025-02942-z#Sec2)",
        "- 上位100件のうち未ラベルはRiboGraphで平均94.85件。未ラベルを実験陰性と断定できないため、Precisionは既知正例の的中率であり、実験での真の結合率ではない。TNが不明なので全候補の通常のAccuracyは算出しない。",
        "- 提案法は公開SMRTnetの教師あり学習済み特徴を継承する。SMARTBind再学習はRNA-FM事前学習＋新規headから開始し、相互作用学習済み重みは使わない。loss・陰性抽出・更新範囲も違い、同じ200epochでも構造だけを公平に比較した実験ではない。",
        "- SMARTBindの固定margin=0.6に対しsigmoid(cosine)の最大差は約0.4621。tripletのhinge内は常に正で、理想的な正負例でも下限約0.1379（陰性項が存在する場合）。公式設定に沿う条件だが、十分な最適化済み比較相手とは断定できず、early stoppingだけではこの損失設計の差を解消しない。",
        "- testは改良中に繰り返し参照済み。今回は既存testでの継続比較。early stoppingを入れても独立性は回復しない。親RNA/PDB/切り出し位置の情報がなく、近い窓の重複やRNAファミリー単位の独立性も検証できない。",
        "- 公開SMRTnet backboneの元学習ログがなく、配布重みと公開foldの対応を前提にしている。元コードと原論文にはvalidation AUC・patience20のearly stoppingがあるが、配布重みの実際の停止履歴は未確認。[原論文 Training epochs](https://www.nature.com/articles/s41587-025-02942-z)",
        "- 本監査は手元ファイルの8,229正例を対象とする。原論文本文の8,672相互作用という記載との違いは、集計段階や配布版の違いを含め由来を未確認。この監査の再現成功を、論文の全実験の再現成功と同一視しない。[原論文 Dataset](https://www.nature.com/articles/s41587-025-02942-z)", "",
        "4. early stoppingの検証", "",
        "全条件でmonitor=当該foldのvalidation macro Recall@100、patience=20、min_delta=0、最大200epoch。epoch0除外、同点は改善に数えず、終了後に最良重みを復元。testを停止条件に使わない。",
        "提案2版は保存validation履歴へ規則を時系列に適用した。最良epochが一致する保存prefix checkpointを使用し、不足分は同じGPU種別・コードで停止epochまで再学習して履歴一致を確認した。",
        "SMARTBindの過去軌跡は現在の実行環境では一致しなかった。原因を特定済みとは扱わず、失敗した再現試行を除外し、全15条件を新規初期化して学習中に同じ規則で終了した。新旧差には実行条件による軌跡差も含まれる。",
        "公開SMRTnetは固定参照であり、今回そのbackboneを再学習したearly stopping実験ではない。", "",
        "| 方法 | 200epoch内の最良値：R@100 | early stopping：R@100 | 差 | early：正解数/100件 | early：P@100 | early：R@500 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in ("SMARTBind_retrained", "Proposed_legacy", "Proposed_local_C"):
        b, a = before[name], after[name]
        lines.append(f"| {LABELS[name]} | {b['recall100']:.2%} | {a['recall100']:.2%} | {(a['recall100']-b['recall100'])*100:+.2f}pt | {a['positives_in_top100']:.3f}件 | {a['precision100']:.2%} | {a['recall500']:.2%} |")
    lines += ["", "| 方法 | 停止epoch：中央値（最小〜最大） | 採用epoch：中央値（最小〜最大） |", "| --- | ---: | ---: |"]
    for name in ("SMARTBind_retrained", "Proposed_legacy", "Proposed_local_C"):
        part = [r for r in selections if r["model"] == name]
        stop, selected = [r["stop_epoch"] for r in part], [r["selected_epoch"] for r in part]
        lines.append(f"| {LABELS[name]} | {np.median(stop):g} ({min(stop)}〜{max(stop)}) | {np.median(selected):g} ({min(selected)}〜{max(selected)}) |")
    c = after["Proposed_local_C"]
    lines += ["", f"early stopping後もRiboGraphのRecall@100は{c['recall100']:.2%}。この条件で残るモデル間差と、上記のデータ・学習条件の制約を分けて解釈する。",
        "独立した確認には、今後参照しない新規testを確保し、化合物scaffoldと親RNA/配列clusterで分け、各分割でbackboneも学習し直す必要がある。これは今回のearly stopping比較では未実施。", "",
        "再計算コード：[retrieval_validation_audit.py](../../retrieval/retrieval_validation_audit.py)、[bias audit](../../retrieval/audit_retrieval_bias.py)、[early stopping](../../retrieval/early_stopping_validation.py)。",
        "計算根拠：rna-retrieval/src/rna_retrieval/metrics.py:recall_at_k、retrieval/compare_epochs.py:evaluate_embeddings、元SMRTnet main.pyのAUC選択・early stopping、SMARTBind model/margin.pyとtrain_smartbind_cv.py。",
        "個々の化合物の件数はper_compound_top100_counts.csv、詳細指標はbaseline/query_metrics.csvとearly_stopping/query_metrics.csv、epochと検証はstopping_epochs.csvとearly_stopping/verification.json。", "",
        "再実行（出力先は新しいディレクトリを指定）：", "",
        "```bash",
        ".venv-local/bin/python -m retrieval.retrieval_validation_audit --output reports/NEW_AUDIT/baseline",
        "SMRTNET_ROOT=$PWD bash retrieval/run_early_stopping_validation.sh prepare --output retrieval/runs/NEW_EARLY_STOP",
        "# worker-localはRTX 6000 Ada、worker-legacyはRTX A6000のGPU qsubへ投入。",
        "# worker-smartもGPU qsub、task=1..15。各modeへ--outputと--taskを渡す。",
        "# 全worker完了後、CPUでcollect --outputを実行する。",
        "```", "",
    ]
    (output / "report.md").write_text("\n".join(lines))
    plot(output, before, after)
    write_json(output / "completion.json", dict(status="completed", verified_early_models=45,
        historical_baseline_reproduced=True, independent_new_test=False,
        stopping_design="Proposed history replay; SMARTBind fresh online training; published SMRTnet fixed reference"))


def plot(output, before, after):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = ["SMRTnet_public", "SMARTBind_retrained", "Proposed_legacy", "Proposed_local_C"]
    x = np.arange(len(names))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    for ax, metric, ylabel, factor in ((axes[0], "recall100", "Macro Recall@100 (%)", 100),
                                      (axes[1], "positives_in_top100", "Known positives per 100 retrieved RNAs", 1)):
        ax.bar(x - .18, [before[n][metric] * factor for n in names], .36, label="Historical selected weights", color="#94a3b8")
        vals = [after[n][metric] * factor if n in after else np.nan for n in names]
        ax.bar(x + .18, vals, .36, label="Early stopping: patience 20", color="#0f766e")
        ax.set_xticks(x, ["SMRTnet\npublic fixed", "SMARTBind\nretrained", "Proposed\nlegacy", LABELS["Proposed_local_C"]])
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
    axes[0].legend(fontsize=8)
    fig.suptitle("207 test compounds, 6,129 RNA candidates; equal fold means after seed averaging\nExisting test reused; SMARTBind early stopping is a fresh run")
    fig.savefig(output / "comparison.png", dpi=180)
    fig.savefig(output / "comparison.pdf")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--experiment", type=Path, required=True)
    args = parser.parse_args()
    main(args.output, args.experiment)
