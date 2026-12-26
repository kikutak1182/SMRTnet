# 双方向対照学習の実行記録

[結果と評価条件](../../results/bidirectional_20261215/README.md) ・ [学習](../../retrieval/bidirectional_cv.py) ・ [集計](../../retrieval/bidirectional_report.py) ・ [RNAの対応を入れ替える対照評価](../../retrieval/bidirectional_diagnostics.py)

## 実行したジョブ

| SGE ID | 処理 |
| --- | --- |
| 672005 | データとグラフの照合、公開分割・Cold RNA分割の準備 |
| 672006 | 各分割のGPU試行。λ=0.5、2 epoch、テスト採点なし |
| 672007 | 15タスクの配列ジョブ。各タスクで1 fold・1 seedの10条件を学習 |
| 672008 | 全テストスコアから両方向の検索・ペア評価を集計 |
| 672009 | 再集計とRNAの対応を入れ替えた対照評価。共通ファイルは672008の集計と一致 |

作業ディレクトリは `runs/bidirectional_20261215/`。重みとスコアのパスは `train/{public,cold_rna}/fold{1..5}/seed{42,43,44}/w{0,25,50,75,100}/`。各フォルダに `best.pt`、`test_scores.npz`、`history.json`、`summary.json` がある。スコア行列は化合物×RNAで、両軸の元カタログIDを同じNPZに保存した。採用重みは `state` キーに入り、[make_model](../../retrieval/bidirectional_cv.py) が対応するモデルを構成する。

## 再実行

リポジトリ直下から同じSGE環境で実行する。[RiboGraph環境](../../environments/README.md) の `.venv-local`、RDKit、scikit-learnを使用。既存の `retrieval/runs/` 以下に局所構造グラフ、公開分割の訓練・検証・テスト特徴、`rna_fusion_cv_20261120/` のプロトコルと採用重み・スコア、`reports/rna_fusion_cv_20261120/summary.csv` が必要。過去のプロトコルのファイル名は元サーバーの絶対パスを参照する。これらはGitの対象外。

新規実行では別の出力先を指定する。以下の例では配列ジョブの同時実行を4タスクまでに制限する。

```bash
set -eu
out="runs/bidirectional_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$out/logs"
common=(-terse -cwd -pe OpenMP 2 -j y -o "$out/logs")
worker=scripts/hpc/run_bidirectional_cv.sh
prep=$(qsub "${common[@]}" -q tsmall -N birna_prep -l mem_req=4g,h_vmem=16g,h_rt=00:15:00 "$worker" prepare --root "$out")
pilot=$(qsub "${common[@]}" -q fsmall -N birna_pilot -hold_jid "$prep" -l mem_req=4g,h_vmem=16g,h_rt=00:15:00,gpu=1 "$worker" pilot --root "$out")
train=$(qsub "${common[@]}" -q fsmall -N birna_cv -hold_jid "$pilot" -l mem_req=4g,h_vmem=16g,h_rt=00:45:00,gpu=1 -t 1-15 -tc 4 "$worker" train --root "$out")
qsub "${common[@]}" -q tsmall -N birna_eval -hold_jid "${train%%.*}" -l mem_req=4g,h_vmem=12g,h_rt=00:20:00 scripts/hpc/collect_bidirectional_cv.sh --root "$out" --output "$out/checked"
```

集計ジョブ終了後、`checked/verification.json` の `verified_new_runs` が150、`cold_rna_sequence_overlap` が0であることと、`checked/rna_permutation.csv` が生成されたことを確認する。主要指標と図は `.venv-local/bin/python -m retrieval.plot_bidirectional_cv --path "$out/checked"` で生成できる。描画にはNoto Sans CJK JPを使用した。
