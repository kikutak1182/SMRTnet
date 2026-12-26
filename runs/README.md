# 実行成果物

新しい実行では、ログ、途中の重み、特徴キャッシュ、全件ランキング、計測の生データを `runs/<実験名>/<実行ID>/` に保存します。出力先を指定できる入口には `--output-dir`、`--output` または `--root` で渡します。個々の実行内容はGitの対象外で、論文に使う集計と図は [results/](../results/) に置きます。

既存の実行は、凍結済みプロトコルが絶対パスを参照するため `retrieval/runs/` にあります。この作業ツリーでは `runs/legacy` からも開けます。

### 12月18日の比較に使ったファイル

| 手法 | 重み | RNA検索索引 |
| --- | --- | --- |
| RiboGraph | `runs/legacy/local_cv200_20261025/fold*/C_seed*/best.pt` | `runs/dual_search_20261218/fold*/c200/` |
| RiboAnchor | `runs/dual_final_20261218/fold*/` の `chem.pt` と `rna.pt` | `runs/dual_final_20261218/fold*/index/` |

重みと索引は同じfoldの組を使います。[手法名と実験ID](../docs/evaluation.md#手法名と実験id) ・ [検索手順](../experiments/dual_retrieval.md)

実行設定、コードコミット、入力・重みのハッシュ、fold・seed、主要ライブラリのバージョン、計測時のCPU/GPUとスレッド数を実行ディレクトリに残してください。既存の集計コードが使う `reports/` と `result/` はローカルの作業パスとして維持しています。
