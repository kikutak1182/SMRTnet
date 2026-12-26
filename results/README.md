# 主な実験と結果

[検索4手法の比較](../README.md#公開5分割の検索結果) はテスト化合物207件、逆方向は陽性のある RNA 延べ3,459件、計3,843既知陽性ペアを対象にしています。検索版の RiboGraph は3 seed の内積を平均した `c200` です。修論の早期停止版とは重み選択と集計方法が異なります。

| 実験 | 結果 | 原表 |
| --- | --- | --- |
| SMRTnet と比較5手法 | 早期停止版 RiboGraph の Recall@100 は48.99%、逆方向 Recall@5 は44.93% | [順方向](compound_to_rna/summary.csv) · [逆方向](rna_to_compound/summary.csv) |
| RNA 局所構造 | 構造分岐の追加で Recall@100 が43.38%から51.47%に上昇。各 seed の指標を平均 | [比較](ablation/summary.csv) |
| RiboAnchor | 化合物→RNA で RiboGraph の54.38%から64.59%に上昇 | [分割別・速度](dual_encoder_20261218/README.md) |
| RiboPrint | 4特徴に k-mer と指紋を追加すると RNA→化合物で48.81%から70.53%に上昇 | [入力比較](riboprint/README.md) · [3手法の各分割](riboprint/folds.csv) |
| 双方向学習 | RNA→化合物で49.24%から61.61%に上昇。RNA 配列を分離すると35.27%で、頻度順の36.98%を下回る | [条件と集計](bidirectional_20261215/README.md) |
| 近傍特徴と勾配ブースティング | 公開分割の Multiview は順方向67.77%、逆方向65.24% | [別分割との比較](multiview_20261216/README.md) |
| 外部データ | 親 RNA・化合物ペアの AUROC は SMRTnet 0.741、RiboGraph 0.644 | [集計](external_benchmark/summary.csv) |
| RiboPrint の事前選別 | 100万候補・49クエリで全件検索と上位100件の集合が一致。CPU 単発中央値は73.75 ms から6.19 ms に短縮。符号化・索引構築を除く | [計測](riboprint_prefilter/paired.csv) · [詳細](riboprint_prefilter/README.md) |

公開分割では訓練に現れた RNA も候補になります。未知 RNA への一般化や、未測定ペアの結合を示す結果ではありません。[指標と評価条件](../docs/evaluation.md) · [実験コード](../experiments/README.md)

[実 RNA 検索](real_rna_search/summary.csv) · [近似索引](ann_accuracy/measurements.csv) · [計算時間](scalability/cached_scoring.csv) · [修論の原表一覧](manifest.json) · [図表の再生成](../docs/reproduction.md)
