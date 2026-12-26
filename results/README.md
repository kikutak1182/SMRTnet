# 実験結果

[RiboAnchorとRiboGraphの比較](dual_encoder_20261218/README.md) では、同じ公開5分割で両手法の検索精度と速度を確認できます。保存済みのCSVやJSONを参照する際は [手法名と実験IDの対応表](../docs/evaluation.md#手法名と実験id) をご覧ください。

## RiboGraphと比較手法の修論用集計

原ファイルの位置と収録ファイルのSHA-256は [manifest.json](manifest.json) に記録しています。

| 課題 | 主な集計 |
| --- | --- |
| 化合物→RNA | [6手法の5-fold集計](compound_to_rna/summary.csv) |
| RNA→化合物 | [6手法の5-fold集計](rna_to_compound/summary.csv) |
| 局所構造 | [アブレーション](ablation/summary.csv) |
| 外部データ | [親RNA–化合物ペア評価](external_benchmark/summary.csv) |
| 索引評価 | [6,129候補の基準](ann_accuracy/reference_6129.csv)、[大規模索引の実測](ann_accuracy/measurements.csv) |
| 計算性能 | [全件採点](scalability/cached_scoring.csv)、[スレッド数比較](scalability/thread_comparison.csv)、[カタログ準備](scalability/catalogue_preparation.csv) |
| 実RNAカタログ | [規模別の索引・検索](real_rna_search/summary.csv)、[埋め込み生成](real_rna_search/encoding.csv) |

## 追加実験

[RiboPrintの軽量な事前フィルタ（2026-12-25）](riboprint_prefilter/README.md) で、元の上位を維持する検索、SMILESからの軽量化、既知陽性の保持を比較しました。[検索回数別の時間と陽性の入れ替わり](riboprint_prefilter/index.html)も確認できます。

[RiboAnchorの対照学習とFAISS検索（2026-12-18）](dual_encoder_20261218/README.md) に、RiboGraphとの比較、訓練RNAとの重複別の回収数、検索時間を収録しています。

[化合物・RNAの近傍特徴を使った検索（2026-12-16）](multiview_20261216/README.md) では、公開分割とCold RNAに加え、連続20塩基を共有するRNAをまとめた分割で評価しました。

[双方向対照学習とCold RNA評価（2026-12-15）](bidirectional_20261215/README.md) では、RNA→化合物の検証Recall@5で重みを選択し、片方向学習・双方向学習・頻度順を比較しました。修論の集計とは分けて記録しています。

## 集計条件

- 双方向検索のCSVには指標ごとの平均・標準偏差・fold別値を収録しています。化合物→RNAはtest計207化合物を6,129 RNA候補から検索し、RNA→化合物はfoldごとのtest化合物を候補としました。[評価条件](../docs/evaluation.md)
- 全件採点の主計測はCV1の49クエリと6,129候補を使用しています。索引検索の時間と、埋め込み生成を含むオンライン応答の時間はCSVの別列で確認できます。実RNAカタログの計測は10万・30万・100万窓です。
- CPU機種とスレッド数は採点比較CSVに収録しています。処理ホスト名とジョブIDは必要に応じて集計元から省き、対象列を [manifest.json](manifest.json) に記録しています。

## 図の再生成

共有用の解析入力アーカイブとCPU環境から再生成できます。`--verify-against results` を指定すると、再生成したCSVの列と値を収録済みのCSVと照合します。アーカイブの取得・作成・照合手順は [別サーバーでの再現と共有](../docs/reproduction.md) を参照してください。保存済みの原本はローカルの `result/thesis_20261120/` にあります。
