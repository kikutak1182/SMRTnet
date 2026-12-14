# 実験結果

修論用に検証した集計CSVと図を収録しています。原ファイルの位置と収録ファイルのSHA-256は [manifest.json](manifest.json) に記録しています。

| 課題 | 主な集計 |
| --- | --- |
| 化合物→RNA | [6手法の5-fold集計](compound_to_rna/summary.csv) |
| RNA→化合物 | [6手法の5-fold集計](rna_to_compound/summary.csv) |
| 局所構造 | [アブレーション](ablation/summary.csv) |
| 外部データ | [親RNA–化合物ペア評価](external_benchmark/summary.csv) |
| 索引評価 | [6,129候補の基準](ann_accuracy/reference_6129.csv)、[大規模索引の実測](ann_accuracy/measurements.csv) |
| 計算性能 | [全件採点](scalability/cached_scoring.csv)、[スレッド数比較](scalability/thread_comparison.csv)、[カタログ準備](scalability/catalogue_preparation.csv) |
| 実RNAカタログ | [規模別の索引・検索](real_rna_search/summary.csv)、[埋め込み生成](real_rna_search/encoding.csv) |

## 集計条件

- 双方向検索のCSVには指標ごとの平均・標準偏差・fold別値を収録しています。化合物→RNAはtest計207化合物を6,129 RNA候補から検索し、RNA→化合物はfoldごとのtest化合物を候補としました。[評価条件](../docs/evaluation.md)
- 全件採点の主計測はCV1の49クエリと6,129候補を使用しています。索引検索の時間と、埋め込み生成を含むオンライン応答の時間はCSVの別列で確認できます。実RNAカタログの計測は10万・30万・100万窓です。
- CPU機種とスレッド数は採点比較CSVに収録しています。処理ホスト名とジョブIDは必要に応じて集計元から省き、対象列を [manifest.json](manifest.json) に記録しています。

## 図の再生成

共有用の解析入力アーカイブとCPU環境から再生成できます。`--verify-against results` を指定すると、再生成したCSVの列と値を収録済みのCSVと照合します。アーカイブの取得・作成・照合手順は [別サーバーでの再現と共有](../docs/reproduction.md) を参照してください。保存済みの原本はローカルの `result/thesis_20261120/` にあります。
