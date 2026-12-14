# 実験

| 課題 | 実行コード | 集計 |
| --- | --- | --- |
| 化合物→RNA | [compound_to_rna/](compound_to_rna/) | [結果](../results/compound_to_rna/) |
| RNA→化合物 | [rna_to_compound/](rna_to_compound/) | [結果](../results/rna_to_compound/) |
| 局所構造アブレーション | [ablation/](ablation/) | [結果](../results/ablation/) |
| 外部データ評価 | [external_benchmark/](external_benchmark/) | [結果](../results/external_benchmark/) |
| 厳密検索と近似検索の比較 | [ann_accuracy/](ann_accuracy/) | [結果](../results/ann_accuracy/) |
| 検索・符号化・索引構築の計測 | [scalability/](scalability/) | [結果](../results/scalability/) |
| 実RNAカタログ | [real_rna_search/](real_rna_search/) | [結果](../results/real_rna_search/) |

公開5-fold分割とseedを固定した評価では、[共通の照合コード](common/retrieval_validation_audit.py) から化合物ID、RNA ID、既知ペア、fold別集計を得ます。評価対象と指標の定義は [評価条件](../docs/evaluation.md) を参照してください。

先に [環境定義](../environments/README.md) と入力データを準備し、各モジュールの `--help` で引数を確認します。クラスタでの実行は [SGE起動手順](../scripts/hpc/README.md) を参照してください。既存の検証済み実行を参照する比較は、その実行の特徴キャッシュ、学習済み重み、凍結済みプロトコルを使用します。新たに取得した重みや設定で実行する場合は別の出力先を使います。
