# 実験

| 課題 | 実行コード | 集計 |
| --- | --- | --- |
| 検索4手法の再集計 | [CPU で照合](../docs/search.md) | [検索結果](../README.md#公開5分割の検索結果) |
| RiboPrint と事前選別 | [学習](dual_inductive.md) · [選別](riboprint_prefilter/README.md) | [入力比較](../results/riboprint/README.md) · [計測](../results/riboprint_prefilter/README.md) |
| RiboGraphと比較手法の化合物→RNA検索 | [compound_to_rna/](compound_to_rna/) | [結果](../results/compound_to_rna/) |
| RiboGraphと比較手法のRNA→化合物検索 | [rna_to_compound/](rna_to_compound/) | [結果](../results/rna_to_compound/) |
| 双方向対照学習・Cold RNA | [実行手順](rna_to_compound/bidirectional.md) | [追加実験の結果](../results/bidirectional_20261215/README.md) |
| 化合物・RNAの近傍特徴と勾配ブースティング | [実行・検索](multiview.md) | [3分割条件の比較](../results/multiview_20261216/README.md) |
| RiboAnchorとRiboGraphの内積検索 | [学習・検索・検証](dual_retrieval.md) | [公開5分割と検索速度](../results/dual_encoder_20261218/README.md) |
| 局所構造アブレーション | [ablation/](ablation/) | [結果](../results/ablation/) |
| 外部データ評価 | [external_benchmark/](external_benchmark/) | [結果](../results/external_benchmark/) |
| 厳密検索と近似検索の比較 | [ann_accuracy/](ann_accuracy/) | [結果](../results/ann_accuracy/) |
| 検索・符号化・索引構築の計測 | [scalability/](scalability/) | [結果](../results/scalability/) |
| 実RNAカタログ | [real_rna_search/](real_rna_search/) | [結果](../results/real_rna_search/) |

公開5-fold分割とseedを固定した評価では、[共通の照合コード](common/retrieval_validation_audit.py) から化合物ID、RNA ID、既知ペア、fold別集計を得ます。評価対象と指標の定義は [評価条件](../docs/evaluation.md) を参照してください。

先に [環境定義](../environments/README.md) と入力データを準備し、各モジュールの `--help` で引数を確認します。クラスタでの実行は [SGE起動手順](../scripts/hpc/README.md) を参照してください。既存の検証済み実行を参照する比較は、その実行の特徴キャッシュ、学習済み重み、凍結済みプロトコルを使用します。新たに取得した重みや設定で実行する場合は別の出力先を使います。
