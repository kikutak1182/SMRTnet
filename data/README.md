# データ

| パス | 内容 |
| --- | --- |
| [raw/SMRTnet/](raw/SMRTnet/) | SMRTnet公開版の学習・評価データ |
| [splits/smrtnet/](splits/smrtnet/) | 公開の5-fold化合物分割。各foldのtrain、validation、testを収録 |
| [benchmarks/search_validation/](benchmarks/search_validation/) | 初期モデルの登録・検索検証用カタログ、クエリ、ラベル |
| `processed/` | 新規生成した学習テーブル |
| `embeddings/` ・ `indexes/` | 埋め込みと対応する索引のローカル保存先 |

公開データの旧パス `data/SMRTnet_data.txt` などと、旧分割パス `dataset_cv_best/` は同じファイルを参照します。SMRTnetの学習データはSMILES、RNA配列、二次構造、ラベルの順のヘッダーなしTSVです。RNA候補の同一性は配列と二次構造の組で判定します。

研究の主比較には公開5-fold分割を使用しました。検索検証用の初期モデルに付属するholdoutの由来は [検証データの説明](benchmarks/search_validation/README.md) に記載しています。
