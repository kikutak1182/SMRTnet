# 提案手法

[Predictor](predictor/) はSMRTnet由来の特徴からRNAと化合物のベクトルを得ます。Model CのRNA側は、局所構造グラフの表現を加えたうえでL2正規化します。[Retrieval](retrieval/) はベクトルと対応する候補IDを入力に順位を返します。

| 手順 | 入口 |
| --- | --- |
| Model Cの学習 | `python -m retrieval.local_experiment --help` |
| Model Cの生入力の符号化 | [local_inference.py](predictor/local_inference.py) の `LocalRetrievalModel` |
| 初期Bi-encoderの学習・埋め込み出力 | `python -m retrieval.train --help`、`python -m retrieval.export_embeddings --help` |
| 厳密索引・IVF索引 | [索引構築と検索](retrieval/README.md) |
| 研究条件での評価 | [実験一覧](../experiments/README.md) |

Model Cの実験での重み選択、比較手法と共通の評価手順は [評価条件](../docs/evaluation.md) に記載しています。

## 既存特徴で入力を確認

対応する公開backboneとfold別特徴を配置したら、Model Cの学習を始める前にキャッシュのSHA-256とIDを確認できます。

```sh
bash retrieval/run_local_experiment.sh --fold 1 --conditions C --seeds 42 \
  --device cpu --features-only \
  --feature-root /path/to/local_features \
  --output-dir runs/model_c/fold1_seed42
```

再学習時は `--graph-cache`、epoch、使用するデバイスも指定します。実験時の特徴と対応する重みの配置は [再現・共有手順](../docs/reproduction.md#学習比較を移行する場合) を参照してください。
