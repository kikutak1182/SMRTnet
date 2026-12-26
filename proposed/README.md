# 提案手法

**RiboGraph** は [Predictor](predictor/) でSMRTnet由来の特徴とRNAの局所構造グラフを組み合わせ、L2正規化したベクトルを出力します。**RiboAnchor** は [訓練例との類似度](../retrieval/dual_landmarks.py) を使い、RNAと化合物を独立に320次元に射影します。**RiboPrint** は固定した SMRTnet 特徴に k-mer と分子指紋を加えます。3手法とも内積で順位を決めます。

| 手順 | 入口 |
| --- | --- |
| 3手法の検索 | [検索ツール](../docs/search.md) |
| RiboPrintの学習 | [実験手順](../experiments/dual_inductive.md) の `masked` 条件 |
| RiboGraphの学習 | `python -m retrieval.local_experiment --help` |
| RiboGraphの生入力の符号化 | [local_inference.py](predictor/local_inference.py) の `LocalRetrievalModel` |
| RiboAnchorの学習・圧縮 | [実験手順](../experiments/dual_retrieval.md) ・ [学習](../retrieval/dual_refine.py) ・ [射影と出力](../retrieval/dual_pack.py) |
| RiboAnchorの生入力の符号化・検索 | [dual_portable.py](../retrieval/dual_portable.py) の `Encoder` ・ [内積索引](../retrieval/dual_index.py) |
| 初期Bi-encoderの学習・埋め込み出力 | `python -m retrieval.train --help`、`python -m retrieval.export_embeddings --help` |
| 厳密索引・IVF索引 | [索引構築と検索](retrieval/README.md) |
| 研究条件での評価 | [実験一覧](../experiments/README.md) |

[手法名・実験IDと評価条件](../docs/evaluation.md) ・ [公開5分割での比較結果](../results/README.md)

## 既存特徴で入力を確認

対応する公開backboneとfold別特徴を配置したら、RiboGraphの学習を始める前にキャッシュのSHA-256とIDを確認できます。

```sh
bash retrieval/run_local_experiment.sh --fold 1 --conditions C --seeds 42 \
  --device cpu --features-only \
  --feature-root /path/to/local_features \
  --output-dir runs/model_c/fold1_seed42
```

再学習時は `--graph-cache`、epoch、使用するデバイスも指定します。実験時の特徴と対応する重みの配置は [再現・共有手順](../docs/reproduction.md#学習比較を移行する場合) を参照してください。
