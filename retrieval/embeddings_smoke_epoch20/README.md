# モデル配布用の検証fixture

epoch 20のGPU exportから保存したRNA 2件・化合物2件の小さな参照データです。
`retrieval/build_model_bundle.py` のデフォルトの `--verification-source` として使います。

- `rna_metadata.tsv` / `compound_metadata.tsv`: runtime検証に使う原文入力。
- `rna_embeddings.npy` / `compound_embedding.npy`: export時の独立した期待値。
  NumPy `float32`、shape `(2, 128)`、projection後・L2正規化前です。
- `rna_ids.txt` / `compound_ids.txt`: 参照データの行順に対応するID。

配布作成時は、runtimeから新しく生成した出力をこの参照embeddingと比較します。
単なる再生成可能なキャッシュとは異なるため、このディレクトリはGitに含めます。
通常の全件embedding、学習checkpoint、評価出力、完成したモデル配布物は
`.gitignore` で除外し、ローカルの実験成果物として保持します。
