# ベクトル検索

**RiboAnchor** は射影後の320次元ベクトルをそのまま使い、[専用の内積索引](../../retrieval/dual_index.py) で検索します。追加のL2正規化は順位を変えるため、[RiboAnchorの検索手順](../../experiments/dual_retrieval.md) に従ってください。

## RiboGraphと初期bi-encoder

ベクトルによる索引構築と検索には [指定コミットの rna-retrieval](../../environments/README.md#rna-retrieval) を使用します。候補ファイル `vectors.npy` はfloat32の2次元配列、`ids.txt` はベクトルと同じ行順の1行1IDです。クエリには候補と同じ学習済みモデル・埋め込み次元・正規化のベクトルを渡します。

```sh
rna-build-index --embeddings vectors.npy --ids ids.txt --metric cosine \
  --index-type flat --output data/indexes/flat
rna-build-index --embeddings vectors.npy --ids ids.txt --metric cosine \
  --index-type ivf --nlist 64 --nprobe 8 --output data/indexes/ivf
rna-search --index data/indexes/ivf --query query.npy --top-k 100
```

この例では初期Bi-encoderの出力にも使えるように、索引側でL2正規化する `cosine` を指定しています。RiboGraphが出力する単位ベクトル同士には `inner_product` も使えます。IVFの設定値は候補数と検証用クエリに合わせます。大規模評価の構築・測定コードは [experiments/ann_accuracy/](../../experiments/ann_accuracy/) にあります。

埋め込みと索引には、元のチェックポイントのSHA-256、fold・seed、次元と正規化、候補IDファイルとベクトルのSHA-256を記録します。索引にはFAISSの版、index種別、`nlist`・`nprobe`、構築時のseedも記録します。初期Bi-encoderの出力形式は [埋め込み仕様](../../docs/embedding_specification.md) を参照してください。
