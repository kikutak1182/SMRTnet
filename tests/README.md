# テスト

[検索ツール](../docs/search.md) のテストは NumPy と pytest だけで実行できます。

```sh
python -m pytest -q tests/test_catalog_search.py
```

`fixtures/search/` は人工のRNA候補、2次元ベクトル、内積から計算した期待順位を含みます。`fixtures/model_bundle/` は配布モデルの既存の参照埋め込みです。

全テストはRiboGraphの環境と [rna-retrieval](../environments/README.md#rna-retrieval) のソースを使います。`test_rna_scale.py` はRNAfoldを起動します。`RNAFOLD` で実行ファイルを指定するか PATH に追加してください。

```sh
export PYTHONPATH="$(cd ../rna-retrieval && pwd)/src:$PWD"
export DGLBACKEND=pytorch
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 .venv-local/bin/python -m pytest
```
