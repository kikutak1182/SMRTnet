# テスト

CPU検索の手順は [ルートREADME](../README.md#cpuで検索を確認) を参照してください。`fixtures/search/` は人工のRNA候補、2次元ベクトル、内積から計算した期待順位を含みます。`fixtures/model_bundle/` は配布モデルの既存の参照埋め込みです。

全テストはRiboGraphの環境と [rna-retrieval](../environments/README.md#rna-retrieval) のソースを使います。`test_rna_scale.py` はRNAfoldを起動します。

```sh
export PYTHONPATH="$(cd ../rna-retrieval && pwd)/src:$PWD"
export DGLBACKEND=pytorch
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 .venv-local/bin/python -m pytest
```
