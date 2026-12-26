# RiboPrint の事前選別を試す

[実験結果と使い分け](../../results/riboprint_prefilter/README.md) ・ [上界の証明](../../results/riboprint_prefilter/theory.md) ・ [単体テスト](../../tests/test_riboprint_prefilter.py)

## 既存の256次元ベクトルを検索する

必要なのは NumPy、C++17 コンパイラとベクトル。Python 3.10、NumPy 1.26.4、GCC 12で動作確認した。以下はプロジェクト直下での例。CPU 固有の命令を有効にするため、使うマシンごとにビルドする。AVX-512 VNNI が有効であれば整数内積命令を使用し、非対応ではスカラ計算に切り替わる。高速化率は実測機のもの。通常の最近接丸めを使い、`-ffast-math` を付けないこと。

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p runs/riboprint_prefilter
g++ -std=c++17 -O3 -march=native -fPIC -shared experiments/riboprint_prefilter/scan.cpp \
    -o runs/riboprint_prefilter/scan.so
```

保存済みの公開 fold 1 で使う場合の最小例。ベクトルを読み出す部分だけ置き換えれば他の同じ形式の行列にも使える。

```python
import json
from pathlib import Path
import numpy as np
from experiments.riboprint_prefilter.index import Index

path = Path("runs/dual_inductive_20261216/fold1.npz")
info = json.loads(path.with_suffix(".json").read_text())
start = 256 * info["selected"].index("masked")
with np.load(path) as z:
    c, x = [z[key][:, start:start+256].copy() for key in ("compound", "rna")]

# 構築は一度だけ。候補の行番号が ID になる。
idx = Index(x, c[info["split"]["train"]], width=48, projection="balanced")
q = c[info["split"]["test"][0]]
scores, ids, count = idx.search(q, k=100)
full_scores, full_ids, _ = idx.search(q, k=100, mode="flat")
np.testing.assert_array_equal(ids, full_ids)
np.testing.assert_array_equal(scores, full_scores)
print(ids[:5], count, idx.extra_bytes, idx.vnni)
```

- ベクトルは FP32 へ変換される。ノルム1.01以下の有限な入力を使う。学習・候補・クエリは同一モデルの同じ座標順にそろえる。外部IDで同点を処理したい場合は、候補を外部IDの昇順に並べてから行番号を戻す。
- `Index(x)` は基底変換のない256次元 INT8。学習側のベクトルがない場合や、数値条件を満たさず変換の構築が拒否された場合に使える。`projection="catalogue"` は RNA だけの非中心化主成分、`"joint"` は双方の二次モーメントの和。圧縮幅は4の倍数。元の行列も内部でコピーして保持する。
- `mode="certified"` が既定で、元の内積が必要な候補数も返す。`audit=True` では件数の代わりにその行番号を返す。固定件数だけ再計算する `mode="approx", budget=256` では上位保証を失う。
- モデルなしのテストは `.venv-local/bin/python -m pytest -q tests/test_riboprint_prefilter.py` で実行できる。ポータブル版とネイティブ版を一時ディレクトリにビルドする。

## 公開実験の再現

ログ、コンパイルしたライブラリと大規模行列は `runs/riboprint_prefilter`、集計は `results/riboprint_prefilter` に置いた。元の学習済み重みや未追跡の実験資産はこの集計に含めていない。以下の実験用コマンドは対応する測定ファイルを更新する。

1. 公開5分割の `runs/dual_inductive_20261216/fold{1..5}.{npz,json}`、データと元の分割を用意する。[100万件の再符号化手順](../../results/riboprint_prefilter/scale_data/README.md)は既存のRNAcentral入力と公開CV1の固定特徴・学習済み重みを使う。
2. [benchmark.sh](benchmark.sh) がビルドと [benchmark.py](benchmark.py) の実行を行う。CPU 1スレッドに制限したローカル環境か、プロジェクトの SGE で実行する。後続の [paired.py](paired.py) は48次元版と FAISS を交互に測定し、[ivf.py](ivf.py) は IVF-Flat のリスト数を変える。FAISS 1.9.0 を用いた。

```bash
mkdir -p runs/riboprint_prefilter/logs
qsub -terse -cwd -j y -pe OpenMP 2 -o runs/riboprint_prefilter/logs -q tsmall \
    -N rp_check -l mem_req=6g,h_vmem=16g,h_rt=00:12:00 experiments/riboprint_prefilter/benchmark.sh
# 上記の完了後、同じ CPU 命令を使える計算ノードで実行
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv-local/bin/python -m experiments.riboprint_prefilter.paired
.venv-local/bin/python -m experiments.riboprint_prefilter.ivf
```

3. [化合物特徴の代替と経路選択](../../results/riboprint_prefilter/cheap_query/README.md)、[候補 RNA の事前選別](../../results/riboprint_prefilter/cheap_bank/README.md)、[上位外の陽性保持](../../results/riboprint_prefilter/positive_screen/README.md) はそれぞれの手順を参照。各スクリプトの既定の出力先は上記集計ディレクトリの各サブディレクトリ。
4. [diagnostics.py](diagnostics.py) は `runs/smrtnet4_20261224/cases/positive_pairs.csv` の元順位と全既知陽性を照合し、`cheap_query/summary.csv` の差分を再計算する。[viewer.py](viewer.py) は `turnover.csv` と `paired*.csv` からオフラインの比較ページを再生成する。

```bash
export LD_LIBRARY_PATH="$PWD/../rna-retrieval/.model-runtime/system-libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
.venv-local/bin/python -m experiments.riboprint_prefilter.diagnostics
.venv-local/bin/python -m experiments.riboprint_prefilter.viewer
```

元の集計は [search_first.csv](../../results/riboprint_prefilter/search_first.csv) にも残した。最終コードで取り直した [search.csv](../../results/riboprint_prefilter/search.csv) と全60行の速度以外の指標が一致した。測定値自体のビット一致は想定しない。
