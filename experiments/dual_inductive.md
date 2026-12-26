# 独立した化合物・RNAエンコーダによる検索

ここで扱う `inductive` は、k-mer計数を直接入力する比較モデルです。訓練例との類似度を使う **RiboAnchor** の手順は [RiboAnchorの学習・出力とRiboGraphとの比較](dual_retrieval.md) にあります。

12月24日の比較では **RiboPrint** を `masked` 単独の名称としています。RiboPrintはseed 42・43の2本を合わせた256次元です。保存済みの `inductive` は上位2条件を合わせた512次元で、`fold{f}.json` の `selected` が各256次元ブロックの順序を示します。

[学習・エクスポート・推論コード](../retrieval/dual_inductive.py) ・ [SGEジョブ](../scripts/hpc/run_dual_inductive.sh) ・ [テスト](../tests/test_dual_inductive.py)

公開化合物分割の各foldで、化合物とRNAの入力からそれぞれ独立に単位ベクトルを作る。推論時に訓練ペア、近傍検索、相手側のベクトルは使用しない。検索時のスコアは512次元ベクトル同士の内積で、FAISSの `IndexFlatIP` で検索できる。

## 表現と学習

- 化合物の入力にはキラリティを考慮した半径2のMorgan計数指紋（2,048次元）と、特徴クラスを用いるMorgan計数指紋（1,024次元）を用い、連結して平方根を取った。
- RNAは31塩基と対応する31文字の二次構造を受け取る。配列の5-mer・8-mer、配列と構造を組にした3-mer・5-merを数え、各1,024次元に格納する。語彙が1,024を超える場合は固定ハッシュで折り畳む。これらの位置に依存しない計数表の平方根を取り、計4,096次元とする。
- `raw` は上記の表現を用いる。ほかの3条件は、さらに同一foldのSMRTnet由来の固定256次元特徴を連結する。各ブロックは入力単位でL2正規化し、全入力のノルムを16に揃える。特徴の算出はバッチ内のほかのレコードに依存しない。
- 各塔は入力ドロップアウト（0.12）、192次元への線形変換、LayerNorm、GELU、ドロップアウト（0.15）、128次元への線形変換、LayerNorm、L2正規化の順に処理する。各塔が独自の重みを持ち、同じ対照損失を最小化する。学習時の内積スケールは初期値20、上限100の学習パラメータである。
- 正例ごとに、同じクエリのほかの正例を分母から除くInfoNCEを使う。既知陽性以外を対照に含めるため、未測定も含まれる。まずクエリ内で正例間を平均し、次に正例のあるクエリ間で平均する。逆方向の候補はミニバッチ内の訓練化合物に限る。

| 条件 | 入力 | 学習時のRNA候補 | 逆方向の損失比率 | 化合物バッチ上限 |
| --- | --- | --- | ---: | ---: |
| `mixed` | 計数＋固定特徴 | 全6,129件 | 0 | 48 |
| `masked` | 計数＋固定特徴 | 訓練に既知陽性があるRNA | 0 | 48 |
| `raw` | 計数 | 訓練に既知陽性があるRNA | 0 | 48 |
| `joint` | 計数＋固定特徴 | 全6,129件 | 0.2 | 128 |

`masked` と `raw` では、訓練に正例のないRNAが対照例としてだけ学習に入るのを防ぐため、学習時の対照集合を限定した。評価・エクスポートには全条件で全RNAを使う。公開カタログに含まれる全RNAには全データ中で既知陽性がある。カタログ選別の影響と公開テストの過去の参照については[監査報告](../docs/multiview_20261216_audit.md)を参照。

## モデルの選択

各foldで4条件×2 seed（42と43）を評価した。AdamW、学習率0.001、weight decay 0.005、勾配ノルム上限1、最大120 epoch。各seedで検証化合物のmacro Recall@100が最初に最大になったepochを採用し、24 epoch更新がなければ停止する。順位の同点はカタログID昇順とした。

各条件の2 seedの内積を等重み平均した成績を同じfoldの検証データで測り、上位2条件を採用する。同点の場合は表の先頭の条件を優先する。選択には別foldの検証値を用いない。この段階の検証値は条件選択にも用いているため、最終精度の推定には使えない。

各塔で選んだ4個の128次元単位ベクトルを同じ順に連結し、2で割る。最終内積は4個のコサイン類似度の算術平均と一致する。温度は学習時にだけ用いる。このモジュールはテストラベルを採点しない。

## 実行と出力

2026年12月16日の実行はジョブ674259、出力先は `runs/dual_inductive_20261216/`。再実行は既存の [双方向実験](rna_to_compound/bidirectional.md) 用GPU環境と `runs/bidirectional_20261215/` の `protocol.json`、`splits.json`、`public{1..5}.npz` が必要。これらのNPZは凍結したSMRTnetの入力特徴を含む。既存モデルのテストスコアは使わない。入力データ、公開分割、固定特徴のハッシュと保存済み分割IDを照合する。

```bash
out="runs/dual_inductive_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$out/logs"
qsub -terse -cwd -j y -pe OpenMP 2 -o "$out/logs" -q fsmall -N dual_ind \
  -l mem_req=4g,h_vmem=16g,h_rt=00:10:00,gpu=1 -t 1-5 -tc 3 \
  scripts/hpc/run_dual_inductive.sh --root "$out"
OMP_NUM_THREADS=1 .venv-local/bin/python -m pytest -q tests/test_dual_inductive.py
```

- `fold{f}/protocol.json` に選択手順、分割、設定、ハッシュ、同じディレクトリ内の条件ごとのJSONに学習履歴を記録する。`fold{f}.json` に採用条件、検証値と最終ファイルのハッシュを保存する。
- `fold{f}.pt` は採用した二塔の重みと構成を含む。元のSMRTnet本体は含まない。新しいサンプルを使う場合、対応するfoldのSMRTnet固定特徴も必要である。
- `fold{f}.npz` の `compound` は341×512、`rna` は6,129×512のfloat32行列。いずれも [catalogue()](../retrieval/retrieval_validation_audit.py#L50) の昇順IDに対応する。片方の出力をキャッシュしてから、もう片方を別にエンコードできる。

次は既存のカタログ内の1件ずつを、別々にCPUでエンコードする例。候補を増やす場合も同じ入力形式を使う。

```python
import numpy as np
import torch
from retrieval.dual_inductive import (
    DEFAULT, OUTPUT, Ensemble, catalogue, chemical_inputs, rna_inputs, views,
)

items = catalogue()
model = Ensemble.load(OUTPUT / "fold1.pt")
with np.load(DEFAULT / "public1.npz") as z:
    sm = torch.from_numpy(z["compound"][:1])
    sr = torch.from_numpy(z["rna"][:1])
with torch.inference_mode():
    c = model.encode_compound(views(chemical_inputs(items["compounds"][:1]), sm))
    r = model.encode_rna(views(rna_inputs(items["rnas"][:1]), sr))
    score = (c @ r.T).item()
```
