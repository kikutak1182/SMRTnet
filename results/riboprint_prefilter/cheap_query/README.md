# SMILES からの検索で重い化合物特徴を省く

RiboPrint の RNA 側をそのまま使い、化合物の MoLFormer・GAT 特徴を Morgan 指紋から線形予測する。公開 5 分割で、この近似だけで検索すると化合物→RNA の Recall@100 は **63.56%**。元の RiboPrint は 62.67% だった。上位集合は変わり、元の上位の既知陽性 1,249 件のうち 39 件が外れ、別の 43 件が入った。上位 100 件を完全に再現したい用途には適さない。

## 1 回の検索で何を省けるか

- **軽量版で直接返す** 場合、SMILES から Morgan 2 種を計算するだけで化合物塔を実行できる。
- **経路を選ぶ** 場合、訓練化合物との最大コサイン類似度が高ければ軽量版、低ければ通常版を 1 回だけ使う。閾値は各 fold の検証化合物に対する同じ類似度の中央値とした。207 件中 103 件で重い特徴計算を省き、元の上位の既知陽性 15 件が外れ、13 件が入った。
- **上位 200 件を残して通常版で再採点する** 場合、再採点する候補数を 96.74% 削減できる。ただし通常版の化合物特徴は全クエリで必要になり、さらに最初の内積計算も増える。今回の固定 RNA カタログでの速度改善は期待しにくい。再採点件数自体に制約がある場合の参考値とした。

## 元の RiboPrint との相性

全 6,129 RNA を候補にした 207 化合物。上位一致率は元の 20,700 件のうち共通する ID の割合。「外れ／追加」は最終上位の既知陽性の入れ替わり。Recall は各クエリで算出し、各 fold の平均を等重みで平均した。既知陽性ペア総数は 3,843 件。公開データを用いた探索で、独立した外部検証は行っていない。

| 化合物側の処理 | Recall@100 | 上位一致率 | 外れ／追加 |
|---|---:|---:|---:|
| RiboPrint | 62.67% | 100% | 0／0 |
| 固定特徴をゼロに置換 | 57.76% | 62.83% | 225／97 |
| 訓練時の平均特徴を代入 | 58.12% | 65.73% | 224／77 |
| 指紋と k-mer のみで別途学習した raw | 62.57% | 57.60% | 182／152 |
| 線形予測を組み込んだ軽量版 | 63.56% | 89.65% | 39／43 |
| 軽量版と raw の内積を等重み平均 | 64.13% | 76.14% | 84／104 |
| 類似度で経路を選択 | 62.75% | 97.02% | 15／13 |
| 軽量版の上位 200 件を通常版で再採点 | 62.99% | 98.75% | 0／4 |

**陽性保持率の分母に注意。** 上位 200 件で再採点すると元の上位の既知陽性 1,249 件すべてが残った。一方で、既知陽性全体では 1,577 / 3,843 件（41.04%）だけが第 1 段階を通り、15 化合物では 1 件も通らなかった。上位 100 件の集合が完全に同じだったのは 161 / 207 化合物。検証で元の上位の陽性をすべて残せる最小件数を fold 別に使う条件（155、197、152、516、172 件）では、96.05% 削減、元の上位陽性の脱落 0 件だった。検証の全陽性を残せる件数にすると削減は 1.70%、テストでの脱落は 4 件だった。

逆方向は RNA に通常版の特徴を使用し、候補化合物側に軽量版を使う。軽量版の Recall@5 は 68.15%、元は 70.53%。上位 15 件を通常版で再採点すると候補 63.54% 削減、元の上位陽性 2,704 件すべてを維持し、既知陽性全体の 90.09% を通した。テスト化合物が 32〜49 件と少なく、化合物を事前に符号化済みならこの処理を加える理由は小さい。逆方向の時間は測定していない。

[全条件集計](summary.csv) ・ [分割別](folds.csv)。`direct` は各方式の最終上位 K 件を `kept` に記録し、`topN`・`val_hits`・`val_all` は再採点する候補を記録した。`exit` は近似で終了すれば K 件、通常版を使う場合は全件を記録した。これらの `reduction` は最初の全候補への採点コストや実測の高速化率を表さない。再採点は保存済み全候補スコアから選別を再現し、同点は ID 昇順。逆方向の検証結果に基づく候補数は候補全体に対する割合を切り上げた。

## 近似の作り方

各 fold の訓練化合物だけで、平方根変換して L2 正規化した通常・Feature Morgan の連結行列 $X$（3,072 列）から、正規化した SMRTnet 化合物特徴 $Z$（256 列）を予測する。行をサンプルとして、列平均を引いた行列を $X_c,Z_c$ とすると、リッジ回帰の係数と切片は

$$
B = X_c^\top(X_c X_c^\top+0.1 I)^{-1} Z_c,\qquad
b=\bar z-\bar xB.
$$

予測値 $\hat z=xB+b$ は再正規化しない。各 seed の最初の線形層を $h=a(xW_x+zW_z)+d$、$a=16/\sqrt{2}$ と書くと、代入により

$$
\hat h = x\,[a(W_x+B W_z)] + (d + a b W_z).
$$

角括弧内の重みと新しいバイアスを事前計算すれば、実行時の回帰計算は省ける。予測値を明示的に代入する計算との最終ベクトル成分の最大絶対差は 1.23×10⁻⁷ 以下。この等式は予測値を使った計算同士に成り立つ。実際の MoLFormer・GAT 特徴を使った結果との差には上限を与えない。関連する発想に、別の入力から欠ける特徴を推定する [Hoffman らの研究](https://openaccess.thecvf.com/content_cvpr_2016/papers/Hoffman_Learning_With_Side_CVPR_2016_paper.pdf) がある。

## 通常版の上位 100 件を残す確率を校正する

独立の校正集合がある場合、必要な候補数を [split conformal prediction](https://arxiv.org/abs/2107.07511) で決められる。通常版・軽量版・カタログを固定し、1 化合物につき通常版の上位 100 件のうち軽量版で最も低い順位を $R$ とする。校正用 $n$ 件と次の 1 件の $R$ が交換可能なら、目標確率 $p$ に対し $j=\lceil(n+1)p\rceil$ と置く。校正標本の $R$ のうち小さい方から $j$ 番目の値を $R_{(j)}$ とし、新規クエリで軽量版の上位 $R_{(j)}$ 件を通す。$j>n$ なら全候補を通す。

同点を無作為に解けば、新規の $R$ が全 $n+1$ 件中で小さい方から何番目かは一様に分布する。$j$ 番目以内になる確率は $j/(n+1)\geq p$ で、このとき $R\leq R_{(j)}$ なので通常版の上位 100 件がすべて通る。保証は校正集合と新規クエリを合わせた周辺確率であり、既知陽性全件、個々のクエリ、分布変化後の成績には適用できない。

通常版の重み選択に検証データを使ったため、上の `val_hits` 等にはこの保証を当てはめていない。別の診断として各 fold のテスト化合物をランダムに二分し、片方で件数を校正してもう片方に適用し、役割を入れ替えた。相互作用ラベルは使わない。目標 95% で平均 1,777 件（71.00% 削減）、200 / 207 クエリで通常版の上位 100 件をすべて残した。目標 90% では 186 / 207（89.86%）。校正は各 16〜25 件で、目標 99% では全 6,129 件を通した。C335 では 4,137 位まで必要だった。既存データを使った探索的な診断であり、実運用では設定固定後に新たな校正データが必要。

[校正集計](cross_summary.csv) ・ [分割別の閾値](cross_calibration.csv) ・ [各クエリの必要順位](teacher_ranks.csv)

## SMILES から上位 100 件までの時間

Intel Xeon Gold 6430、数値計算 1 スレッド。両測定とも fold ごとに先頭 2 件をウォームアップに使い、モデル読み込み、特徴回帰の当てはめと行列の合成、RNA 側の準備を除外した。各クエリで SMILES から化合物特徴を作り、内積と安定ソートまでを 1 回ずつ実行した。

| 直接検索 | 中央値 ms | 95 パーセンタイル ms | 平均 ms |
|---|---:|---:|---:|
| RiboPrint | 509.21 | 2,576.29 | 799.86 |
| 軽量版 | 2.73 | 3.46 | 2.75 |
| raw | 2.65 | 3.39 | 2.67 |
| 軽量版と raw の平均 | 3.49 | 4.29 | 3.48 |

ジョブ 683326 では 4 方式の実行順を順次入れ替えた。全方式、全件で単発の上位 100 件が各方式の一括計算と集合で一致した。軽量版の総時間は通常版の約 1/291。fold 別中央値は通常版が 81.55〜1,756.05 ms、軽量版が 2.68〜2.80 ms。GPU、複数クエリの一括処理、事前符号化した化合物の検索には外挿できない。

[直接検索の時間](times.csv) ・ [クエリ別](timing.csv) ・ [実行環境と数値誤差](checks.json)

別ジョブ 683327 では各クエリで通常版と経路選択版を実行し、先に測る方式を交互に変えた。経路選択は Morgan 計算後に 1 回行い、判定時間の中央値は 0.234 ms。判定後に選んだモデルでも同じ指紋を使う。

| 経路選択の比較 | 中央値 ms | 95 パーセンタイル ms | 平均 ms | 207 件合計 s |
|---|---:|---:|---:|---:|
| 常に通常版 | 510.39 | 2,597.09 | 801.03 | 165.81 |
| 類似度で選択 | 48.03 | 1,540.41 | 335.06 | 69.36 |

**総時間で 2.39 倍の高速化**。経路選択後の中央値は軽量版に回る割合が半分を超えるかどうかに大きく左右される。今回、軽量版に回った 103 件は通常版で実行すると平均 939.64 ms、残る 104 件は 663.75 ms だった。入力分布が変われば高速化率も変わる。上位の既知陽性数が増えた化合物が 5 件、減った化合物が 4 件で、平均 Recall の小さな上昇を精度改善の証拠とはみなさない。

[経路選択の計測結果](gate.json) ・ [化合物別の時間、閾値、上位の入れ替わり](gate_queries.csv)

## 軽量版だけを呼ぶ例

公開 fold 1 用の一度限りの準備と、単発検索を分けた例。出力は RNA ID の配列。既存の RNA 行列は 2 レシピ連結の一部なのでノルムが $1/\sqrt{2}$ だが、単一レシピ内の順序には影響しない。

```python
import numpy as np
import torch
from torch.nn.functional import normalize
from experiments.riboprint_prefilter.cheap_query import (
    catalogue, enc, load, solve_affine, fused_heads,
)

data = catalogue()
split = data["splits"][1]
models, vectors, frozen = load(1, split)
tr = split["train"]
x = normalize(enc.chemical_inputs([data["compounds"][i] for i in tr]), dim=1)
proxy = fused_heads(models["masked"], *solve_affine(x, frozen[tr]))
rna = vectors["masked"][1]

@torch.inference_mode()
def search(smiles):
    fp = normalize(enc.chemical_inputs([smiles]), dim=1)
    q = proxy.encode_compound({"both": fp}).numpy()[0]
    return np.argsort(-(rna @ q), kind="stable")[:100]
```

## 再現

[評価と直接計測](../../../experiments/riboprint_prefilter/cheap_query.py)、[経路選択の計測](../../../experiments/riboprint_prefilter/cheap_gate.py)、[上位集合の校正](../../../experiments/riboprint_prefilter/cheap_calibration.py) をプロジェクト直下から実行する。ローカル保存の `runs/dual_inductive_20261216`、`runs/bidirectional_20261215`、`runs/smrtnet4_20261224` と通常版の推論環境を参照する。同じ出力先の測定値を上書きしないよう、別の出力先を指定する例を示す。

```bash
export PYTHONPATH="$PWD:$PWD/../rna-retrieval/src"
export LD_LIBRARY_PATH="$PWD/../rna-retrieval/.model-runtime/system-libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 DGLBACKEND=pytorch
export TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES=""
out=runs/riboprint_prefilter_replay/cheap_query
.venv-local/bin/python -m experiments.riboprint_prefilter.cheap_query --live-teacher --output "$out"
.venv-local/bin/python -m experiments.riboprint_prefilter.cheap_gate --output "$out"
.venv-local/bin/python -m experiments.riboprint_prefilter.cheap_calibration --output "$out"
```

直接計測の `--live-teacher` を省くと、通常版を保存ベクトルから評価し、通常版の単発時間を測らずに精度集計を再現できる。経路選択の計測は通常版を実行する。今回の CPU ジョブは `-q tsmall -pe OpenMP 2 -l mem_req=5g,h_vmem=16g,h_rt=00:15:00` を使用した。
