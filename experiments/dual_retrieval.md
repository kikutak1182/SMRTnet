# RiboAnchorの学習・出力とRiboGraphとの比較

2026年12月16日〜18日。主モデル **RiboAnchor** は、SMILESと31塩基のRNA断片を別々に320次元へ写す。検索スコアは両者の内積1回で決まる。RNAを先に登録すれば、検索時に必要なのは化合物側の重みとFAISS索引だけである。学習では訓練由来の参照例を両塔に持たせ、多正例の対照損失で両塔の重みを更新する。

保存済みの実験では、RiboAnchorのIDは `compact320`、比較対象のRiboGraphのIDは `c200`。再実行やファイルの照合にはこれらのIDを使う。[手法名と実験ID](../docs/evaluation.md#手法名と実験id) ・ [比較結果](../results/dual_encoder_20261218/README.md)

掲載用の図と[手法名付き比較表](../results/dual_encoder_20261218/comparison.csv)は、リポジトリ直下で `python -m retrieval.plot_dual --table` を実行すると、保存済みの集計から再生成できる。表の `display_name` が掲載名、`method` が実験IDで、各指標は集計原本と同じく0〜1の値を収録する。

## 比較条件

[カタログ作成処理](../retrieval/retrieval_validation_audit.py) が `data/SMRTnet_data.txt` から341種類のSMILESと6,129種類のRNA入力（配列・二次構造の組）を辞書順に登録する。IDは0始まり。化合物を `dataset_cv_best/smi_{train,valid,test}{1..5}.txt` の公開分割に従って割り当てる。各foldの訓練・検証・テスト間でSMILESの重複がないことを確認する。

| fold | 訓練化合物 | 検証化合物 | テスト化合物 |
| --- | ---: | ---: | ---: |
| 1 | 237 | 55 | 49 |
| 2 | 255 | 46 | 40 |
| 3 | 267 | 32 | 42 |
| 4 | 257 | 40 | 44 |
| 5 | 275 | 34 | 32 |

選択指標は化合物から全6,129 RNAを検索したときの検証macro Recall@100。各化合物について上位100件に入った既知陽性数を全既知陽性数で割り、化合物間で平均する。同点のスコアはRNA IDの昇順で処理する。各seedでは検証値が最大になった最初の重みを採用し、条件の選択も各fold内で行う。

| 系統 | 条件と集約 | 新規学習数 |
| --- | --- | ---: |
| [既存モデルの再出力](../retrieval/dual_control.py) | `c200` はRiboGraphの200 epoch実験で選択済みの重み。`concat` は投影前にRNA特徴を連結する既存モデル。各3 seedの128次元単位ベクトルを連結し、√3で割る。各seedの検証値を保存記録と照合する | 0 |
| [固定参照例を持たない二塔](dual_inductive.md) | `mixed`、`masked`、`raw`、`joint` の4条件。seed 42、43の平均スコアで検証上位2条件を選び、計4本を512次元に連結したものが `inductive` | 40 |
| [参照例を持つ二塔](../retrieval/dual_landmark_cv.py) | 基本6条件、seed 42、43、44、5 fold | 90 |
| [追加条件](../retrieval/dual_refine.py) | 文脈特徴と順位損失を変えた5条件、同じ3 seedと5 fold | 75 |

新規学習は計205件。各条件の比較には、同じ分割と候補集合を用いる。計算予算、パラメータ数、入力特徴、探索した条件数はモデル間で異なる。RiboGraphは3 seedのスコアを平均してから順位を取る。

## 訓練由来の参照例と対照学習

各訓練化合物を1つの基準にする。化合物側にはそのSMILES、RNA側には対応する訓練陽性RNAの集合を同じ順序で保存する。新規入力は自分の側の固定参照例とだけ比較する。各塔は類似度の分布を小さなニューラルネットに入力して、基準ごとの出力と、条件に応じて入力全体の要約を作る。[基本実装](../retrieval/dual_landmarks.py) と [参照例の特徴をキャッシュする実装](../retrieval/dual_fast.py) がある。

* 化合物は [4種類の計数指紋](../retrieval/multiview_compound.py)（Morgan、特徴クラス版Morgan、原子対、パス）によるTanimoto類似度と、物性9項目の尺度を固定した距離に基づく類似度を使う。化合物塔は参照例間の相対的な近さから各基準への重みを学ぶ。
* RNAには [6種類の特徴](../retrieval/multiview_rna.py) を使う。位置付きの配列と配列・構造の組（ともに1、2-mer）、位置を問わない配列（5、8-mer）、配列・構造の組（3、5-mer）、構造（5、9-mer）、中央を強調した配列・構造の組（2、4-mer）である。各基準の集合内で類似度の最大値と8乗和の対数変換を取り、計12チャネルを作る。使用するチャネルは条件によって異なる。

学習中は訓練化合物を無作為に5群へ分け、1ステップにつき1群を仮の未知化合物として扱う。**その群の基準を両塔から同時に取り除く**。5ステップごとに群を作り直す。RNA候補はその群の全陽性と、下表の候補集合から各RNAを独立に確率18%（基本）または24%（追加）で抽出したものの和集合。検証と推論では訓練化合物の基準をすべて復元する。

各正例と同じクエリの非陽性候補を対比するInfoNCEを使い、ほかの既知陽性は分母から外す。正例間で平均してから、正例のあるクエリ間で平均する。逆方向の比率を `r` とすると、対照損失は `(1-r) × 順方向 + r × 逆方向`。逆方向の候補はそのステップの仮の未知化合物に限る。学習用の内積スケールは学習可能で、最終検索では使わない。

### 基本6条件

AdamW、学習率0.014、weight decay 0.003、勾配ノルム上限5、200ステップ、10ステップごとに検証する。下表で「訓練陽性」は訓練化合物のいずれかに陽性を持つRNAを指す。

| 条件 | RNA特徴と全体要約 | ヘッド数 | 逆方向比率 | 抽出元 |
| --- | --- | ---: | ---: | --- |
| `position` | 位置付き特徴のみ、要約あり | 1 | 0 | 全RNA |
| `local` | 位置付き特徴と部分一致、要約なし | 1 | 0 | 全RNA |
| `context` | 位置付き特徴と部分一致、要約あり | 1 | 0 | 全RNA |
| `broad` | 同上 | 2 | 0 | 全RNA |
| `symmetric` | 同上 | 2 | 0.35 | 全RNA |
| `train_catalogue` | 同上 | 1 | 0 | 訓練陽性 |

### 追加5条件

両塔を2ヘッドにし、各塔に12次元の全体要約を加える。RNA側は12チャネルすべてと、それらから得た近さの指標を使う。AdamW、学習率0.012から0.001までコサイン減衰、weight decay 0.01、勾配ノルム上限5、300ステップ、15ステップごとに検証する。

| 条件 | 位置付き配列・構造の類似度の指数 | 順位損失比率 | 対照損失内の逆方向比率 | 抽出元 |
| --- | ---: | ---: | ---: | --- |
| `nce` | 48 | 0 | 0 | 全RNA |
| `boundary` | 48 | 0.6 | 0 | 全RNA |
| `soft` | 8 | 0.6 | 0 | 全RNA |
| `paired` | 48 | 0.4 | 0.2 | 全RNA |
| `strict` | 48 | 0.6 | 0 | 訓練陽性 |

順位損失の比率を `b` とすると、全損失は `(1-b) × 対照損失 + b × 順位損失`。順位損失は、抽出後の非陽性スコアの18〜30位の平均を境界として、各正例に `softplus(境界 − 正例スコア + 0.5)` を課す。24位付近を選んだのは背景を24%抽出するためである。他のクエリの正例も必ず候補に入り、クエリごとの正例数も違うので、全候補の100位との対応は概算にとどまる。

## 選択・圧縮と索引化

1. [出力処理](../retrieval/dual_pack.py) で入力のハッシュ、重み、学習履歴を確認する。基本・追加の計11条件は、各塔で3 seedの出力を連結して√3で割る。検証Recall@100の高い順に3条件を選ぶ。同値なら条件名の昇順を優先する。今回の5 foldでは順序に違いがあり、いずれも `boundary`、`soft`、`strict` が選ばれた。
2. 各条件のRNAベクトルから訓練陽性RNAの平均を引く。訓練化合物と訓練陽性RNAの全組み合わせで内積の二乗平均平方根を計算し、その平方根で両塔のベクトルを割る。さらに各塔で3条件分を連結して√3で割ったものが `top3`。RNAの中心化は順方向で各クエリのスコアを一律にずらすが、逆方向の順位には影響し得る。
3. `top3` の訓練陽性RNA行列から `randomized_svd`（320成分、反復4、過剰抽出32、乱数42）で基底を得る。両塔を同じ基底に射影し、RiboAnchorを作る。先頭128・256成分を使う比較も用意する。圧縮で順位が変わり得る。
4. 補助比較 `fusion` は、圧縮直後のRiboAnchorにRiboGraph、`concat`、`inductive` のいずれかを15%、30%、50%のいずれかで加える。両者を手順2と同じ統計で再調整し、重みの平方根を各塔に掛けて連結する。9通りから同じfoldの検証値で選び、主モデルとは別に保存する。
5. [独立エンコーダ](../retrieval/dual_portable.py) に中心化・スケール調整・射影を組み込み、CPUで全入力から再計算する。圧縮直後のベクトルと絶対許容差0.0002、相対許容差0.0001で照合する。主モデルとその短縮版にはCPUの再計算値を使う。全RNAを [FAISS IndexFlatIP](../retrieval/dual_index.py) に登録する。検索はfloat32の厳密な全件内積で、スコア同点はID昇順に揃える。

## 再現手順

リポジトリ直下からSGEに投入する。[RiboGraphの環境](../environments/README.md) の `.venv-local` と、隣接する `../rna-retrieval/.model-runtime/` を使う。実行時はPython 3.10.20、PyTorch 2.4.0+cu118、NumPy 1.26.4、SciPy 1.10.1、scikit-learn 1.2.2、RDKit 2022.03.5、faiss-cpu 1.9.0。次の既存成果物が必要で、Gitの取得だけでは揃わない。

* [双方向実験](rna_to_compound/bidirectional.md) の `runs/bidirectional_20261215/` にある `protocol.json`、`splits.json`、`graphs.pt`、`public{1..5}.npz`。公開分割の固定特徴とグラフを比較用に使う。
* `retrieval/runs/local_cv200_20261025/` の `protocol.json`、`report/selection_frozen.json`、各 `fold*/C_seed*/` の `completed.json` と `best.pt`。
* `retrieval/runs/rna_fusion_cv_20261120/` の `protocol.json` と各 `fold*/seed*/` の `summary.json`、`best.pt`。必要な入力のハッシュは比較用出力の `fold*.json` に記録される。

次のBash例は再実行用の空ディレクトリを作り、各配列ジョブが終了してから次に進む。`--base` 以下の4ディレクトリ名は `dual_pack.py` の読み込み規則に合わせてある。各ジョブは1タスク2 CPUスロット、最大3タスク同時実行、GPUジョブは1タスク1 GPU。既存実行の出力全体は約2.8 GiB。GPUの違いや浮動小数点の丸めで選択順位が変わる可能性がある。

```bash
set -euo pipefail
mkdir -p runs
base=$(mktemp -d "$PWD/runs/dual_replay.XXXXXXXX")
echo "$base"
control="$base/dual_control_20261216"
inductive="$base/dual_inductive_20261216"
landmarks="$base/dual_landmarks_20261216"
refine="$base/dual_refine_20261216"
final="$base/dual_final_20261218"
mkdir -p "$control/logs" "$inductive/logs" "$landmarks/logs" "$refine/logs" "$final/logs"
common=(-terse -sync y -cwd -pe OpenMP 2 -j y -t 1-5 -tc 3)
libs="$PWD/../rna-retrieval/.model-runtime/system-libs"

qsub "${common[@]}" -o "$control/logs" -q tsmall -N dual_ctrl \
  -l mem_req=4g,h_vmem=12g,h_rt=00:10:00 \
  -v PYTHONDONTWRITEBYTECODE=1,OMP_NUM_THREADS=2,OPENBLAS_NUM_THREADS=1,MKL_NUM_THREADS=2,PYTHONUTF8=1,LD_LIBRARY_PATH="$libs" \
  -b y "$PWD/.venv-local/bin/python" -u -m retrieval.dual_control --root "$control"

qsub "${common[@]}" -o "$inductive/logs" -q fsmall -N dual_ind \
  -l mem_req=4g,h_vmem=16g,h_rt=00:10:00,gpu=1 \
  scripts/hpc/run_dual_inductive.sh --root "$inductive"

qsub "${common[@]}" -o "$landmarks/logs" -q fsmall -N dual_land \
  -l mem_req=4g,h_vmem=16g,h_rt=00:15:00,gpu=1 \
  scripts/hpc/run_dual_landmarks.sh train --root "$landmarks"

qsub "${common[@]}" -o "$refine/logs" -q fsmall -N dual_ref \
  -l mem_req=4g,h_vmem=16g,h_rt=00:15:00,gpu=1 \
  scripts/hpc/run_dual_refine.sh --root "$refine"

qsub "${common[@]}" -o "$final/logs" -q tsmall -N dual_pack \
  -l mem_req=4g,h_vmem=16g,h_rt=00:15:00 \
  scripts/hpc/run_dual_final.sh pack --base "$base" --root "$final"
```

元の実行では `base` は `runs/`。比較用出力は674258、`inductive` は674259、基本6条件は674260、追加5条件は676152、索引出力は676154。追加条件は12月18日に実行し、入力先の命名を12月16日の実験に合わせた。NVIDIA RTX A6000で記録された1 foldの処理時間は基本6条件が約30〜32秒、追加5条件が約38〜41秒。これは各学習モジュール内の経過時間で、キューの待ち時間を含まない。

各 `$final/fold{1..5}/` の `selection.json` には選択結果、検証値、ハッシュとCPU再計算の最大絶対誤差がある。`vectors.npz` は主モデルと `top3`、`fusion` の比較用ベクトルを含む。主モデルは `chem.pt`、`rna.pt`、`index/` に分けて保存する。化合物からの検索例は次のとおり。出力のRNA IDを配列へ戻すには同じ辞書順のカタログが必要になる。

```bash
LD_LIBRARY_PATH="$PWD/../rna-retrieval/.model-runtime/system-libs" \
  .venv-local/bin/python -m retrieval.dual_portable "$final/fold1" --smiles CCO -k 5
```

## 情報の混入と比較上の限界

* 参照例の構築と射影の推定に使うのは当該foldの訓練データ。モデル選択には検証正解を使う。元データの読込時には全行を扱い、テスト入力も出力用に符号化する。テスト正解を損失、参照例、射影、選択の計算には使わない。
* 推論時に相手側の生入力や正解表を渡す必要はない。一方、保存したRNAの集合と基準の対応に訓練時の陽性関係が残る。訓練例の保持と、エンコード時に参照例を比較するコストがある。訓練RNAに非常に近い入力や同じRNAに対しては、その関係を利用できる。
* 背景にはラベル0と未測定の両方を含む。全候補が元データのどこかに陽性を持つため、訓練陽性のないRNAを特定できれば、保留側に陽性があることを推測できる。`strict` と `train_catalogue` は学習時の背景を限定する。検証・検索は全候補で行い、主モデルには全候補から背景を抽出した条件も入る。
* [前回の監査](../docs/multiview_20261216_audit.md) が指摘した、類似RNAや化学的に同一の化合物の重複、別foldの検証とテストの重なり、公開テストの過去の参照は残る。検証集合を複数の選択に使っており、検証値に選択バイアスがある。今回の比較は公開カタログに限られ、新しいRNAファミリー、候補の選び方が異なる環境、未使用の外部データでの性能は確定しない。

## テスト集計と速度測定

上の再現例で5 fold分の出力が完成したら、同じシェルから次を実行する。`freeze` が選択結果とファイルのハッシュを記録する。`score` はそれらを照合し、全候補内積の順位を求め、FAISSで検索を計測する。今回の集計ジョブは676156。[固定した内容](../results/dual_encoder_20261218/protocol.json) と [結果](../results/dual_encoder_20261218/README.md) を保存した。日時・ジョブ番号と実行時間は再実行のたびに変わる。

```bash
for stage in freeze score
do
  qsub -terse -sync y -cwd -pe OpenMP 2 -j y -o "$final/logs" -q tsmall \
    -N dual_eval -l mem_req=4g,h_vmem=16g,h_rt=00:15:00 \
    scripts/hpc/run_dual_final.sh report "$stage" --base "$base" --root "$final"
done
```

既存の学習済みモデルはこの作業環境の `runs/dual_final_20261218/fold1` 〜 `fold5` にある。下のPython例では公開ラベルや対となる入力を読み込まずに、手元のRNAを登録する。RNAには31塩基の大文字AUCGと同じ長さのドットブラケットを与える。複数件を登録する際のIDは0始まりの入力順。学習済みの化合物側とRNA側は必ず同じfoldの組を使う。

```python
from pathlib import Path
import torch
from retrieval.dual_index import IPIndex
from retrieval.dual_portable import Encoder

torch.set_num_threads(1)
fold = Path("runs/dual_final_20261218/fold1")
rna = Encoder(fold / "rna.pt")
records = [("AUGC" * 7 + "AUG", "." * 31), ("GCAU" * 7 + "GCA", "." * 31)]
index = IPIndex(rna(records), backend="faiss")
chem = Encoder(fold / "chem.pt")
scores, ids = index.search(chem(["CCO"]), k=2)
```

## 補助モデルの検索と独立検算

主比較と補助比較の精度を集計した後に、`fusion`、`inductive`、`c200` の3条件にも実用の検索用索引を作成した。ジョブ676159で学習・条件選択をやり直さずに、固定したRNAベクトルと、生のSMILESから再計算した単発クエリを照合した。`fusion` の係数は、同じ訓練集合と保存済みの組み合わせから復元した。化合物側は [検索処理](../retrieval/dual_search.py) が2本の出力に係数を掛けて連結し、そのベクトルで1回だけ検索する。

補助条件の実行には公開重み `results/SMRTnet_model/SMRTnet_cv{1..5}.pth`、既存の配布バンドル `model_distribution/rna_compound_model_epoch20_v1_r2` と隣接する `rna-retrieval` のランタイムも必要。既存の [推論処理](../retrieval/local_inference.py) で元バンドルの検証後、同じfoldの配布重みに切り替える。[独立検算](../retrieval/dual_verify.py) は元のTSVとテスト用SMILESリストに戻り、NumPyの行列・ベクトル積とPythonの安定ソートを使って主比較とRiboGraphの陽性回収数を1件ずつ照合する。

```bash
search="$base/dual_search_20261218"
mkdir -p "$search/logs"
qsub "${common[@]}" -o "$search/logs" -q tsmall -N dual_search \
  -l mem_req=5g,h_vmem=16g,h_rt=00:15:00 \
  scripts/hpc/run_dual_search.sh --base "$base" --final "$final" --root "$search"

export LD_LIBRARY_PATH="$libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$PWD:$PWD/../rna-retrieval/src"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv-local/bin/python -m retrieval.dual_verify --base "$base" --final "$final" --search "$search"
.venv-local/bin/python -m retrieval.dual_search --fold 1 --base "$base" --final "$final" \
  --root "$search" --method fusion --smiles CCO -k 5
.venv-local/bin/python -m retrieval.plot_dual "$final/checked"
```

この環境の保存済みモデルを使う場合、`--base`、`--final`、`--root` を省略できる。検索用の3条件は `runs/dual_search_20261218/fold{1..5}/` にある。結果の `raw.csv` は追加3条件の各foldのCSVを結合したもの。主比較の単発検索記録は元の `benchmark.csv` にある。図の再生成はMatplotlib 3.10.8とNoto Sans CJK JPを使用した。
