# 手法と評価条件

[SMRTnet](../baselines/SMRTnet/README.md) は各ペアの特徴を交差注意で組み合わせ、分類器でスコアを求めます。検索版では公開重みによるテストペアの保存値を使います。以下の3手法は RNA と化合物を別々にベクトル化し、内積で候補を順位付けします。

## 手法名と実験ID

| 手法 | 旧名称 | 保存済みの実験ID・データ |
| --- | --- | --- |
| **RiboGraph** | Model C | 学習条件は `C`、集計では `model_c` や `Proposed_local_C`。12月の比較で使った200 epoch・3 seedのアンサンブルは `c200`。 |
| **RiboAnchor** | `compact320` | [12月18日の比較](../results/dual_encoder_20261218/README.md) の主モデル。集計の `method` は `compact320`、保存ベクトルは `compact320_compound` と `compact320_rna`。 |
| **RiboPrint** | 4特徴＋k-mer＋Morgan 2種 | [直接入力型のbi-encoder](../experiments/dual_inductive.md)の `masked` 単独。seed 42・43の内積平均を使用。 |

実験時のCSV・JSON、チェックポイント、コマンドの引数には、照合や再実行に使うIDを残しています。`inductive` は検証で選んだ上位2条件を合わせたモデルです。`fusion` はRiboAnchorと別のbi-encoderの出力を重み付きで連結した追加比較です。

## RiboPrint

SMRTnetの交差注意の前に取り出した4特徴を固定し、RNA側には配列と配列・構造の組のk-mer計数、化合物側には通常のMorganとFeature Morganの計数指紋を加えます。学習時のRNA候補はそのfoldの訓練陽性に含まれるものに限ります。公開5分割の化合物→RNAでは全6,129件に対するRecall@100が62.67%、逆方向では各foldのテスト化合物に対するRecall@5が70.53%でした。[入力別の比較と3手法の集計](../results/riboprint/README.md)

## RiboGraph

RNAの31塩基配列と同じ長さのdot-bracket二次構造、化合物のSMILESを入力します。RNA側は固定したSMRTnet特徴と局所構造のR-GCN表現を残差融合し、化合物側は固定特徴を独立に投影します。各seedの出力はL2正規化した128次元ベクトルです。

### 分割と重み選択

- 公開の化合物非重複5-fold分割を使用。foldごとに対応するSMRTnet重みを使用し、RiboGraphではseed 42、43、44で学習しました。RNA候補カタログはfoldをまたいで共有します。
- 修論の主比較のチェックポイントは検証セットの化合物→RNA Recall@100で選び、最大200 epoch、patience 20、同点時は先のepochです。局所構造アブレーションは200 epochの範囲で検証最良を選びました。[修論のアブレーション表](../results/ablation/summary.csv) では、RiboGraphを条件B、局所構造分岐を除いたモデルを条件Aと表記しています。
- スコアの評価にはカタログ内の既知陽性を用います。候補には未測定ペアも含まれるので、Precision@Kは既知陽性に対する値です。

化合物→RNAのRecall@100は、[修論の早期停止版](../results/compound_to_rna/summary.csv) で48.99%、200 epochの範囲で重みを選んでseed別の指標を平均した場合は51.47%です。[12月の比較](../results/dual_encoder_20261218/README.md) では同じ200 epoch版の3 seedの内積を先に平均してから順位を求め、54.38%でした。

## RiboAnchor

各訓練化合物を基準に、化合物側では構造指紋と物性、RNA側では対応する訓練陽性RNAとの配列・二次構造のk-mer類似度などを使います。各foldの検証Recall@100で選んだ3条件の各3 seedを連結し、訓練陽性RNAから求めた共通の基底で両側を320次元に射影します。追加の正規化をせずに内積で順位を求めます。[学習と射影の詳細](../experiments/dual_retrieval.md)

## 指標と集計

Recall@Kは既知陽性のうち上位K件に現れた割合、Precision@Kは上位K件に占める既知陽性の割合、HitRate@Kは1件以上の既知陽性が現れたクエリの割合です。MRR@Kでは最上位の既知陽性の順位の逆数を使い、上位K件に現れない場合は0とします。

修論の集計順はクエリ平均、fold内のseed平均、foldの等重み平均です。12月の比較ではアンサンブルの順位からクエリごとの指標を計算し、fold内で平均してから5 foldを等重みで平均します。逆方向評価は各foldでテスト化合物を候補としたRNAクエリ評価です。外部データでは親RNA–化合物ペアを評価単位とし、AUROCとAverage Precisionを用います。

ANN-Recall@Kは厳密検索の上位K件に対する近似検索のID一致率です。実RNAカタログの実験では索引精度と計測時間を記録します。既知の結合ラベルがある比較の結果は [results/](../results/) の対応する課題に記載しています。
