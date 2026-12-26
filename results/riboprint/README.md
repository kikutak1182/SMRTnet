# RiboPrint

SMRTnet の交差注意前の4特徴を固定し、RNA に配列・構造の k-mer、化合物に Morgan と Feature Morgan の計数指紋を足します。独立した2つのエンコーダを多正例の対照学習で訓練し、2 seed の出力を連結して内積で検索します。

## 入力を変えた比較

| 同じネットワークでの入力 | 化合物→RNA R@100 | RNA→化合物 R@5 |
| --- | ---: | ---: |
| 固定4特徴のみ | 34.67% | 48.81% |
| 4特徴＋k-mer | 55.79% | 63.70% |
| 4特徴＋Morgan 2種 | 43.55% | 52.26% |
| k-mer＋Morgan 2種 | 62.57% | 65.07% |
| 4特徴＋k-mer＋Morgan 2種 | **62.67%** | **70.53%** |

固定4特徴のみの条件から両方向とも全5分割で改善しました。k-mer と指紋を使った条件に固定特徴を加えた効果は順方向で +0.10、逆方向で +5.47 ポイントです。[6条件の集計](ablation.csv) · [分割別](ablation_folds.csv)

## 手法間の違い

[3手法の分割別結果](folds.csv) と [クエリ集計](query_summary.csv) は既知陽性3,843ペアに基づきます。RiboPrint の上位100件から外れた2,594ペアのうち、409ペアは RiboGraph または RiboAnchor の上位100件に入りました。[ペア別の回収数](recovery.csv) はクエリ平均の Recall とは集計単位が異なります。

原表は `runs/smrtnet4_20261224/` と同 `comparison/` の集計です。[学習コード](../../retrieval/dual_inductive.py) の `masked` 単独（256次元）を使い、保存時の倍率を維持しています。`inductive` は2条件を合わせた512次元です。[検索の高速化実験](../riboprint_prefilter/README.md)
