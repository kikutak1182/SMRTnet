# 検索の動作検証用RNA

- `rna_smoke.tsv`: 2件。配布モデルのverificationと同じRNA入力。
- `rna_catalog.tsv`: 6,129件。全件の登録・検索・保存・再ロードの検証用。

列は `rna_id`, `sequence`, `structure`。元データはそれぞれ
`retrieval/embeddings_smoke_epoch20/rna_metadata.tsv` と
`retrieval/embeddings_epoch20/rna_metadata.tsv`。ID・配列・構造は変更せず、列名だけ変更した。
全件でID一意、RNAがAUCGの31文字、構造が.()の31文字であることを確認済み。

RNAの同一性は配列と構造の組で定義する。全体の配列単独では4,838種類なので、
配列だけで重複削除しない。構造は元データの31塩基窓を保持し、括弧の釣り合いを
補正したり、31塩基だけで折り直したりしない。

このカタログは学習に用いたデータ由来で、独立な汎化性能評価用データではない。
検索精度には別途化合物SMILESと正解RNA IDが必要。projectionの学習と同じ
`compound_disjoint_split`（seed=42、train=0.8、validation=0.1、残りtest）を使い、
調整はvalidation、最終評価はtestの化合物queryで行う。既存のCV1 backboneについては
別途学習データとの重複確認が必要で、この分割だけではモデル全体に未見とは言えない。
未測定の化合物・RNAの組を既知の陰性と扱わない。

## 化合物と正解ラベル

- `compound_smoke.tsv`: 2件。配布モデルverificationのSMILESと同じ。動作確認用。
- `compound_catalog.tsv`: 全341件。学習用の273件も含むので、そのまま精度評価用にはしない。
- `compound_validation.tsv`: 34件。検索設定の調整・開発時の評価用。
- `compound_test.tsv`: 34件。設定を固定した後の最終評価用。
- `labels_validation.tsv`: 2,268組（陽性756組）。
- `labels_test.tsv`: 1,575組（陽性525組）。

化合物ファイルは `compound_id`, `smiles` の2列。
ラベルファイルは `compound_id`, `rna_id`, `label` の3列（1=元データで陽性、0=元データで陰性）。
RNA IDは同じディレクトリの `rna_catalog.tsv` と一致する。
元の `data/SMRTnet_data.txt` を既存の `compound_disjoint_split` で分割し、
既存metadataのIDに照合して出力。SMILESを変更せず、全341件でRDKit読み込みを確認した。

検証用2件のRNAだけをindexに登録した場合、その2件が化合物の正解RNAであるとは限らない。
精度評価には全6,129件のRNAカタログと、対応するsplitの化合物・ラベルを使用する。
1つの化合物に複数の陽性RNAがあるので、全陽性の集合を正解として評価する。
既知0/1ペアだけを候補にする評価と、全RNAから既知陽性を検索する評価は区別する。

確認時点の別リポジトリの `rna-evaluate` は `--ground-truth` を1 queryにつき1 RNA IDとして読む。
このラベルTSVを直接渡す形式には対応していない。検索側で複数正解に対応させるか、
検索結果に対して化合物ごとの正解集合を用いて別途評価する必要がある。
正解を任意の1件に間引くと、他の正解RNAを取得しても評価に反映できない。
