# 検索の使い方

## ブラウザ

Box からダウンロードした `search.html` を開き、方向と fold を選びます。ID・SMILES・配列で登録済みの項目を絞れます。例として fold 1 の C3 を選ぶと、RiboPrint の1位は R5568、既知陽性は2位と5位です。ラベル0と未測定は区別して表示します。

## コマンド

Python 3.10 と NumPy 1.26.4 で確認しました。[化合物](../data/benchmarks/search_validation/compound_catalog.tsv) と [RNA](../data/benchmarks/search_validation/rna_catalog.tsv) の ID は0始まりです。整数または `compound_000003`、`rna_005568` の形式で指定します。

```sh
python -m retrieval.search --compound 3 5 --model riboprint --fold 1 -k 100 > hits.csv
python -m retrieval.search --rna 5568 --model smrtnet -k 5
python -m retrieval.search --rna 5568 --model ribograph --all-compounds -k 10
```

- 既定は fold 1、RiboPrint、上位5件。化合物からは全 RNA、RNA からはその fold のテスト化合物を検索します。SMRTnet はテストペアの保存済みスコアを使います。
- 3つの bi-encoder は全341化合物を入力でき、逆方向も `--all-compounds` で341件を対象にできます。訓練例を含むため、公開評価と候補が異なります。
- CSV には順位、ID、スコア、候補の SMILES または配列・構造を出力します。スコアは内積または SMRTnet のロジットで、同点時は ID 昇順です。値の尺度は手法ごとに異なります。

## 新しい SMILES・RNA

RiboAnchor は同梱の重みで入力を符号化できます。RNA は31塩基（A/U/G/C）と同じ長さの二次構造（`.`、`(`、`)`）を渡します。

```sh
python -m pip install -r environments/search-encoder.txt
python -m retrieval.search --smiles 'CCO' -k 3
python -m retrieval.search --sequence UGCCUUAGUAACGGCGAGUGAAGCGGCAAAA \
  --structure '((((......((.....)).....))))...' --all-compounds
```

## 集計の照合

`python -m retrieval.verify_search` は公開ラベルから両方向の Recall を計算し、4手法の各 fold の値を照合します。別の保存場所を使うときは検索・照合の両方に `--assets PATH` を指定します。[原表と評価条件](../results/README.md)
