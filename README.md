# RNA–Compound Retrieval

RNAと化合物を別々にベクトル化し、内積で相手候補を順位付けする研究リポジトリです。提案手法の Model C は、SMRTnet由来の特徴にRNAの局所二次構造を組み合わせます。公開SMRTnetの化合物分割に基づく比較と、FAISSを使った索引の評価を収録しています。

## 構成

| パス | 内容 |
| --- | --- |
| [proposed/](proposed/) | Bi-encoder、埋め込み出力、ベクトル検索 |
| [baselines/](baselines/) | 比較手法の出典、使用コミット、評価条件 |
| [data/](data/) | 公開データ、CV分割、検索検証用カタログ |
| [experiments/](experiments/) | 学習・評価・計測を再実行する入口 |
| [results/](results/) | 論文用の集計表、図、出典とハッシュ |
| [tests/](tests/) | CPUで実行できる検索fixtureと既存の回帰テスト |
| [environments/](environments/) ・ [scripts/hpc/](scripts/hpc/) | 依存関係とジョブ起動 |
| [runs/](runs/) ・ [checkpoints/](checkpoints/) | ローカルの実行成果物と学習済み重み |
| [docs/](docs/) | 評価条件、入力形式、配布仕様 |

既存の `python -m retrieval.…`、`bash retrieval/…sh`、SMRTnetのルートスクリプトも従来のパスで起動できます。保存済みの実験計画が参照するパスは互換リンクで維持しています。元のSMRTnetの利用方法は [公開版README](baselines/SMRTnet/README.md) を参照してください。

## CPUで検索を確認

Python 3.10の環境から実行します。付属の小さな人工データで、RNA IDとベクトルの行順、厳密検索とIVFの順位、索引の再読み込みを確認できます。

```sh
python3.10 -m venv .venv-cpu
.venv-cpu/bin/python -m pip install -r environments/cpu-tests.txt
OMP_NUM_THREADS=1 .venv-cpu/bin/python -m pytest tests/test_search_fixture.py
```

## 別サーバーで図表を再生成

解析入力アーカイブと [CPU解析環境](environments/figures.txt) を使って、保存済み実験のCSVと図を再生成できます。受領後の照合方法、Boxで共有するファイル、学習を移行する場合の追加資産は [再現・共有手順](docs/reproduction.md) に記載しています。

## 学習から評価まで

1. [実験環境](environments/README.md) に従い、モデルの依存環境と対応するfoldの公開重みを準備します。
2. [提案手法](proposed/README.md) の入口から学習し、RNAと化合物の埋め込みを出力します。
3. [検索](proposed/retrieval/README.md) の手順で同じ埋め込みに厳密索引またはIVF索引を作ります。
4. [実験一覧](experiments/README.md) に沿って評価し、集計を [既存結果](results/README.md) と照合します。

本実験に必要な学習済み重み、特徴キャッシュ、一部の比較手法の資産は別途取得します。必要な環境、利用する分割、評価範囲は [実験一覧](experiments/README.md) に記載しています。
