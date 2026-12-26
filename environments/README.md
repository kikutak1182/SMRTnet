# 実行環境

[Box 版の ID 検索](../docs/search.md) は Python 3.10 と NumPy 1.26.4、新規入力には [追加依存](search-encoder.txt) を使います。

Python 3.10を使用します。各手法の仮想環境を分け、実験に対応する依存定義を選びます。

| 用途 | 定義 |
| --- | --- |
| CPU検索fixture | [cpu-tests.txt](cpu-tests.txt) |
| 論文の再集計・作図 | [figures.txt](figures.txt)。Python 3.10のCPU環境 |
| SMRTnet公開版 | [公開版の依存定義](../requirements.txt) |
| モデル配布runtime | [CUDA 11.8の依存ロック](../model_runtime/requirements.lock) |
| RiboGraph・索引評価 | [model-c.txt](model-c.txt)。配布runtimeから作るローカル環境への追加分 |
| SMARTBind | [smartbind.txt](smartbind.txt)。比較時の追加依存 |
| RNAsmol | [rnasmol.txt](rnasmol.txt)。比較時の追加依存 |
| DeepRNA-DTI | [deeprna-dti.txt](deeprna-dti.txt)。CUDA 11.8の別環境への追加依存 |
| RNAmigos2-Compat | [rnamigos2.txt](rnamigos2.txt)。互換環境への追加依存 |
| GerNA-Bindの試行 | [gerna-bind.txt](gerna-bind.txt)。CUDA 11.8の別環境への追加依存 |

追加依存のファイルは、各手法が継承する環境と組み合わせて使用します。重み、外部ツール（RNAfoldなど）、公式ソースのバージョンも実行マニフェストで管理します。比較時に参照した公式ソースは [baselines/](../baselines/) を参照してください。

## rna-retrieval

取得先は [kikutak1182/rna-retrieval](https://github.com/kikutak1182/rna-retrieval) です。ローカルで確認した基準コミットは `0b52fbe622100c77b2c27db12df595da75f6b57d` です。既存のスクリプトは、このリポジトリと同じ親ディレクトリにある `rna-retrieval/` を参照します。取得にはリポジトリへのアクセス権が必要です。

```sh
git clone https://github.com/kikutak1182/rna-retrieval.git ../rna-retrieval
git -C ../rna-retrieval checkout --detach 0b52fbe622100c77b2c27db12df595da75f6b57d
```

- **埋め込み検索CLI**は、対象の環境で `python -m pip install -e '../rna-retrieval[faiss]'` を実行します。
- **RiboGraphの学習**は、同リポジトリの `docs/model_environment.md` に従って `.model-runtime/` を準備し、ここで `bash retrieval/setup_local_environment.sh` を実行します。
- **保存済みの比較実験の再実行**には、当時使ったモデル・特徴と、実験用の補助スクリプトも必要です。現行のSMARTBindの実験は、同リポジトリのローカルにある `scripts/train_smartbind_cv.py` を参照します。この補助スクリプトの取得先は基準コミットとは別に管理が必要です。

基準コミットの内容はローカルで確認済みです。リモートからの取得確認はGitHub認証待ちです。人工データのCPU検索テストは、この外部リポジトリへのアクセスなしで実行できます。

## RiboGraphの配置を指定

`retrieval/setup_local_environment.sh` と `retrieval/run_local_experiment.sh` は以下の絶対パスを受け取ります。指定を省くと、従来のディレクトリ配置を使います。

| 環境変数 | 対象 |
| --- | --- |
| `RNA_RETRIEVAL_ROOT` | 基準コミットを配置した `rna-retrieval` リポジトリ |
| `SMRTNET_RUNTIME_ROOT` | `venv/bin/python` と共有ライブラリを置くモデルruntimeのディレクトリ |
| `SMRTNET_LOCAL_VENV` | RiboGraph用の仮想環境を作るディレクトリ |

別サーバーでは、Python、依存パッケージ、CUDAを揃えてからセットアップを実行します。実験の移行に必要な入力ファイルは [再現手順](../docs/reproduction.md) にまとめています。
