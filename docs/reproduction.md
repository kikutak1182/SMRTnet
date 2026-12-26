# 別サーバーでの再現と共有

修論の数値と図表の確認はCPUで行えます。学習や検索を再実行する場合は、対応する重み、モデル資産、外部コードを用意します。

| 目的 | Gitから取得 | 別途用意するもの |
| --- | --- | --- |
| CPUで検索の動作を確認 | コード、fixture、[CPU環境](../environments/cpu-tests.txt) | Python 3.10 |
| 保存済み実験の集計と図を再生成 | [再生成コード](../retrieval/build_thesis_figures.py)、[解析環境](../environments/figures.txt)、[比較用CSV](../results/README.md) | 解析入力アーカイブ、日本語フォント |
| 公開foldからRiboGraphを再学習 | 学習コード、公開データ、公開fold、[モデル環境](../environments/README.md) | fold対応の公開重み、固定した検索runtime、特徴キャッシュまたは符号化資産、RNAグラフキャッシュまたは生成環境 |
| 比較手法や大規模計測を再実行 | 比較コード、手法別依存、[実験条件](../docs/evaluation.md) | 手法ごとの外部ソース・重み・前処理の入力、使用するスケジューラの設定 |

## 図表の再生成

旧版の解析入力も現在のコードで読み込めます。図表には [新しい手法名](evaluation.md#手法名と実験id) を使います。実験時のコードと入力を記録したハッシュは保持しています。2026年11月7日の集計で使った `build_reporting_tables.py` と `build_top100_report.py` の原本はコミット `57a5b21` で照合できます。

単体で使える初回の配布セットは `runs/share/thesis-reproduction-v1.zip` です。再生成コード、依存定義、解析入力、比較用の結果を収録しています。受領後にZIPの `.sha256` と照合し、展開先のREADMEに従って実行します。

Gitから取得した作業ツリーを使う場合は、Boxなどで受け取った `thesis-figure-inputs-v1.json.gz` と同名の `.sha256` を同じ場所に置きます。受領したファイルのディレクトリで `sha256sum -c thesis-figure-inputs-v1.json.gz.sha256` を実行します。

Python 3.10と日本語フォント（Noto Sans CJK JPなど）を用意し、リポジトリルートから実行します。フォントをファイルで用意した場合は `--font-file /path/to/font.otf` で指定できます。

```sh
python3.10 -m venv .venv-figures
.venv-figures/bin/python -m pip install -r environments/figures.txt
.venv-figures/bin/python -m retrieval.build_thesis_figures \
  --inputs /path/to/thesis-figure-inputs-v1.json.gz \
  --output runs/thesis_replay \
  --verify-against results
```

`runs/thesis_replay/status.json` の `verified_csv` に、配布済みCSVと列・値が一致したファイル名が出ます。図は `figures/` と `reference_figures/` に生成されます。図の表示はフォントや描画環境の影響を受けるため、数値はCSVで照合します。

アーカイブにはfold・seed別の評価値、集計に使うクエリ単位の指標、計測値、索引設定、入力のハッシュを収録します。モデルを使った再推論や、元の予測スコアからの指標の再計算には、下記の追加資産が必要です。

## アーカイブの更新

元サーバー上の検証済み成果物を元に、新しい版として書き出します。

```sh
.venv-figures/bin/python -m retrieval.build_thesis_figures \
  --output runs/thesis_export_v2 \
  --export-inputs runs/share/thesis-figure-inputs-v2.json.gz \
  --verify-against results
(cd runs/share && sha256sum thesis-figure-inputs-v2.json.gz > thesis-figure-inputs-v2.json.gz.sha256)
```

元の入力の保存先が異なる場合は `--runs-dir`、`--reports-dir`、`--reference-dir`、`--timing-dir` を指定します。更新した解析入力を共有する際は、対応するGitコミットと結果マニフェストの版を一緒に記録します。解析結果そのものを更新する場合は、新しい版のCSVと照合先も合わせて更新してください。

## Boxに置く資産

- **図表の共有に使うファイル**は配布セットとチェックサムです。更新時にGitからコードを取得できる相手には、解析入力アーカイブ、チェックサム、対応するGitコミットを共有します。
- **学習済みモデルで再推論する場合**は、比較に採用したfold・seed別のチェックポイントと選択記録、必要な公開backboneの取得先、配布runtimeとそのマニフェストを置きます。
- **予測スコアから指標を再計算する場合**は、対象foldのスコアまたは順位、候補IDとその行順、正解ラベル・分割、評価に用いた設定を揃えます。大規模計測を再実行する場合は、元入力の版と取得先、候補カタログのハッシュ、測定条件を記録します。

公開データは取得先、版、SHA-256を記録します。研究室内で作成した重み・特徴キャッシュ・スコアは、共有対象と権限を確認できるBoxフォルダに置きます。各サーバーでは、[環境定義](../environments/README.md) を使ってPython環境を作成します。

## 学習・比較を移行する場合

RiboGraphでは [チェックポイントの配置](../checkpoints/README.md) を確認します。CV1の参照特徴は `retrieval/runs/cv1_baseline_seed42/{run_manifest.json,features.npz}`、foldごとの抽出済み特徴は `retrieval/runs/local_features/fold*/{manifest.json,features.npz}` です。学習時に `--feature-root` と `--graph-cache` で保存先を指定できます。グラフを作り直す場合は `python -m retrieval.audit_local_structures --output-dir runs/graph_cache` を使います。設定の例は [提案手法](../proposed/README.md) にあります。

歴史的な比較実験のジョブスクリプトには旧SGEサイトのキュー・ホストやRNAfoldの設置パスが残っています。また、SMARTBindの一部の比較は `rna-retrieval` の基準コミットに含まれない `scripts/train_smartbind_cv.py`、`scripts/compare_smartbind.py`、`scripts/validate_smrtnet_cv.py` を参照します。比較を再実行するには、対応する実行時の版を用意し、移行先の設定で新しい実行計画を作成します。
