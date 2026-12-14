# SGEでの実行

`run_*.sh` にスレッド数、CUDA可視デバイス、使用するPython環境の指定を置きます。従来の `retrieval/run_*.sh` と `retrieval/submit_*.sh` は保存済みのプロトコルと既存ジョブの入口です。[実験一覧](../../experiments/README.md) から目的に合う実装を選んでください。

起動ラッパーは作業ディレクトリをリポジトリルートに設定します。下はRNA局所構造実験のヘルプ表示です。

```sh
bash scripts/hpc/launch.sh run_local_experiment.sh --help
```

本番投入はリポジトリルートで、手法専用の `submit_*.sh` またはPythonモジュールの `submit` コマンドを使用します。ジョブから呼ばれるスクリプトは、サイトの `qsub -cwd`、GPU資源、キュー名の設定を参照します。ジョブごとのログや重みは [runs/](../../runs/) に保存します。
