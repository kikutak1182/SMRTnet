# 学習済みモデル

新しい実験の採用重みは `checkpoints/<method>/fold<fold>/seed<seed>.pt` に置きます。検証指標、選択epoch、入力分割、コードコミット、対応するbackboneとSHA-256を実行マニフェストで記録してください。再開に使う最新状態と途中のepochは実行ディレクトリに保存します。

既存のSMRTnetコマンドは `results/SMRTnet_model/` の公開重みと `config.pkl` を参照します。設定ファイルをその場所に置いたまま、[Zenodoの公開モデル](https://zenodo.org/records/14715564) を展開してください。

RiboGraphとRiboAnchorの重みと索引は [実行成果物の一覧](../runs/README.md) に記載しています。初期モデルの重みは `retrieval/checkpoints/` にあります。配布形式は [モデル配布仕様](../docs/model_distribution/spec.md) を参照してください。
