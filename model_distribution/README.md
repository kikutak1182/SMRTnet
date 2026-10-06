# Model distribution

再配布には **r2** を使用してください。

- [Python 3.10導入手順](rna_compound_model_epoch20_v1_r2/README.md)
- [重みの照合・CPU検証結果](rna_compound_model_epoch20_v1_r2/RELEASE_VALIDATION.md)
- [展開済みの修正版モデル](rna_compound_model_epoch20_v1_r2/)

NumPy 1.23.5のlockを含む旧配布物 `rna_compound_model_epoch20_v1/` は削除しました。
修正版の展開済みモデルを保持し、ZIPとSHA-256ファイルは転送時に作成します。

同じサーバーの `rna-retrieval` からは、この展開済みフォルダを `--model` に
直接指定できます。検索側へのコピーやZIP作成は不要です。

このディレクトリは生成物の保存先です。GitにはこのREADMEだけを含め、
モデル本体の作成コード・推論runtime・配布仕様を別途コミットします。

配布ZIPは `models/models_v1/` に展開されます。転送後にZIPのSHA-256を照合し、
空のディレクトリへ展開してREADMEの3コマンドで受入検証してください。

配布の再作成（Python標準ライブラリのみ）:

```bash
python retrieval/package_model_bundle.py \
  --model model_distribution/rna_compound_model_epoch20_v1_r2 \
  --output /path/to/new-release.zip
```

既存ZIPは上書きせず、manifestとZIP内ファイルのSHAがすべて一致した場合だけ完成品を出力します。
