# Box 配布版の作成

受け取った側は [検索手順](search.md) から始めます。以下は元の実験ファイルを持つ作成者用です。

`box-share` の作業ツリーで、`SOURCE` に開発元の SMRTnet ディレクトリを指定します。Python 3.10 と NumPy 1.26.4 を使用します。

```sh
SOURCE=/path/to/SMRTnet
python -m retrieval.export_search --source "$SOURCE"
python -m retrieval.verify_search
python -m retrieval.pack_box --output dist/SMRTnet-search.zip
(cd dist && sha256sum -c SMRTnet-search.zip.sha256)
```

- 入力は `$SOURCE/runs/` の `dual_inductive_20261216`、`dual_control_20261216`、`dual_final_20261218` と、隣の `rna-retrieval/artifacts/smrtnet_cv5_200_constant_20261015/`。最後の場所は `--smrtnet` で変更できます。
- エクスポートは [分割・ハッシュ](../results/dual_encoder_20261218/protocol.json) と [SMRTnet のハッシュ](../results/riboprint/smrtnet_sha256.json) を確認し、`data/embeddings/search/` に出力します。更新時は新しい `--output` を選び、照合と梱包には同じパスを `--assets` で渡します。
- コードをコミットしてから梱包します。ZIP は Git のリンクを実体化し、`COMMIT.txt`、検索画面、検索用データと RiboAnchor の重みを含みます。進行中のライブラリ拡張実験・実行ログ・再学習用の大容量重みは含みません。

共有するのは ZIP と `.sha256` の2点です。閲覧だけなら ZIP 内の `search.html` 単体でも使えます。
