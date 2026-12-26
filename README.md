# RNA・化合物検索

**Box 版は ZIP を展開し、`SMRTnet/search.html` をブラウザで開きます。** 分割と検索項目を選び、手法名で並べ替えます。候補 ID を押すと逆方向に検索できます。結果は CSV で保存できます。

## 公開5分割の検索結果

| 手法 | 順位の決め方 | 化合物→RNA Recall@100 | RNA→化合物 Recall@5 |
| --- | --- | ---: | ---: |
| [SMRTnet](baselines/SMRTnet/README.md) | ペアごとに交差注意で採点 | 22.08% | 53.41% |
| [RiboGraph](proposed/predictor/local_encoder.py) | SMRTnet 特徴と RNA 局所構造グラフ | 54.38% | 36.53% |
| [RiboAnchor](experiments/dual_retrieval.md) | 訓練例との類似度を320次元に圧縮 | **64.59%** | 60.83% |
| [RiboPrint](results/riboprint/README.md) | SMRTnet 特徴に RNA の k-mer と化合物の Morgan 指紋を追加 | 62.67% | **70.53%** |

候補は全6,129 RNA、逆方向は各分割のテスト化合物32〜49件です。既知陽性のうち上位に入った割合をクエリごとに求め、各分割の平均を等重みで集計しました。訓練とテストで RNA は重複します。

## CPU で検索

Box 版の `SMRTnet/` で実行します。Git 版では ZIP 内の `data/embeddings/search/` を同じ場所に配置してください。

```sh
python -m pip install numpy==1.26.4
python -m retrieval.search --compound 3 -k 5
python -m retrieval.search --rna 5568 -k 5
python -m retrieval.verify_search
```

[検索手順・新規入力](docs/search.md) · [主な実験と結果](results/README.md) · [手法と評価条件](docs/evaluation.md) · [学習・再現](experiments/README.md) · [配布版の作成](docs/box.md)
