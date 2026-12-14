Embeddingファイル仕様
RNA embedding
- ファイル名例: rna_embeddings.npy
- 形式: NumPy .npy
- dtype: float32
- shape: (RNA数, embedding次元)
- 1行が1つのRNAに対応
- NaN、Inf、ゼロベクトルは不可
rna_embeddings.shape  # (N, D)
rna_embeddings.dtype  # np.float32

np.save("rna_embeddings.npy", rna_embeddings)
RNA ID
- ファイル名例: rna_ids.txt
- 1行につき1つのRNA ID
- 行数はRNA embedding数 N と一致
- 行順をembeddingの行順と一致させる
- 空行・重複IDは不可
rna_000001
rna_000002
rna_000003
検索用compound embedding
- ファイル名例: compound_embedding.npy
- dtype: float32
- 単一queryのshape: (D,)
- 複数queryのshape: (Q, D)
- RNA embeddingと同じ次元 D にする
注意事項
- RNAとcompoundは、同じ潜在空間で比較できるモデルから生成する
- 標準検索方式はコサイン類似度
- L2正規化は検索処理内で行うため、保存前の正規化は不要
- .npz やobject配列ではなく、数値配列の .npy を使用する