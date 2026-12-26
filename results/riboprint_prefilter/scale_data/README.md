# RiboPrint の大規模検索用カタログ

RNAcentral release 28.0 の5データベース由来の既存カタログを使った。親配列ごとに31塩基の区間を1つ選び、配列が重複しない100万件をハッシュ順に並べてある。構造は各区間だけを使った RNAfold 2.6.4 の予測。公開5分割で使う6,129件とは候補の選び方が異なる。ここには結合実験の正解ラベルがないため、検証できるのは全件検索に対する順位の再現性と計算コストに限られる。

[元カタログの作成](../../../retrieval/rna_scale_data.py) ・ [固定特徴の抽出](../../../retrieval/rna_scale_model.py) ・ [RiboPrint への再符号化](../../../experiments/riboprint_prefilter/scale_data.py) ・ [ハッシュと照合結果](checks.json)

## ベクトルの対応

- `retrieval/runs/real_rna_scale_20261117/data/windows.tsv` のデータ行を0始まりで読み、20個の `chunks/rawNN.npy` に保存された SMRTnet 公開 fold 1 の256次元固定特徴と対応させた。各ファイルは5万行。元実験の Model C の128次元ベクトルは使用していない。
- 各区間から4,096次元の k-mer 計数特徴を計算し、固定特徴と合わせて fold 1 の `masked` の2本の RNA 塔（seed 42・43）で再符号化した。公開ベクトルの該当ブロックと同じく、各128次元単位ベクトルを2で割って連結した。行ノルムは 1/√2。公開 fold 1 の化合物側も同じブロックを使う。
- 出力は `runs/riboprint_prefilter/rna_1m.npy` の float32 行列（1,000,000 × 256、C 順）。行 i は `rna_{i:07d}` に対応する。先頭10万件、30万件を使えば元の実験と同じ入れ子の候補集合になる。

## 照合結果

ジョブ 683325 で元カタログ、20個の固定特徴ファイル、学習時の入力とモデルの SHA-256 を照合した。各ファイルの先頭1件、計20件を SMRTnet 公開 fold 1 から CPU で再計算し、固定特徴の最大絶対差は 1.91×10⁻⁶ だった。公開6,129件の RiboPrint ベクトルも再計算し、保存値との最大絶対差は 1.27×10⁻⁷ だった。出力100万行のノルムの最大絶対誤差は 1.20×10⁻⁷ 以下。処理時間は約105秒で、固定特徴を元から作る時間は含まない。

## 再現

ローカルに元カタログ、固定特徴、学習済み重み、配布モデル、既存の CPU 実行環境がある状態で、リポジトリ直下から実行する。完了すると上記出力と照合記録を更新する。

```bash
dir=runs/riboprint_prefilter/scale_data
mkdir -p "$dir"
qsub -terse -cwd -j y -pe OpenMP 2 -o "$dir" -q tsmall -l mem_req=5g,h_vmem=16g,h_rt=00:12:00 -N rp_scale <<'JOB'
#!/bin/bash
set -euo pipefail
cd "${SGE_O_WORKDIR:?}"
export PYTHONPATH="$PWD:$PWD/../rna-retrieval/src"
export LD_LIBRARY_PATH="$PWD/../rna-retrieval/.model-runtime/system-libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 DGLBACKEND=pytorch
export TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES=""
exec .venv-local/bin/python -u experiments/riboprint_prefilter/scale_data.py
JOB
```
