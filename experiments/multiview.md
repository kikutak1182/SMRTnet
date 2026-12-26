# 化合物・RNAの近傍情報を使った検索

[評価結果](../results/multiview_20261216/README.md) ・ [学習](../retrieval/multiview_cv.py) ・ [特徴集計と予測](../retrieval/multiview.py) ・ [評価](../retrieval/multiview_report.py)

既知の陽性ペアを参照できる固定カタログを対象とする。全候補を採点するので、FAISSの単一ベクトル索引とは計算量が異なる。従来の検索経路や配布モデルの重みは変更しない。

## 主モデルの再実行

Python 3.10でリポジトリのルートから実行する。主モデルの学習には `data/SMRTnet_data.txt` と `dataset_cv_best/smi_*.txt` を使う。GPUと公開重みは不要。新しい出力先を指定する。

```bash
python3.10 -m venv .venv-multiview
source .venv-multiview/bin/activate
python -m pip install -r environments/multiview.txt
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q tests/test_multiview*.py
out="runs/multiview_$(date +%Y%m%d_%H%M%S)"
for f in 1 2 3 4 5; do
    python -m retrieval.multiview_cv --root "$out" --fold "$f"
done
python -m retrieval.multiview_report --root "$out" --output "$out/checked"
```

各foldで3分割条件を実行する。モデルは `{protocol}_fold{fold}.joblib`、予測は同名のNPZ、分割IDとハッシュは `models{fold}.json` に保存する。joblibは自分で生成した信頼できるファイルだけを読み込む。予測行列はすべて化合物×RNA。分割で選んだ側は `test_ids` または `validation_ids` の昇順、反対の軸は元の全カタログID昇順。主モデルは `boost` と `extended` のスコアを等重み平均する。

## 順位を確認する

実行済みの環境では `out=runs/multiview_final_20261216` とし、`.venv-local/bin/python` を使用できる。次の例は、各テストfoldの保存済み予測から、順位・候補ID・スコアを表示する。IDは [catalogue()](../retrieval/retrieval_validation_audit.py) の0始まりの整数。スコアは順位付け用で、結合確率への較正はしていない。

```bash
python -m retrieval.multiview_search --root "$out" --protocol public --fold 1 --direction compound --query-id 3 --k 100
python -m retrieval.multiview_search --root "$out" --protocol cold_rna --fold 1 --direction rna --query-id 13 --k 5
```

`--direction` は入力側。公開分割では `--hybrid` で方向別の混合スコアを使用できる。これには下記の `prior` が必要。検索CLIが扱うのは採点済みの候補集合に限られる。

## 比較モデルを含む実行

従来の[双方向実験](rna_to_compound/bidirectional.md)の環境と保存済み実行を使用した。CPU主モデル単独での再実行にはこの手順は不要。

- `prior` は `runs/bidirectional_20261215/`、`retrieval/runs/local_cv200_20261025/`、`retrieval/runs/rna_fusion_cv_20261120/`、`retrieval/runs/local_cv/test/` を参照する。公開分割の3モデル×5 fold×3 seedの検証Recallを再現し、保存済みのテストスコアまたは埋め込みからスコアを得る。
- `control` は同じ双方向実験の `cold_rna.npz` と `graphs.pt` を使い、新設した20塩基分割でRNA→化合物の片方向モデルを再学習する。最大200 epoch、検証Recall@5の最初の最大値、patience 20。従来のCold RNA条件は元の実験からλ=0、1の保存済みスコアを読み込む。
- `report --with-controls` はこれらの実行と `results/bidirectional_20261215/folds.csv` を参照する。ハッシュ、候補ID、分割、既存集計との一致を確認してから表を出力する。

```bash
set -eu
out="runs/multiview_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$out/logs"
common=(-terse -cwd -j y -pe OpenMP 2 -o "$out/logs")
cpu=(-q tsmall -l mem_req=4g,h_vmem=12g,h_rt=00:15:00)
worker=scripts/hpc/run_multiview.sh
prior=$(qsub "${common[@]}" "${cpu[@]}" -N mv_prior -t 1-5 -tc 3 "$worker" prior --root "$out")
cv=$(qsub "${common[@]}" "${cpu[@]}" -N mv_all -t 1-5 -tc 3 "$worker" cv --root "$out")
ctrl=$(qsub "${common[@]}" -q fsmall -N mv_ctrl -l mem_req=4g,h_vmem=16g,h_rt=00:10:00,gpu=1 -t 1-5 -tc 2 "$worker" control --root "$out")
qsub "${common[@]}" "${cpu[@]}" -N mv_eval -hold_jid "${prior%%.*},${cv%%.*},${ctrl%%.*}" "$worker" report --root "$out" --output "$out/checked" --with-controls
```

2026-12-16の記録では既存モデル再生が674010、予備検証が674012、最終学習が674016、GPU比較が674017、集計が674019。再生結果は `runs/multiview_20261216/prior{1..5}.{npz,json}` を最終実行先にコピーして照合した。予備検証のテスト予測は採点に使用していない。

RNA分割で位置ずれを追加したモデルの単独成績を確認するには、検索CLIに `--extended` を指定する。比較図は、比較モデルを含む集計後にMatplotlib 3.10.8とNoto Sans CJK JPを用意して `python -m retrieval.plot_multiview --path "$out/checked"` で再生成できる。
