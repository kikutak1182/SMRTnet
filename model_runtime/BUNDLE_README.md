# SMRTnet bi-encoder epoch-20 model — corrected release r2

Model version: `smrtnet_biencoder_epoch20_v1_r2`.
Format version 1 for `rna-retrieval 0.3.0`.

## 修正内容と重みの由来

CV1の学習済みencoderを凍結し、対照学習で同時に学習したepoch 20の
RNA/compound projection（seed 42、2740 steps）を配布します。
encoder、projection、runtime wheel、期待embeddingは初回配布から変更していません。
NumPyのpinを1.23.5から1.26.4へ更新し、既存の期待embeddingに対して再検証しています。
1.23.5への固定は必須ではありません。1.26.4は検索側の `numpy>=1.24` を満たします。
検証対象はこのlockの組合せであり、NumPy 2.xへの対応を意味しません。

受領側の `weights/base_model.pt` は191,889,408 bytesで、完全なファイルの先頭部分と
SHA-256まで一致しました。重みファイルが途中で切れています。
正しいファイルは833,258,727 bytesで、SHA-256は以下です。

```text
60dae6a5d78a3eadaa0bebb4a96ddce52a9d6de6e0be35cf1c540d391919f75e
```

不完全な受領ファイルのhashにmanifestを書き換えないでください。
ZIPと同名の `.sha256` を照合してから、新しいディレクトリへ展開してください。
この環境更新ではmodel_versionもr2とし、検索側のfingerprintが変わるため、
既存indexを使用する場合は保存済み原文から再構築してください。

## Python 3.10での導入

検証環境: Linux x86_64、CPython 3.10。WindowsではWSL2上のLinuxを使用してください。
このDGL配布元にはLinux x86_64用wheelがあり、Windows/macOS/ARM向けの手順ではありません。
CPU検証にも同じ `+cu118` wheelとlockを使用します。CPU推論にはGPUは不要です。
CUDA推論にはCUDA 11.8に対応するNVIDIAドライバが必要です。
PyTorchのCUDAユーザー空間ライブラリはlockに含めています。
OS側には `GLIBCXX_3.4.26` を提供する `libstdc++.so.6` が必要です。
今回のRocky Linux 8.10の標準ライブラリでは不足したため、検証では
conda-forgeの `libstdcxx 14.1.0` / `libgcc 14.1.0` を使用しました。
古いOSでは、下記のvenv作成・activateの2行の代わりに以下を実行し、
その後は同じpip導入手順を使用できます。

```bash
conda create -n rna-model-r2 -c conda-forge python=3.10 libstdcxx-ng=14.1.0 libgcc-ng=14.1.0
conda activate rna-model-r2
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

ZIPのあるディレクトリで実行します。既存の `models/models_v1` がある場合は、
退避したうえで空の展開先を使用してください。

```bash
sha256sum -c smrtnet_biencoder_epoch20_v1_r2.zip.sha256
unzip smrtnet_biencoder_epoch20_v1_r2.zip

python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r models/models_v1/requirements.lock \
  --extra-index-url https://download.pytorch.org/whl/cu118 \
  --find-links https://data.dgl.ai/wheels/torch-2.4/cu118/repo.html
python -m pip install --no-deps \
  models/models_v1/runtime/rna_model_runtime-1.0.0-py3-none-any.whl
```

取得先: [PyTorch公式の2.4.0導入手順](https://pytorch.org/get-started/previous-versions/#v240)、
[DGL公式のtorch 2.4 / CUDA 11.8 wheel一覧](https://data.dgl.ai/wheels/torch-2.4/cu118/repo.html)。
`torch==2.4.0+cu118` はPyTorchのindex、`dgl==2.4.0+cu118` はDGLの一覧から取得します。
取得元のオプションはlockの外で指定します。

続いて検索担当者の `rna-retrieval 0.3.0` wheelを、同じ環境へ導入します。
以下の `/path/to/` を実際の検索パッケージのwheelの保存先に置き換えてください
（検索パッケージはこのモデル配布には含まれません）。constraintでモデル依存の変更を防ぎます。

```bash
python -m pip install -c models/models_v1/requirements.lock \
  /path/to/rna_retrieval-0.3.0-py3-none-any.whl
python -m pip check
rna-validate-model --model models/models_v1 --files-only
rna-validate-model --model models/models_v1 --device cpu
```

期待結果は順に `No broken requirements found.`、`status: files_valid`、
`status: passed` / `inference_verified: true` です。
検証ログは `validation/`、出自・再検証結果は `RELEASE_VALIDATION.md` を参照してください。

## 入出力

- RNA: `A/U/C/G` の31 nt配列と、`.()` の31文字の二次構造が必須です。
  切り出し窓の端にある括弧は釣り合っていなくても受け付けます。
- Compound: 空でないSMILESを、そのままRDKitおよびDGL-LifeSciの
  `smiles_to_bigraph` へ渡します。runtimeではcanonicalizationを行いません。
- 出力: CPU上のNumPy `float32`、shape `(N, 128)`、projection後・L2正規化前です。
  検索側で一度L2正規化し、cosine/inner product検索に使用します。
- MolFormerの近似attention feature mapはseed 42で固定し、各化合物を単件処理します。
  繰り返し・単件・バッチ・順序変更で同じ結果を返します。
- runtimeは配布物だけで動作し、追加ダウンロードせず、`rna_retrieval` をimportしません。

```python
from rna_model_runtime import load_model

model = load_model(model_dir="models/models_v1", device="cpu")
rna = model.encode_rna(
    sequences=["AAAAACACAGCUCUCUGCGAACUCGUAAGAG"],
    structures=["....))...(((((((.....(((....)))"],
)
compound = model.encode_compound(smiles=["CC"])
```
