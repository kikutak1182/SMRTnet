# RNA–compoundモデル配布・推論仕様

仕様version: **1** ／ 対象: `rna-retrieval 0.3.x` ／ 更新日: 2026-09-17

モデル担当者と検索担当者の受け渡し仕様です。「必須」は適合条件、「推奨」は運用上の指針です。manifestの全フィールド・型は [JSON Schema](model_manifest.schema.json)、記入例は [manifest例](model_manifest.example.json) を参照してください。例のSHA-256は仮値です。

## 1. 入出力と責任分担

**モデルの入力はRNA配列・二次構造とSMILES、出力は検索用の共通空間のembeddingです。** 中間embeddingや分子グラフを外から渡すAPIではありません。

| 対象 | runtimeへの入力 | runtime内部の処理 | runtimeからの出力 |
|---|---|---|---|
| RNA | 配列、モデルの条件に応じた二次構造 | 前処理 → RNA encoder → 学習済みprojection | `(N, dimension)` のembedding |
| 化合物 | SMILES | 前処理（必要なら分子グラフ生成）→ compound encoder → 学習済みprojection | `(N, dimension)` のembedding |

- **モデル担当者:** モデル定義、両encoder・両projection、前処理、必要な重み・asset、推論wheel、検証用の期待embeddingを配布する。
- **検索担当者:** RNA ID・原文の管理、配布物の検証・ロード、設定に応じたnormalize、indexの作成・保存・検索・再構築を行う。
- RNAは登録時にencodeし、保存したembeddingを検索に利用する。モデル変更時は保存済み原文から再encodeする。
- 既存の `--embeddings` / `--query` は計算済み検索ベクトル向けの別経路であり、この配布APIや中間特徴からのprojection APIではない。

配布物と指定環境だけで推論できることが必須です。学習repo・学習データ・学習マシンのパス・既存のモデルキャッシュに依存せず、ロード・encode中に追加ダウンロードしないでください。runtimeは `rna_retrieval` をimportせず、別のPython distributionとして配布します。

## 2. 配布物

```text
model_v1/
├── manifest.json
├── runtime/rna_model_runtime-1.0.0-py3-none-any.whl
├── weights/                 # 両encoder・両projectionの重み
├── assets/                  # 初期化・前処理に必要な設定・語彙等
├── requirements.lock
└── verification/
    ├── inputs.json
    ├── rna_expected.npy
    └── compound_expected.npy
```

`manifest.json` 以外のパスはmanifestで指定します。重みの形式・ファイル数は任意で、runtimeが解釈します。初期化時に一時的に読む重み・設定も同梱し、学習済み部品を対応する組合せで揃えてください。projection等の欠落をランダム初期化で補わず、欠落・不整合はエラーにします。ZIP等で配送する場合、検索側は展開後のディレクトリを利用します。

**ファイルの宣言:** 各ファイルを1回だけ宣言し、書き込み完了後のSHA-256（小文字64桁）を記録します。パスは配布ルートからの正規化したPOSIX相対パスとし、絶対パス・`..`・`./`・重複する `/`・バックスラッシュ・ドライブ文字・シンボリックリンクは禁止です。環境変数や `~` は展開しません。未宣言ファイルの存在は許容しますが、推論に影響する全ファイルの宣言は必須です。コードや設定内部の外部パス依存がないことは配布側で保証します。

## 3. manifestと環境

| 必須項目 | 指定内容 |
|---|---|
| `format_version` / `model_version` | 整数 `1` ／ 空でないモデル識別子 |
| `dimension` / `output_stage` | 両modality共通の正の整数 ／ `projection_before_normalization` |
| `normalization` / `similarity` | `l2` または `none` ／ `cosine` または `inner_product`。cosineにはl2が必須 |
| `runtime` | distribution名、固定version、`module:loader`、wheelのpath・sha256 |
| `environment` | Pythonの範囲、対応device、依存lockのpath・sha256 |
| `rna_input` | 配列のalphabet・最小長・最大長、構造の要否・alphabet |
| `artifacts` | 名前から `{path, sha256}` へのmapping。1ファイル以上 |
| `verification` | 入力・両期待配列のpath・sha256、有限かつ非負の `atol`・`rtol` |

未知のフィールドは拒否します。artifact名は英字または `_` で始まる英数字・`_` です。Schemaの型制約に加え、Python実装がパス・重複・version記法・checksum・項目間の整合性を検証します。

### runtime

- wheelはpipで導入可能な実物で、ファイル名・METADATAのdistribution名とversionがmanifestに一致することが必須です。通常のsite-packagesへの配置に対応し、`.data` による別の配置先は非対応です。native拡張を含む場合は実行環境に適合するwheel tagが必要です。
- loaderは `load_model(model_dir=Path(...), device="...")` として呼ばれます。検索側はpipの自動実行やsys.pathの変更をせず、導入済みruntimeのversion・ファイル内容を配布wheelと照合し、entrypointの上書きも拒否します。pipが書き換えるRECORD等は照合対象外です。
- 同じdistributionの異なるversionを同時に使う場合はPython環境を分けます。

### 依存環境

- `environment.python` はPEP 440の範囲指定です。検索パッケージ自体もPython 3.10以上を必要とします。
- `devices` は実際に対応する `cpu` / `cuda` を1つ以上指定します。実行引数は `cpu`、`cuda`、`cuda:0` 等で、CUDAの可用性・device番号もruntimeで検証します。
- `requirements.lock` はUTF-8、1行1パッケージの `name==exact_version` とし、直接・間接依存を網羅します。空行・`#` コメント・PEP 508環境markerは使用できます。範囲指定・ワイルドカード・URL・editable・extras・`-r` 等のpipオプションは禁止です。runtime wheelは別途導入します。
- 検索側はlock記法と、現在の環境で有効なpinの導入済みversionを照合します。依存の網羅性は配布側が保証します。検索パッケージの依存条件とも両立させてください。
- GPUドライバ・CUDA等のOS条件や、追加の配布元が必要な依存の導入手順はREADMEに記載してください。同じlockで対応できない環境には別の配布物を用意します。

## 4. 推論API

```python
from os import PathLike
from typing import Sequence
import numpy as np


def load_model(model_dir: str | PathLike[str], device: str):
    ...  # 下記のメソッドを持つモデルを返す


class Model:
    def encode_rna(
        self,
        sequences: Sequence[str],
        structures: Sequence[str | None] | None = None,
    ) -> np.ndarray:
        ...

    def encode_compound(self, smiles: Sequence[str]) -> np.ndarray:
        ...
```

引数は上記の名前のkeywordでも受け付けてください。RNA IDは検索側だけで管理します。

**入力条件**

- RNA配列は `alphabet` 内の文字のみ、長さは `min_length`（1以上）〜`max_length`（最小長以上、または上限なしの `null`）です。検索側は大文字化・T→U変換・切詰めを行いません。
- `structure` は `none`（禁止）・`optional`（任意）・`required`（全件必須）。構造は配列と同じ長さで、`structure_alphabet`（省略時 `.()`）内の文字を使います。
- `structures=None` は全件未指定。リストなら配列と同じ件数・順序で、optionalの場合は一部の要素を `None` にできます。検索側は構造を自動推定せず、括弧の釣り合いも一律に要求しません。追加条件はruntimeが検証します。
- 化合物はSMILES文字列です。妥当性確認・canonicalization・分子グラフ生成等はruntimeの責務とし、前処理の仕様をassetまたは説明書に記録します。
- 空の入力リストや不正な配列・構造・SMILESは `ValueError` 等で拒否し、黙って除外しないでください。

**出力条件**

- **学習済みprojection後・normalize前**のCPU上の `numpy.ndarray`、dtypeは厳密に `float32`、shapeは `(N, dimension)`。1件でも二次元で、入力件数・順序・重複を保持します。
- NaN・Inf・ゼロベクトルは禁止です。検索側はノルム `<= 1e-12` も拒否します。温度係数・sigmoid・結合確率への変換を含めません。
- 推論モード（PyTorchなら `eval()` と `inference_mode()` 等）で重み・running statisticsを更新せず、繰り返し・単件とバッチ・バッチ内の位置変更で、指定誤差内の同じ結果を返します。padding等への依存がある場合はruntime内で単件処理するなどして満たしてください。
- `normalization: l2` の場合、検索側が一度normalizeしてinner product indexへ渡します。`ModelBundle.rna_encoder.encode` / `compound_encoder.encode` は検証・normalizeを含むラッパーで、runtimeの生出力とは処理段階が異なります。

## 5. 検証データと合格条件

`verification/inputs.json` の形式例です。実際にはモデルが受け付ける入力を用意してください。

```json
{
  "rna": {"sequences": ["AA", "UU", "AUU"], "structures": null},
  "compound": {"smiles": ["CC", "N", "CNN"]}
}
```

RNAと化合物はそれぞれ異なる入力を最低2件含めます。件数は両者で独立し、可能なら長さ・構造の異なる2〜8件を推奨します。期待配列はモデル担当者が検証済みの経路で生成した**normalize前のprojection出力**で、`allow_pickle=False` で読める `.npy`、`float32`、shape `(各入力件数, dimension)` とします。

通常の検証コマンドは、ファイル・環境・runtimeを確認した後、両modalityについて以下を照合します。

1. 全件バッチの出力と期待配列。
2. 繰り返し実行の一致。
3. 単件出力と全件バッチの一致。
4. 入力を逆順にした場合の出力順序。

shape・dtype・非有限値・ノルムを確認し、要素ごとに `abs(actual - expected) <= atol + rtol * abs(expected)` で比較します。これは添付例の動作検証であり、全入力の正しさ・検索精度・同時学習された事実の証明ではありません。学習済み部品の対応と一般入力への契約はモデル担当者が保証します。

## 6. 受領・導入手順

検索パッケージを導入した、モデル対応のPython環境で実行します。パス・wheel名・deviceは配布物に合わせてください。依存の追加配布元等の指定は配布物のREADMEに従います。

```bash
rna-validate-model --model models/model_v1 --files-only

python -m pip install -r models/model_v1/requirements.lock
python -m pip install --no-deps \
  models/model_v1/runtime/rna_model_runtime-1.0.0-py3-none-any.whl
python -m pip check

rna-validate-model --model models/model_v1 \
  --device cpu --report model_validation.json
```

| 結果 | 意味 |
|---|---|
| `status: files_valid`, `inference_verified: false` | `--files-only` 成功。ファイル・wheel・lock記法・期待配列を確認。runtimeのimport・推論・導入済み依存の照合は未実施 |
| `status: passed`, `inference_verified: true` | 推論検証まで成功 |
| `status: failed`、終了code 1 | JSONの `error` を確認し、不整合を解消して再実行 |

Python APIでは `ModelBundle.load(path, device="cpu")` がファイル・環境・runtimeを検証してロードし、続く `model.verify()` が期待値を照合します。ロード成功だけでは推論検証済みではありません。

納品前には、学習repo・モデルキャッシュのない環境で、配布フォルダを移動しても追加ダウンロードなしで検証に成功することを確認してください。

## 7. モデル更新とindex

モデルversion、全artifactのhash、runtime（distribution・version・entrypoint・wheel hash）、依存環境、RNA入力条件、出力次元・段階、normalization・similarityからfingerprintを作ります。保存先・artifactのパス・検証入力・期待配列・許容誤差は含めません。推論に影響する情報を検証用ファイルに隠してはいけません。

重み・実装・前処理の変更時は新しい `model_version` で配布します。fingerprintが異なるindexは利用できず、保存済みRNA原文を新モデルで全件再encodeします。`rebuild_from` / `rna-rebuild-index` は旧runtimeのロードを必要としません。配布物の移動や検証例の追加だけなら再encodeは不要です。

このリポジトリの実装: [推論runtime](../../model_runtime/rna_model_runtime/runtime.py) ／ [モデルexport](../../retrieval/build_model_bundle.py) ／ [配布・ZIP作成手順](../../model_distribution/README.md)。SMRTnetの学習済みencoderと検索用projectionを配布します。
