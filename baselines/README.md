# 比較手法

元実装の取得先と研究で使用した実装・条件を記録します。モデル資産は各配布元から取得します。

| 手法 | 使用ソース | 評価での扱い |
| --- | --- | --- |
| [SMRTnetの公開版README](SMRTnet/README.md) | [Yuhan-Fei/SMRTnet](https://github.com/Yuhan-Fei/SMRTnet) の `3bb10428207cafcefa860defdd8e72cd5ea47988`。MIT | 主比較では公開のfold対応重みを使用 |
| [SMARTBind](SMARTBind/) | [AIDD-LiLab/SMARTBind](https://github.com/AIDD-LiLab/SMARTBind) の `bfcc2b6c3ff1c4024552ec6ba384ad1ea121a4af`。MIT | 同じ化合物foldで再学習し、検証Recall@100で選択 |
| [RNAsmol](RNAsmol/) | [hongli-ma/RNAsmol](https://github.com/hongli-ma/RNAsmol) の `9e217ad8177ab45499c2a1b6605d3ed98fbe39d5`。GPL-3.0 | データ拡張なしで同じ化合物foldを使用 |
| [DeepRNA-DTI](DeepRNA-DTI/) | [GIST-CSBL/DeepRNA-DTI](https://github.com/GIST-CSBL/DeepRNA-DTI) の `8389ba97015da8336d73b6483c3e71ddce4adf9a`。使用したチェックアウトのルートにLICENSEファイルなし | No Binding Site設定 |
| [RNAmigos2](RNAmigos2/) | [cgoliver/rnamigos2](https://github.com/cgoliver/rnamigos2) の `3dab30ed6f5f63c328f32d2c6215ec14c572c2e2`。MIT | 互換環境で同じ化合物foldを評価 |

SMRTnet公開版の実行入口はルートの `main.py`、`inference.py` と `SMRTnet.ipynb` です。[ライセンス](../LICENSE) と公開データを収録しています。RiboGraphはその特徴抽出器を固定して利用し、提案モデルの投影・局所構造分岐を別途学習します。
