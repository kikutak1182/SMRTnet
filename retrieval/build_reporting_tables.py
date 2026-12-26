"""Build report tables from saved metrics; no training or new model selection.

The standard-library XLSX writer keeps the existing experiment environment
unchanged. Numeric metrics are stored as fractions and displayed as percentages.
"""
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import unicodedata
import xml.etree.ElementTree as ET
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/model_progress_20261027"
# Keep the original condition IDs for reading rankings and matching metrics.
RNA_LABELS = {
    "C": "RiboGraph",
    "C_nopair": "RiboGraph（塩基対エッジなし）",
    "C_local01": "RiboGraph＋局所loss 0.1",
    "C_local03": "RiboGraph＋局所loss 0.3",
    "C_allpool": "RiboGraph（全31塩基pooling）",
    "C_structure_shuffle": "RiboGraph（局所構造の対応をシャッフル）",
}
SOURCES = {
    "S01": "retrieval/evaluation/epoch_comparison/summary.json",
    "S02": "retrieval/runs/cv1_search_objectives/summary.tsv",
    "S03": "../rna-retrieval/artifacts/cv1_hyperparameters_20261012/duration_results.json",
    "S04": "../rna-retrieval/artifacts/smrtnet_cv5_200_constant_20261015/report.json",
    "S05": "retrieval/runs/local_cv/test/summary.tsv",
    "S06": "retrieval/runs/local_cv200_20261025/report/test_summary.tsv",
    "S07": "retrieval/runs/compound_local200_20261026/report/test_summary.tsv",
    "S08": "retrieval/runs/local_c_ablations200_20261026/report/test_summary.tsv",
    "S09": "retrieval/runs/local_cv/historical_test/summary.tsv",
    "S10": "retrieval/runs/cv1_search_objectives/catalogue_all_per_positive_seed42/training_candidate_inventory.json",
    "S11": "retrieval/runs/compound_local200_20261026/report/test_fold_means.tsv",
}


def source(key):
    return (ROOT / SOURCES[key]).resolve()


def read_tsv(key):
    with source(key).open() as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def metrics(row):
    return [float(row[k]) for k in ("recall@100", "recall@500", "hit_rate@100", "mrr@500")]


def write_xlsx(path, tables):
    ns = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    pkg = "http://schemas.openxmlformats.org/package/2006/relationships"
    ct = "http://schemas.openxmlformats.org/package/2006/content-types"
    ET.register_namespace("", ns)
    ET.register_namespace("r", rel)

    def elem(tag, attrs=None, parent=None, text=None):
        e = ET.Element(f"{{{ns}}}{tag}", attrs or {})
        if text is not None:
            e.text = str(text)
        if parent is not None:
            parent.append(e)
        return e

    def xml(e):
        return ET.tostring(e, encoding="utf-8", xml_declaration=True)

    def column(i):
        s = ""
        while i:
            i, r = divmod(i-1, 26)
            s = chr(65+r)+s
        return s

    styles = elem("styleSheet")
    fmts = elem("numFmts", {"count":"2"}, styles)
    elem("numFmt", {"numFmtId":"164", "formatCode":"0.00%"}, fmts)
    elem("numFmt", {"numFmtId":"165", "formatCode":"0.0000"}, fmts)
    fonts = elem("fonts", {"count":"2"}, styles)
    for header in (False, True):
        f = elem("font", parent=fonts)
        elem("sz", {"val":"11"}, f)
        elem("name", {"val":"Yu Gothic"}, f)
        if header:
            elem("b", parent=f)
            elem("color", {"rgb":"FFFFFFFF"}, f)
    fills = elem("fills", {"count":"3"}, styles)
    for pattern in ("none", "gray125", "solid"):
        f = elem("fill", parent=fills)
        p = elem("patternFill", {"patternType":pattern}, f)
        if pattern == "solid":
            elem("fgColor", {"rgb":"FF1F4E78"}, p)
            elem("bgColor", {"indexed":"64"}, p)
    borders = elem("borders", {"count":"1"}, styles)
    elem("border", parent=borders)
    bases = elem("cellStyleXfs", {"count":"1"}, styles)
    elem("xf", {"numFmtId":"0", "fontId":"0", "fillId":"0", "borderId":"0"}, bases)
    formats = elem("cellXfs", {"count":"5"}, styles)
    for i in range(5):
        attrs = {"numFmtId":str(164 if i == 3 else 165 if i == 4 else 0),
                 "fontId":"1" if i == 1 else "0", "fillId":"2" if i == 1 else "0", "borderId":"0", "xfId":"0",
                 "applyFont":"1", "applyFill":"1", "applyAlignment":"1"}
        if i >= 3:
            attrs["applyNumberFormat"] = "1"
        xf = elem("xf", attrs, formats)
        elem("alignment", {"vertical":"top", "wrapText":"1"}, xf)
    named = elem("cellStyles", {"count":"1"}, styles)
    elem("cellStyle", {"name":"Normal", "xfId":"0", "builtinId":"0"}, named)
    workbook = elem("workbook")
    elem("workbookPr", parent=workbook)
    views = elem("bookViews", parent=workbook)
    elem("workbookView", {"activeTab":"0"}, views)
    sheets = elem("sheets", parent=workbook)
    relationships = ET.Element(f"{{{pkg}}}Relationships")
    content = ET.Element(f"{{{ct}}}Types")
    ET.SubElement(content, f"{{{ct}}}Default", {"Extension":"rels", "ContentType":"application/vnd.openxmlformats-package.relationships+xml"})
    ET.SubElement(content, f"{{{ct}}}Default", {"Extension":"xml", "ContentType":"application/xml"})
    ET.SubElement(content, f"{{{ct}}}Override", {"PartName":"/xl/workbook.xml", "ContentType":"application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"})
    ET.SubElement(content, f"{{{ct}}}Override", {"PartName":"/xl/styles.xml", "ContentType":"application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"})
    with ZipFile(path, "w", ZIP_DEFLATED) as archive:
        for n, (name, rows) in enumerate(tables.items(), 1):
            elem("sheet", {"name":name, "sheetId":str(n), f"{{{rel}}}id":f"rId{n}"}, sheets)
            ET.SubElement(relationships, f"{{{pkg}}}Relationship", {"Id":f"rId{n}", "Type":rel+"/worksheet", "Target":f"worksheets/sheet{n}.xml"})
            ET.SubElement(content, f"{{{ct}}}Override", {"PartName":f"/xl/worksheets/sheet{n}.xml", "ContentType":"application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"})
            sheet = elem("worksheet")
            last = f"{column(len(rows[0]))}{len(rows)}"
            elem("dimension", {"ref":"A1:"+last}, sheet)
            view = elem("sheetView", {"workbookViewId":"0"}, elem("sheetViews", parent=sheet))
            elem("pane", {"ySplit":"1", "topLeftCell":"A2", "activePane":"bottomLeft", "state":"frozen"}, view)
            cols = elem("cols", parent=sheet)
            widths = []
            for j, header in enumerate(rows[0], 1):
                width = 15 if any(k in header for k in ("Recall", "Precision", "HitRate", "EF@", "MRR", "epoch", "seed")) else 28 if j < 3 else 45
                if name == "説明" and j == 2:
                    width = 95
                widths.append(width)
                elem("col", {"min":str(j), "max":str(j), "width":str(width), "customWidth":"1"}, cols)
            data = elem("sheetData", parent=sheet)
            for i, values in enumerate(rows, 1):
                display_lines = max(math.ceil(sum(2 if unicodedata.east_asian_width(c) in "WF" else 1
                    for c in str(value)) / max(width-2, 1)) for value, width in zip(values, widths))
                height = max(30, min(180, 16*display_lines+8))
                row = elem("row", {"r":str(i), "ht":str(height), "customHeight":"1"}, data)
                for j, value in enumerate(values, 1):
                    header = rows[0][j-1]
                    style = 1 if i == 1 else 3 if any(k in header for k in ("Recall", "Precision", "HitRate")) and isinstance(value, (int,float)) else 4 if any(k in header for k in ("MRR", "EF@")) and isinstance(value, (int,float)) else 2
                    numeric = isinstance(value, (int, float))
                    cell = elem("c", {"r":column(j)+str(i), "s":str(style), "t":"n" if numeric else "inlineStr"}, row)
                    if numeric:
                        elem("v", parent=cell, text=format(value, ".17g"))
                    else:
                        elem("t", {"{http://www.w3.org/XML/1998/namespace}space":"preserve"}, elem("is", parent=cell), text="" if value is None else value)
            elem("autoFilter", {"ref":"A1:"+last}, sheet)
            archive.writestr(f"xl/worksheets/sheet{n}.xml", xml(sheet))
        ET.SubElement(relationships, f"{{{pkg}}}Relationship", {"Id":"rIdStyles", "Type":rel+"/styles", "Target":"styles.xml"})
        package = ET.Element(f"{{{pkg}}}Relationships")
        ET.SubElement(package, f"{{{pkg}}}Relationship", {"Id":"rId1", "Type":rel+"/officeDocument", "Target":"xl/workbook.xml"})
        archive.writestr("_rels/.rels", xml(package))
        archive.writestr("[Content_Types].xml", xml(content))
        archive.writestr("xl/workbook.xml", xml(workbook))
        archive.writestr("xl/_rels/workbook.xml.rels", xml(relationships))
        archive.writestr("xl/styles.xml", xml(styles))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    initial = next(r for r in json.loads(source("S01").read_text())["rows"] if r["epoch"] == 20)
    negative = {r["condition"]:r for r in read_tsv("S02")}
    duration = json.loads(source("S03").read_text())["results"]
    d200 = next(r for r in duration if r["epoch_limit"] == 200)
    old = json.loads(source("S04").read_text())
    old_metrics = {model:{key:statistics.mean(
        f["original_smrtnet"]["test"][key] if model == "original" else
        statistics.mean(f["bi_encoder"][str(seed)]["test"][key] for seed in (42,43,44))
        for f in old["folds"]) for key in ("recall@100", "recall@500", "hit_rate@100", "mrr@500")}
        for model in ("original", "bi_encoder")}
    local20 = {r["condition"]:r for r in read_tsv("S05")}
    local200 = {r["condition"]:r for r in read_tsv("S06")}
    chemical = {r["condition"]:r for r in read_tsv("S07")}
    rna = {r["condition"]:r for r in read_tsv("S08")}
    inventory = json.loads(source("S10").read_text())
    mean_pos = statistics.mean(r["known_positive_count"] for r in inventory)
    mean_label0 = statistics.mean(r["original_label0_count"] for r in inventory)
    mean_neg = statistics.mean(r["eligible_negative_count"] for r in inventory)
    history = [["段階", "条件", "評価対象", "epoch上限", "seed数", "Recall@100", "Recall@500", "出典"]]
    history.append(["最初期20epoch", "旧ランダム分割・epoch20固定", "Validation 34化合物",20,1,float(initial["recall@100"]),float(initial["recall@500"]),"S01"])
    for stage, condition, key in [("CV1基準再実験","正例1件・元label=0から負例2件抽出","baseline"),
        ("負例増加","全RNAの非正例を使用・正例1件抽出","catalogue_all_p1"),
        ("負例増加＋全正例・損失変更","全候補・全正例per-positive","catalogue_all_per_positive")]:
        r = negative[key]
        history.append([stage,condition,"CV1 Validation 55化合物",20,3,float(r["mean_recall@100"]),float(r["mean_recall@500"]),"S02"])
    history.append(["200epoch化","全候補・全正例per-positive・固定lr","CV1 Validation 55化合物",200,3,d200["mean_recall100"],d200["mean_recall500"],"S03"])
    test = [["段階", "条件", "epoch上限", "Recall@100", "Recall@500", "HitRate@100", "MRR@500", "出典"]]
    test.append(["参考", "元SMRTnet（公開重み再採点）", "再学習なし", *metrics(old_metrics["original"]), "S04"])
    test.append(["負例増加後20epoch", "全候補・全正例、局所分岐なしA",20,*metrics(local20["A"]),"S05"])
    test.append(["200epoch（過去実験）", "全候補・全正例、局所分岐なし",200,*metrics(old_metrics["bi_encoder"]),"S04"])
    test.append(["200epoch（同条件対照）", "局所分岐なしA・RTX 6000 Ada",200,*metrics(local200["A"]),"S06"])
    test.append(["RNA局所構造・20epoch", "RiboGraph（R-GCN＋中央±5塩基）",20,*metrics(local20["C"]),"S05"])
    test.append(["RNA局所構造・200epoch", "RiboGraph（R-GCN＋中央±5塩基）",200,*metrics(local200["C"]),"S06"])
    chemical_names = {"F1":"F1：原子Attention", "F2":"F2：BRICS平均pooling", "F3":"F3：BRICS Attention", "F4":"F4：F3＋局所補助loss 0.1", "S1":"S1：SMARTS Chemical Features Attention"}
    for key, label in chemical_names.items():
        test.append(["化合物局所情報（RNA=RiboGraph）",label,200,*metrics(chemical[key]),"S07"])
    neg_table = [["条件ID", "負例の範囲・抽出", "正例の扱い", "損失", "Recall@100", "Recall@500", "HitRate@100", "MRR@500", "出典"]]
    settings = {
        "baseline":("元label=0から2件抽出、既存batch処理","1件抽出","positive-mass"),
        "label0_random2_p1":("元label=0から2件抽出、新候補処理","1件抽出","positive-mass"),
        "label0_all_p1":("元label=0全件","1件抽出","positive-mass"),
        "catalogue_all_p1":("全RNAの非正例すべて","1件抽出","positive-mass"),
        "label0_all_mass":("元label=0全件","全正例","positive-mass"),
        "catalogue_all_mass":("全RNAの非正例すべて","全正例","positive-mass"),
        "label0_all_per_positive":("元label=0全件","全正例","per-positive"),
        "catalogue_all_per_positive":("全RNAの非正例すべて","全正例","per-positive"),
        "label0_random160":("元label=0から最大160件ランダム","全正例","per-positive"),
        "label0_hard32_random128":("元label=0からhard32＋random128まで","全正例","per-positive"),
        "catalogue_random160":("全候補から160件ランダム","全正例","per-positive"),
        "catalogue_hard32_random128":("全候補からhard32＋random128","全正例","per-positive")}
    for key, (scope, pos, loss) in settings.items():
        r=negative[key]
        neg_table.append([key,scope,pos,loss,*[float(r["mean_"+k]) for k in ("recall@100","recall@500","hit_rate@100","mrr@500")],"S02"])
    rna_table = [["条件", "epoch上限", "Recall@100", "Recall@500", "HitRate@100", "MRR@500", "変更点", "出典"]]
    rna_names = {"C":"標準構成", "B":"Pointwise・伝播なし", "C_nopair":"塩基対エッジのみ除去", "C_local01":"中央pooling＋局所loss 0.1", "C_local03":"中央pooling＋局所loss 0.3", "C_allpool":"全31塩基pooling", "C_structure_shuffle":"局所分岐だけ構造対応を入替"}
    for key, name in rna_names.items():
        change = f"{name}（{key}）" if key.startswith("C_") else name
        rna_table.append([RNA_LABELS.get(key, key),200,*metrics(rna[key]),change,"S08"])
    common = [["項目", "主要設定", "適用範囲・注記"],
        ["入力", "RNA 31塩基配列＋dot-bracket構造、化合物SMILES", "RNA IDは配列と構造の組で区別"],
        ["RNA候補数", "全6,129件、全候補を完全探索", "ANN近似誤差は含めない"],
        ["評価指標", "化合物ごとの既知正例回収率を平均したRecall@100/500", "HitRate@100・MRR@500も記載"],
        ["元encoder", "公開SMRTnetのRNA言語モデル・CNN、MolFormer・GATを固定", "RNA/化合物それぞれ256次元の元特徴"],
        ["検索projection", "256→256→128、GELU、Dropout 0.1、LayerNorm、L2正規化", "RNA・化合物は独立した128次元ベクトル、cosine/内積検索"],
        ["optimizer", "AdamW", "CV1基準以降の掲載条件"],
        ["学習率・weight decay", "lr=0.001固定、weight_decay=0.0001", "掲載する200epoch条件は減衰なし"],
        ["batch・勾配clip", "化合物2件/batch、max_grad_norm=1", "全候補学習では各stepで全RNAを使用"],
        ["温度", "初期0.07、学習可能（逆温度上限100）", "補助lossも同じ温度を使用"],
        ["正例・負例（初期CV1）", "正例1件、元label=0から負例2件を抽出/化合物", "既存batch処理と新候補処理では乱数消費が異なる"],
        ["全候補学習（CV1平均）", f"全正例{mean_pos:.2f}件、非正例{mean_neg:.2f}件/化合物", f"元label=0は平均{mean_label0:.2f}件。追加候補には未測定ペアを含む"],
        ["損失", "全正例・全候補のper-positive対照損失", "負例だけを増やした中間条件は正例1件・positive-mass"],
        ["epoch選択", "validation Recall@100最大。同点は早いepoch、epoch0除外", "最初期の18.86%のみepoch20固定の値"],
        ["seed・集計", "42/43/44。fold内seed平均後、5 foldを等重み平均", "最初期はseed42のみ。ensembleではない"],
        ["GPU", "過去200epochはRTX A6000、今回の局所構造比較はRTX 6000 Ada", "主たる構造効果比較は同時実験A 43.38% 対 RiboGraph 51.47%"],
        ["最初期の記録範囲", "checkpointでseed42、分割率0.8/0.1、128次元、2740 stepを確認", "optimizer等の実行時引数はcheckpointに未保存。現行スクリプト既定値と区別する"],
        ["限界", "共有RNAカタログに対する未知化合物検索", "既存testは参照済みの継続比較。未知RNAファミリーは未検証"]]
    per_condition = [["段階・条件", "RNA側", "化合物側", "学習epoch上限", "追加loss・学習部位"],
        ["最初期20epoch", "固定RNA encoder＋projection", "固定化合物encoder＋projection",20,"旧ランダム分割。実行時sampling設定の完全な記録は未保存"],
        ["CV1基準20epoch", "固定encoder＋projection", "固定encoder＋projection",20,"正例1件・負例2件抽出、positive-mass"],
        ["負例増加のみ", "同上", "同上",20,"非正例RNA全件、正例1件抽出、positive-mass"],
        ["全正例・損失変更", "同上", "同上",20,"全正例を個別に競わせるper-positive"],
        ["200epoch基準", "同上", "同上",200,"全候補per-positive、固定lr"],
        ["RiboGraph", "3層R-GCN・hidden128、中央±5塩基pooling、残差ゲート初期0", "既存encoder＋projection",200,"RNA局所分岐・両projection・温度を学習"],
        ["F1", "RiboGraph", "凍結GATの原子768次元→128次元Attention pooling",200,"化合物残差ゲート初期0"],
        ["F2", "RiboGraph", "BRICS内原子平均→fragment等重みpooling",200,"同上"],
        ["F3", "RiboGraph", "BRICS内原子平均→fragment Attention",200,"同上"],
        ["F4", "RiboGraph", "F3と同じ",200,"fragment分岐の補助対照lossを0.1で追加"],
        ["S1", "RiboGraph", "SMARTS Chemical Features部位＋8 family情報→Attention",200,"重複部位を許容、該当なし3化合物は分子全体をfallback"],
        ["F1〜S1共通", "RiboGraphの構成を維持し局所分岐・projectionを再学習", "元GATは固定し追加pooling分岐を学習",200,"RNA条件付きAttentionは使わず独立ベクトルを維持"]]
    cv1 = [["段階", "条件", "epoch上限", "Recall@100", "Recall@500", "評価対象", "出典"]]
    historic = {r["condition"]:r for r in read_tsv("S09")}
    for key, label in [("baseline","CV1初期基準・負例2件抽出"),("catalogue_all_per_positive","CV1全候補・全正例")]:
        r=historic[key];cv1.append(["20epoch",label,20,float(r["recall@100"]),float(r["recall@500"]),"CV1 Test 49化合物・3seed平均","S09"])
    fold1=old["folds"][0]
    cv1.append(["200epoch","過去の局所分岐なし",200,statistics.mean(fold1["bi_encoder"][str(s)]["test"]["recall@100"] for s in (42,43,44)),statistics.mean(fold1["bi_encoder"][str(s)]["test"]["recall@500"] for s in (42,43,44)),"CV1 Test 49化合物・3seed平均","S04"])
    for row in read_tsv("S11"):
        if row["fold"] == "1":
            label = RNA_LABELS.get(row["condition"], row["condition"])
            cv1.append(["局所情報・200epoch",label,200,float(row["recall@100"]),float(row["recall@500"]),"CV1 Test 49化合物・3seed平均","S11"])
    source_table = [["出典ID", "元データ", "SHA256"]]
    for key in SOURCES:
        path=source(key)
        source_table.append([key,str(path),hashlib.sha256(path.read_bytes()).hexdigest()])
    notes = [["項目", "報告時の説明"], ["作成日", "2026-10-27"],
        ["最初期", "旧ランダム分割34化合物・1seed。18.86%はepoch20そのもの。評価epoch1/3/5/10/20内の最良はepoch3の22.33%だが、依頼に合わせepoch20を掲載。"],
        ["評価の区別", "ValidationとTest、旧34化合物と公開CV1の55化合物、CV1単独と5CV平均を区別して表示。これらの単純差を改善量としない。"],
        ["主要Test表", "全5 fold・test計207化合物、各fold3seed平均後にfoldを等重み平均。候補は全6,129 RNA。"],
        ["負例増加", "22.95%は負例範囲拡大＋正例1件の条件。25.00%は全正例とper-positive損失の変更も加えた条件。"],
        ["全候補の仮定", "既知正例以外のRNAを競争相手に使う。未測定ペアを実験的非結合と確認したものではない。"],
        ["200epochの意味", "学習上限。評価するcheckpointはvalidationで選んだepoch。最初期epoch20固定のみ例外。"],
        ["GPU差", "過去の43.82%はRTX A6000、今回の同条件対照はRTX 6000 Adaで43.38%。RNA構造の主比較は43.38%→51.47%。"],
        ["再学習", "各条件でprojectionを同じseedから新規初期化。局所分岐も学習し、公開backboneは固定。"],
        ["適用範囲", "参照済みtestを使う探索的継続比較。独立外部データの確認、未知RNAファミリーへの汎化は未検証。"]]
    tables = {"説明":notes, "初期Validation":history, "5CV_Test":test, "CV1_Test参考":cv1,
              "負例比較詳細":neg_table, "RNA局所比較":rna_table, "学習条件":common,
              "条件別設定":per_condition, "出典":source_table}
    for name, rows in tables.items():
        with (OUT / f"{name}.csv").open("w", encoding="utf-8-sig", newline="") as handle:
            writer=csv.writer(handle)
            writer.writerow(rows[0])
            for row in rows[1:]:
                writer.writerow([f"{value*100:.2f}%" if isinstance(value,(float,int)) and any(k in rows[0][j] for k in ("Recall","HitRate")) else value for j,value in enumerate(row)])
    write_xlsx(OUT / "model_progress.xlsx", tables)
    (OUT / "tables_raw.json").write_text(json.dumps(tables, ensure_ascii=False, indent=2)+"\n")

    def md(rows, columns=None):
        columns = list(range(len(rows[0]))) if columns is None else columns
        lines=["| "+" | ".join(str(rows[0][j]) for j in columns)+" |", "| "+" | ".join("---" for _ in columns)+" |"]
        for row in rows[1:]:
            values=[]
            for j in columns:
                v=row[j]
                if isinstance(v,(float,int)) and any(k in rows[0][j] for k in ("Recall","HitRate")):v=f"{v*100:.2f}%"
                elif isinstance(v,(float,int)) and "MRR" in rows[0][j]:v=f"{v:.4f}"
                values.append(str(v).replace("|","／").replace("\n","<br>"))
            lines.append("| "+" | ".join(values)+" |")
        return "\n".join(lines)

    text = ["# 報告用：検索モデルの開発経緯と主要学習条件", "", "作成日：2026-10-27。保存済み評価値を集約し、新しい学習・モデル選択は実施していない。", "",
        "指標は検索性能のRecall@100/500。各化合物の既知正例RNAのうち上位k件へ回収できた割合を計算し、化合物間で平均する。", "",
        "## 1. 初期20epoch・負例増加・長期学習の開発結果（Validation）", "", md(history), "",
        "最初期の18.86%は旧ランダム分割の34化合物・seed42・epoch20固定。以後のCV1結果は公開分割の55化合物・3seed平均で評価対象が異なる。最初期のepoch比較内で最も高いのはepoch3の22.33%だが、ここでは20epochそのものの成績を記載した。", "",
        "22.95%の条件は負例範囲を全RNAの非正例へ拡大し、正例は1件を抽出。25.00%の条件は全正例とper-positive損失への変更も加えているため、負例数だけの改善とは解釈しない。", "",
        "## 2. 同じ5CV Testでの比較", "", "全6,129 RNA候補・test計207化合物。各foldで3 seedの指標を平均してから5 foldを等重みで平均する。", "", md(test), "",
        "過去200epochの43.82%はRTX A6000、今回の同条件対照A 43.38%はRTX 6000 Ada。局所構造の効果を確認する主比較は、同時実験のA 43.38%対RiboGraph 51.47%（＋8.09ポイント）。20epoch A 32.99%対200epoch A 43.38%は、同条件の学習期間の比較として扱える。", "",
        "今回、RiboGraphのRecall@100は51.47%で最も高い。化合物側ではF2が50.30%と近く、MRR@500とHitRate@100はRiboGraphを上回った。指標間のトレードオフを併記する。", "",
        "## 3. 主要な学習・評価条件", "", md(common), "", "## 4. 段階ごとの変更点", "", md(per_condition), "",
        "## 5. 負例・全正例・損失の詳細比較", "", "すべてCV1 Validation 55化合物、各20epoch上限、3seed平均。", "", md(neg_table), "",
        "旧baselineと新候補処理のlabel0_random2_p1はdropout・重複処理の乱数消費が異なる。負例数だけを同じ候補処理で比較する場合はlabel0_random2_p1 19.99%→label0_all_p1 20.82%を参照する。", "",
        f"全候補per-positiveのCV1では、1化合物あたり既知正例は平均{mean_pos:.2f}件、非正例候補は平均{mean_neg:.2f}件（元label=0は平均{mean_label0:.2f}件）。", "",
        "## 6. RNA局所構造の追加検証", "", md(rna_table), "", "## 7. 同じCV1 Testでの経緯（参考）", "", md(cv1), "",
        "この表はCV1単独49化合物で、5CV平均とは区別する。最初期34化合物validationの結果をこのTest表へ流用していない。", "",
        "## 出典", "", md(source_table), "",
        "Excelは `reports/model_progress_20261027/model_progress.xlsx`。各表のCSVと、数値を丸める前のJSONも同ディレクトリに保存。", "",
        "既存testは繰り返し参照済みの継続比較。公開backboneの元学習ログは未確認で、未知RNAファミリーや独立外部データでの性能は未検証。", ""]
    report="\n".join(text)
    (ROOT / "docs_model/reporting_tables_20261027.md").write_text(report)
    (OUT / "report.md").write_text(report)

    # Check the exported package and numeric cells against the input rows.
    with ZipFile(OUT / "model_progress.xlsx") as archive:
        assert archive.testzip() is None
        ns={"s":"http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
        workbook=ET.fromstring(archive.read("xl/workbook.xml"))
        assert [s.attrib["name"] for s in workbook.find("s:sheets",ns)] == list(tables)
        for i, rows in enumerate(tables.values(), 1):
            xml_sheet=ET.fromstring(archive.read(f"xl/worksheets/sheet{i}.xml"))
            xml_rows=xml_sheet.findall("s:sheetData/s:row",ns)
            assert len(xml_rows)==len(rows)
            for saved, expected in zip(xml_rows, rows):
                cells=saved.findall("s:c",ns)
                assert len(cells)==len(expected)
                for cell,value in zip(cells, expected):
                    if isinstance(value,(float,int)):
                        assert float(cell.find("s:v",ns).text)==float(value)
    verification={"status":"passed", "sheets":list(tables), "numeric_cells_round_trip":"identical",
                  "source_sha256":{r[0]:r[2] for r in source_table[1:]}, "new_training":False}
    (OUT / "verification.json").write_text(json.dumps(verification,ensure_ascii=False,indent=2)+"\n")
    print(f"Saved {len(tables)}-sheet Excel, CSVs, raw JSON and Markdown: {OUT}")


if __name__ == "__main__":
    main()
