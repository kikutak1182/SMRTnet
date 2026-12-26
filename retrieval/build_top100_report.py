"""Audit saved rankings and report macro Recall/Precision/HitRate/EF at 100.

No training or checkpoint selection. Only the three historical CV1 validation
rankings missing from disk are replayed, using the already selected checkpoints.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean
from zipfile import ZipFile
import xml.etree.ElementTree as ET

from retrieval.build_reporting_tables import RNA_LABELS, write_xlsx

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/top100_metrics_20261107"
OTHER = ROOT.parent / "rna-retrieval"
SEEDS = (42, 43, 44)
K = 100
SOURCES = {}
METRICS = ("recall100", "precision100", "hit100", "ef100", "positives_in_top100")


def tracked(path):
    path = Path(path).resolve()
    if str(path) not in SOURCES:
        SOURCES[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    return path


def read_json(path):
    return json.loads(tracked(path).read_text())


def read_table(path, delimiter="\t"):
    with tracked(path).open() as stream:
        return list(csv.DictReader(stream, delimiter=delimiter))


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def number(value):
    return int(str(value).removeprefix("compound_").removeprefix("rna_"))


def training_table(rows):
    """Render the archived October settings without rewriting the hashed input."""
    def label(value):
        if not isinstance(value, str):
            return value
        if value in ("RNA局所C", "C構成"):
            return "RiboGraph"
        return value.replace("Cの構成", "RiboGraphの構成").replace(" 対 C ", " 対 RiboGraph ")

    return [[label(value) for value in row] for row in rows]


def catalogue():
    with tracked(ROOT / "data/SMRTnet_data.txt").open() as stream:
        rows = list(csv.reader(stream, delimiter="\t"))
    compounds = sorted({r[0] for r in rows})
    rnas = sorted({(r[1], r[2]) for r in rows})
    ci = {v: i for i, v in enumerate(compounds)}
    ri = {v: i for i, v in enumerate(rnas)}
    positive, zero = defaultdict(set), defaultdict(set)
    assert len(rows) == len({tuple(r[:3]) for r in rows})
    for smi, seq, structure, label in rows:
        assert label in ("0", "1")
        (positive if label == "1" else zero)[ci[smi]].add(ri[seq, structure])
    assert len(rnas) == 6129
    assert sum(map(len, positive.values())) == 8229
    assert all(not (positive[cid] & zero[cid]) for cid in ci.values())
    splits = {}
    for fold in range(1, 6):
        for scope, suffix in (("test", "test"), ("validation", "valid")):
            smiles = tracked(ROOT / f"dataset_cv_best/smi_{suffix}{fold}.txt").read_text().splitlines()
            splits[fold, scope] = {ci[smi] for smi in smiles}
    assert len(set.union(*(splits[f, "test"] for f in range(1, 6)))) == 207
    return positive, zero, splits, len(rnas)


def row_from_count(model, scope, fold, seed, cid, tp, positive, n):
    p = len(positive[cid])
    assert p > 0 and 0 <= tp <= min(K, p) and int(tp) == tp
    recall, precision = tp / p, tp / K
    ef = precision / (p / n)
    assert math.isclose(ef, recall * n / K, rel_tol=1e-12, abs_tol=1e-12)
    return dict(model=model, evaluation=scope, fold=fold, seed=seed, compound_id=cid,
                num_positives=p, positives_in_top100=tp, recall100=recall,
                precision100=precision, hit100=int(tp > 0), ef100=ef)


def ranking_rows(path, model, scope, fold, seed, positive, splits, n):
    saved = read_json(path)
    output = []
    ids = [number(q["compound_id"]) for q in saved]
    assert len(ids) == len(set(ids))
    if fold:
        assert set(ids) == splits[fold, scope], str(path)
    for cid, q in zip(ids, saved):
        top = [number(item["rna_id"]) for item in q["top100"]]
        assert len(top) == K and len(set(top)) == K
        assert set(top) <= set(range(n))
        tp = len(set(top) & positive[cid])
        assert q["num_known_positives"] == len(positive[cid])
        assert q["positives_in_top100"] == tp
        r = row_from_count(model, scope, fold, seed, cid, tp, positive, n)
        assert math.isclose(r["recall100"], q["recall@100"], abs_tol=1e-12)
        assert r["hit100"] == q["hit_rate@100"]
        output.append(r)
    return output


def aggregate(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["fold"], r["seed"]].append(r)
    runs = [dict(fold=f, seed=s, num_queries=len(q), **{m: mean(r[m] for r in q) for m in METRICS})
            for (f, s), q in sorted(groups.items())]
    folds = []
    for fold in sorted({r["fold"] for r in runs}):
        r = [r for r in runs if r["fold"] == fold]
        folds.append(dict(fold=fold, num_queries=r[0]["num_queries"], seeds=len(r),
                          **{m: mean(q[m] for q in r) for m in METRICS}))
    summary = {m: mean(r[m] for r in folds) for m in METRICS}
    summary.update(num_queries=sum(f["num_queries"] for f in folds),
                   folds=len(folds), seeds=len({r["seed"] for r in runs}))
    return summary, runs, folds


def check_reference(summary, reference):
    for ours, old in (("recall100", "recall@100"), ("hit100", "hit_rate@100")):
        assert math.isclose(summary[ours], float(reference[old]), abs_tol=1e-12)


def replay_duration_validation(positive, splits, n):
    """Replay the saved choice, asserting original metrics before exporting."""
    import numpy as np
    import torch
    from retrieval.compare_epochs import evaluate_embeddings, project_features
    from retrieval.cv1_baseline import validation_relevance
    from retrieval.dataset import read_interactions, released_cv_split
    from retrieval.local_encoder import FeatureProjection

    ids, relevance = validation_relevance(released_cv_split(
        read_interactions(ROOT / "data/SMRTnet_data.txt"), fold=1).validation)
    cache_path = tracked(ROOT / "retrieval/runs/local_features/fold1/features.npz")
    with np.load(cache_path) as cache:
        rna_features = cache["rna"].copy()
        positions = {int(cid): i for i, cid in enumerate(cache["compound_ids"])}
        query_features = cache["compound"][[positions[cid] for cid in ids]].copy()
    all_rows, checks = [], []
    for seed in SEEDS:
        base = OTHER / f"artifacts/cv1_hyperparameters_20261012/duration200/seed{seed}"
        saved = read_json(base / "summary.json")
        checkpoint = tracked(base / "checkpoints/projection_best.pt")
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        assert payload["epoch"] == saved["best_epoch"]
        assert payload["source_sha256"] == SOURCES[str((ROOT / "data/SMRTnet_data.txt").resolve())]
        assert payload["feature_cache_sha256"] == SOURCES[str(cache_path)]
        for scope, suffix in (("train", "train"), ("validation", "valid"), ("test", "test")):
            path = tracked(ROOT / f"dataset_cv_best/smi_{suffix}1.txt")
            assert payload["split_sha256"][scope] == SOURCES[str(path)]
        assert payload["base_checkpoint_sha256"] == hashlib.sha256(
            tracked(ROOT / "results/SMRTnet_model/SMRTnet_cv1.pth").read_bytes()).hexdigest()
        heads = [FeatureProjection(256, payload["projection_hidden_dim"], payload["projection_dim"]).eval()
                 for _ in range(2)]
        for head, key in zip(heads, ("rna_projection", "compound_projection")):
            head.load_state_dict(payload[key], strict=True)
        rna = project_features(heads[0], rna_features, payload["projection_dim"])
        queries = project_features(heads[1], query_features, payload["projection_dim"])
        metrics, ranked = evaluate_embeddings(rna, queries, [f"rna_{i:06d}" for i in range(n)], relevance)
        for key, value in payload["validation_metrics"].items():
            assert math.isclose(metrics[key], value, abs_tol=1e-8), (seed, key)
        out = OUT / f"replayed_cv1_duration200_seed{seed}_queries.json"
        save_json(out, ranked)
        all_rows.extend(ranking_rows(out, "CV1_duration200", "validation", 1, seed, positive, splits, n))
        checks.append(dict(seed=seed, selected_epoch=payload["epoch"], metrics=metrics, status="passed"))
    save_json(OUT / "validation_replay.json", checks)
    return all_rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    positive, zero, splits, n = catalogue()
    all_query_rows, all_runs, all_folds = [], [], []
    results = {}
    header = ["条件", "epoch上限", "Recall@100", "Precision@100", "HitRate@100", "EF@100（倍）", "上位100件の既知正例数（平均）"]

    def add(model, label, epochs, rows, reference=None):
        summary, runs, folds = aggregate(rows)
        if reference:
            check_reference(summary, reference)
        assert math.isclose(summary["ef100"], summary["recall100"] * n / K, abs_tol=1e-12)
        assert math.isclose(summary["precision100"] * K, summary["positives_in_top100"], abs_tol=1e-12)
        results[model] = dict(label=label, epochs=epochs, **summary)
        all_query_rows.extend(rows)
        all_runs.extend(dict(model=model, **r) for r in runs)
        all_folds.extend(dict(model=model, **r) for r in folds)
        return [label, epochs, *(summary[m] for m in METRICS)]

    old_csv = read_table(ROOT / "reports/retrieval_validation_20261106/baseline/query_metrics.csv", ",")

    def historical(model, name):
        selected = [q for q in old_csv if q["model"] == model and q["policy"] == "best_within200"]
        assert selected
        rows = []
        for q in selected:
            cid, fold, seed = (int(q[k]) for k in ("compound_id", "fold", "seed"))
            assert cid in splits[fold, "test"] and int(q["num_positives"]) == len(positive[cid])
            r = row_from_count(name, "test", fold, seed, cid, int(q["positives_in_top100"]), positive, n)
            for m in ("recall100", "precision100", "hit100"):
                assert math.isclose(r[m], float(q[m]), abs_tol=1e-12)
            rows.append(r)
        seeds = {q["seed"] for q in rows}
        assert seeds == ({0} if model == "SMRTnet_public" else set(SEEDS))
        for seed in seeds:
            for fold in range(1, 6):
                ids = [q["compound_id"] for q in rows if q["fold"] == fold and q["seed"] == seed]
                assert len(ids) == len(set(ids)) and set(ids) == splits[fold, "test"]
        return rows

    test = [header]
    test.append(add("SMRTnet", "元SMRTnet（公開重み）", "再学習なし", historical("SMRTnet_public", "SMRTnet")))
    history_rows = historical("Proposed_legacy", "legacy200")
    specs = [
        ("A20", "局所情報なしA・20epoch", 20, "local_cv/test", "A", False),
        ("A200", "局所情報なしA・200epoch（同条件対照）", 200, "local_cv200_20261025/report", "A", True),
        ("C20", "RiboGraph・20epoch", 20, "local_cv/test", "C", False),
        ("C200", "RiboGraph・200epoch", 200, "local_cv200_20261025/report", "C", True),
        *[(c, label, 200, "compound_local200_20261026/report", c, True) for c, label in [
            ("F1", "RiboGraph＋原子Attention"), ("F2", "RiboGraph＋BRICS平均pooling"),
            ("F3", "RiboGraph＋BRICS Attention"), ("F4", "RiboGraph＋BRICS Attention＋補助loss 0.1"),
            ("S1", "RiboGraph＋SMARTS Chemical Features Attention")]],
    ]
    test.append(add("legacy200", "局所情報なし・200epoch（過去実験）", 200, history_rows))
    for model, label, epochs, directory, condition, new_format in specs:
        base = ROOT / "retrieval/runs" / directory
        rows = []
        for fold in range(1, 6):
            for seed in SEEDS:
                suffix = "test_queries" if new_format else "queries"
                rows.extend(ranking_rows(base / f"fold{fold}_{condition}_seed{seed}_{suffix}.json",
                                         model, "test", fold, seed, positive, splits, n))
        reference = next(r for r in read_table(base / ("test_summary.tsv" if new_format else "summary.tsv"))
                         if r["condition"] == condition)
        test.append(add(model, label, epochs, rows, reference))

    rna = [header]
    rna.append([results["C200"]["label"], 200, *(results["C200"][m] for m in METRICS)])
    for condition in ("B", "C_nopair", "C_local01", "C_local03", "C_allpool", "C_structure_shuffle"):
        label = "B：伝播なし" if condition == "B" else RNA_LABELS[condition]
        base = ROOT / "retrieval/runs/local_c_ablations200_20261026/report"
        rows = [r for fold in range(1, 6) for seed in SEEDS for r in ranking_rows(
            base / f"fold{fold}_{condition}_seed{seed}_test_queries.json", condition,
            "test", fold, seed, positive, splits, n)]
        reference = next(r for r in read_table(base / "test_summary.tsv") if r["condition"] == condition)
        rna.append(add(condition, label, 200, rows, reference))

    cv1 = [header]
    for condition, label in [("baseline", "初期方式：正例1・負例2"),
                             ("catalogue_all_per_positive", "負例増加＋全正例per-positive")]:
        base = ROOT / "retrieval/runs/local_cv/historical_test"
        rows = [r for seed in SEEDS for r in ranking_rows(
            base / f"{condition}_seed{seed}_queries.json", f"cv1_{condition}", "test", 1,
            seed, positive, splits, n)]
        ref = next(r for r in read_table(base / "summary.tsv") if r["condition"] == condition)
        cv1.append(add(f"cv1_{condition}", label, 20, rows, ref))
    cv1.append(add("cv1_legacy200", "局所情報なし・過去200epoch", 200,
                   [dict(r, model="cv1_legacy200") for r in history_rows if r["fold"] == 1]))
    cv1.append(add("cv1_C200", "RiboGraph・200epoch", 200,
                   [dict(r, model="cv1_C200") for r in all_query_rows if r["model"] == "C200" and r["fold"] == 1]))

    initial = [header]
    rows = ranking_rows(ROOT / "retrieval/evaluation/epoch_comparison/epoch20_queries.json",
                        "initial20", "validation", 0, 42, positive, splits, n)
    assert len(rows) == 34
    ref = next(r for r in read_json(ROOT / "retrieval/evaluation/epoch_comparison/summary.json")["rows"] if r["epoch"] == 20)
    initial.append(add("initial20", "最初期：旧Validation 34化合物・epoch20固定", 20, rows, ref))
    negatives = [["条件ID", *header[1:]]]
    negative_ref = {r["condition"]: r for r in read_table(ROOT / "retrieval/runs/cv1_search_objectives/summary.tsv")}
    for condition, ref in negative_ref.items():
        rows = []
        for seed in SEEDS:
            base = ROOT / f"retrieval/runs/cv1_search_objectives/{condition}_seed{seed}"
            saved = read_json(base / "summary.json")
            rows.extend(ranking_rows(base / f"validation/epoch{saved['best_epoch']}_queries.json",
                                     f"val_{condition}", "validation", 1, seed, positive, splits, n))
        tabrow = add(f"val_{condition}", condition, 20, rows,
                     {k: ref["mean_" + k] for k in ("recall@100", "hit_rate@100")})
        negatives.append(tabrow)
        if condition in ("baseline", "catalogue_all_p1", "catalogue_all_per_positive"):
            initial.append(tabrow)
    initial.append(add("CV1_duration200", "CV1 Validation：全候補per-positive・200epoch", 200,
                       replay_duration_validation(positive, splits, n)))

    definitions = [
        ["指標・項目", "定義・集計方法"],
        ["作成日", "2026-11-07"],
        ["評価対象", "主要表はTest計207化合物（CV1〜5：49/40/42/44/32件）、候補は全6,129 RNA。"],
        ["Recall@100", "化合物ごと：上位100件の既知正例数 ÷ その化合物の既知正例総数。既知の結合RNAをどれだけ回収したか。"],
        ["Precision@100", "化合物ごと：上位100件の既知正例数 ÷ 100。上位候補に既知の結合RNAがどれだけ含まれるか。"],
        ["HitRate@100", "上位100件に既知正例が1件以上ある化合物の割合。"],
        ["EF@100（倍）", "化合物ごと：(上位100件の既知正例数 / 100) ÷ (既知正例総数 / 6,129)。ランダムに100件選ぶ場合の期待正例数に対する倍率。"],
        ["EFとRecallの関係", "候補数が共通なのでEF@100 = Recall@100 × 61.29。両指標のモデル順位は一致し、別の独立した改善の証拠ではない。"],
        ["ランダムの基準", "各化合物でランダム検索の期待Recall@100 = 100/6,129 = 1.6316%、期待EF@100 = 1。"],
        ["主要表の平均", "化合物ごとに計算→fold/seed内の化合物平均→3seed平均→5fold等重み平均。元SMRTnetは固定公開重み1モデル/fold。"],
        ["他の平均との区別", "全化合物の正例数を合算するmicro平均や、化合物数で重み付けする全207化合物平均ではない。EFは化合物ごとに計算してから平均する。"],
        ["初期Validation", "最初期のみ旧ランダム分割34件・1seed・epoch20固定。それ以降は公開CV1 Validation55件・3seed・validation選択。Testとの単純差を改善量としない。"],
        ["200epochの意味", "学習上限200。保存済みのvalidation Recall@100最大のcheckpointを使用し、新しいモデル選択や追加学習はしていない。"],
        ["既知正例での評価", "未知・未測定ペアは正例に数えない。Precisionが4.65%でも残り95.35%の非結合を実験で確認した意味ではなく、実験での成功率そのものではない。"],
        ["保存結果の検証", "局所モデル・初期モデルは保存top100と元データの正例集合から再集計。旧200epochと元SMRTnetは2026-11-06の元ラベル照合済み化合物別正例数を再使用。"],
        ["CV1の200epoch Validation", "ランキング未保存だった3seedだけ、保存済み選択checkpointをCPUで再評価。元のvalidation指標との一致を確認してから集計。"],
        ["解釈の範囲", "同じTestを継続的に参照した探索的比較。過去200epochはRTX A6000、同条件対照と局所実験はRTX 6000 Ada。"],
    ]
    old_tables = read_json(ROOT / "reports/model_progress_20261027/tables_raw.json")
    for name in ("学習条件", "条件別設定"):
        old_tables[name] = training_table(old_tables[name])
    tables = {"指標と集計方法": definitions, "5CV_Test_100": test, "初期Validation_100": initial,
              "CV1_Test_100": cv1, "RNA対照_100": rna, "負例比較_Validation": negatives,
              "学習条件": old_tables["学習条件"], "条件別設定": old_tables["条件別設定"],
              "過去報告の出典": old_tables["出典"]}
    write_xlsx(OUT / "top100_metrics.xlsx", tables)
    save_json(OUT / "tables_raw.json", tables)
    save_json(OUT / "summary.json", results)
    for name, table in tables.items():
        with (OUT / f"{name}.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            csv.writer(stream).writerows(table)
    for name, rows in (("query_metrics", all_query_rows), ("seed_metrics", all_runs), ("fold_metrics", all_folds)):
        with (OUT / f"{name}.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            w = csv.DictWriter(stream, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    def md(table):
        lines = ["| " + " | ".join(map(str, table[0])) + " |", "|" + "---|" * len(table[0])]
        for row in table[1:]:
            values = [f"{v:.2%}" if h.startswith(("Recall", "Precision", "HitRate")) else
                      f"{v:.2f}" if isinstance(v, float) else str(v) for h, v in zip(table[0], row)]
            lines.append("| " + " | ".join(values) + " |")
        return "\n".join(lines)

    text = ["# Recall・Precision・HitRate・Enrichment Factor @100", "", "作成日：2026-11-07。保存済み予測の再集計。", "",
            "## 5CV Test", "", "候補6,129 RNA、Test計207化合物。各fold内で化合物平均・seed平均を取り、5foldを等重み平均。", "", md(test), "",
            ("主比較は同条件対照AとRiboGraph。RiboGraphは"
             f"Recall {results['C200']['recall100']:.2%}、Precision {results['C200']['precision100']:.2%}、"
             f"HitRate {results['C200']['hit100']:.2%}、EF {results['C200']['ef100']:.2f}倍。"), "",
            "## 指標の意味と注意点", "", md(definitions), "",
            "## 初期Validation（Testとは分けて表示）", "", md(initial), "",
            "最初期34件と公開CV1の55件は別の評価集合。負例条件変更には全正例の利用と損失変更も含む。", "",
            "## CV1 Testでの経緯", "", md(cv1), "", "CV1のみ49化合物・3seed。", "",
            "## RNA局所構造の対照実験", "", md(rna), "",
            "## 負例条件の詳細（CV1 Validation）", "", md(negatives), "",
            "## 学習条件", "", md(old_tables["学習条件"]), "", md(old_tables["条件別設定"]), "",
            "Excel・CSV・化合物別/seed別/fold別の数値・入力SHA256は `reports/top100_metrics_20261107/` に保存。", ""]
    (OUT / "report.md").write_text("\n".join(text))
    (ROOT / "docs_model/top100_metrics_20261107.md").write_text("\n".join(text))
    with ZipFile(OUT / "top100_metrics.xlsx") as archive:
        assert archive.testzip() is None
        ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
        for i, expected in enumerate(tables.values(), 1):
            sheet = ET.fromstring(archive.read(f"xl/worksheets/sheet{i}.xml"))
            saved_rows = sheet.findall("s:sheetData/s:row", ns)
            assert len(saved_rows) == len(expected)
            for saved, values in zip(saved_rows, expected):
                cells = saved.findall("s:c", ns)
                assert len(cells) == len(values)
                for cell, value in zip(cells, values):
                    if isinstance(value, (int, float)):
                        assert float(cell.find("s:v", ns).text) == float(value)
                        if cell.attrib["r"][0] in "CDE" and expected[0][0] == "条件":
                            assert cell.attrib["s"] == "3"
    tracked(Path(__file__))
    tracked(ROOT / "retrieval/build_reporting_tables.py")
    save_json(OUT / "source_sha256.json", SOURCES)
    save_json(OUT / "verification.json", dict(status="passed", models=len(results), query_rows=len(all_query_rows),
              source_files=len(SOURCES), num_candidates=n, top_k=K, new_training=False,
              original_labels_unchanged=True, saved_recall_hit_match=True, ef_identity_verified=True,
              xlsx_numeric_round_trip="identical", validation_replay_seeds=list(SEEDS)))
    print(json.dumps({"output": str(OUT), "status": "passed", "test": test}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
