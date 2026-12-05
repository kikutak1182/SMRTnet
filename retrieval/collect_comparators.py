"""Audit comparator outputs and publish results only for complete 5x3 runs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import math

import numpy as np

from retrieval.comparator_experiment import (DEFAULT_ROOT, REPO, CONDITIONS, SEEDS,
    catalogue, check_protocol, dump, metrics, sha)


REPORT = REPO / "reports/comparator_validation_20261109"


def collect(root, output):
    protocol = check_protocol(root)
    output.mkdir(parents=True, exist_ok=True)
    data = catalogue()
    baseline = json.loads((REPO / "reports/retrieval_validation_20261106/baseline/summary.json").read_text())
    early = json.loads((REPO / "reports/retrieval_validation_20261106/early_stopping/summary.json").read_text())
    existing = [("SMRTnet", next(r for r in baseline if r["model"] == "SMRTnet_public"), "公開fold対応重み・固定参照"),
        ("SMARTBind", next(r for r in early if r["model"] == "SMARTBind_retrained"), "同一CV再学習・patience20"),
        ("Proposed Bi-encoder (Model C)", next(r for r in early if r["model"] == "Proposed_local_C"), "局所構造C・patience20")]
    rows = [dict(method=name, status="既存評価済み", condition=condition,
                 **{k: value[k] for k in ("recall100", "precision100", "hit100", "recall500", "mrr500", "micro_recall100")})
            for name, value, condition in existing]
    status = {}
    for method, name in (("rnasmol", "RNAsmol"), ("deeprna", "DeepRNA-DTI (No Binding Site)")):
        completed, missing, queries, summaries = [], [], [], []
        for fold in range(1, 6):
            for seed in SEEDS:
                path = root / method / f"cv{fold}/seed{seed}"
                if not (path / "summary.json").exists():
                    missing.append(dict(fold=fold, seed=seed))
                    continue
                summary = json.loads((path / "summary.json").read_text())
                if summary["status"] != "passed" or summary["condition"] != CONDITIONS[method]:
                    raise ValueError(f"Unverified result: {path}")
                if sha(path / "test_scores.npz") != summary["test_scores_sha256"]:
                    raise ValueError("Score artifact changed")
                with np.load(path / "test_scores.npz") as cache:
                    ids, scores = cache["compound_ids"], cache["scores"]
                    if ids.tolist() != data["splits"][fold]["test"] or cache["rna_ids"].tolist() != list(range(6129)):
                        raise ValueError("Query/candidate IDs differ from frozen protocol")
                    actual, current = metrics(scores, ids, data)
                for key, value in actual.items():
                    if not np.isclose(value, summary["test"][key], rtol=0, atol=1e-12):
                        raise ValueError(f"Metric failed independent replay: {key}")
                for query in current:
                    queries.append(dict(method=method, fold=fold, seed=seed, **query))
                completed.append(dict(fold=fold, seed=seed))
                summaries.append(summary)
        pilots = {}
        for kind in ("cpu", "gpu"):
            path = root / method / f"{kind}_pilot.json"
            pilots[kind] = json.loads(path.read_text()) if path.exists() else {"status": "not_completed"}
        status[method] = dict(pilots=pilots, completed_runs=completed, missing_runs=missing)
        if missing:
            rows.append(dict(method=name, status=f"未完了（{len(completed)}/15）", condition=CONDITIONS[method]))
        else:
            keys = [k for k in summaries[0]["test"] if k != "micro_recall100"]
            result = {key: float(np.mean([np.mean([s["test"][key] for s in summaries if s["fold"] == fold])
                                         for fold in range(1, 6)])) for key in keys}
            result["micro_recall100"] = sum(q["tp100"] for q in queries) / sum(q["positives"] for q in queries)
            rows.append(dict(method=name, status="今回評価済み", condition=CONDITIONS[method], **result))
        dump(output / f"{method}_query_metrics.json", queries)
    gerna_path = root / "gerna/pilot/result.json"
    status["gerna"] = json.loads(gerna_path.read_text()) if gerna_path.exists() else {"status": "not_completed"}
    rows.append(dict(method="GerNA-Bind", status="小規模パイロット：" + status["gerna"]["status"],
                     condition="予測構造からの動作確認。全CV精度は未測定"))
    for name in ("protocol.json", "jobs.json"):
        if (root / name).exists():
            shutil.copyfile(root / name, output / name)
    if (root / "features/verification.json").exists():
        shutil.copyfile(root / "features/verification.json", output / "preprocessing_verification.json")
    dump(output / "status.json", status)
    dump(output / "comparison.json", rows)
    headers = "| 手法 | 状況 | Recall@100 | Precision@100 | HitRate@100 | Recall@500 | MRR@500 |"
    lines = ["# 比較実験の実行・検証記録（2026-11-09）", "",
        "追加手法は全15学習とスコア再計算が完了した場合にだけ精度を掲載する。未完了の一部fold平均を主表へ入れない。", "",
        "既存3手法は2026-11-06の監査済み結果を再利用。SMARTBindとCはpatience20、SMRTnetは公開重みの固定参照。", "",
        headers, "|---|---|---:|---:|---:|---:|---:|"]
    for row in rows:
        values = [f"{row[k]*100:.2f}%" if k in row else "—" for k in ("recall100", "precision100", "hit100", "recall500")]
        values.append(f"{row['mrr500']:.4f}" if "mrr500" in row else "—")
        lines.append("| " + " | ".join([row["method"], row["status"], *values]) + " |")
    lines += ["", "## 固定条件", "",
        "- 公開化合物5分割、seed 42/43/44、全6,129 RNA候補、Test 207化合物。",
        "- validation macro Recall@100、patience20、最大200epoch、同点は早いepoch。testは選択完了後のみ採点。",
        "- 各fold内で化合物・seedを平均後、5fold等重み。未測定ペアを実験陰性としてAccuracyを計算しない。",
        "- RNAsmolは公開コード準拠・augmentationなし・RNAfold予測。分子隣接行列の公開実装を保持。",
        "- DeepRNA-DTIはNo Binding Site設定。RNA-FM/Mole-BERTはfold/seedごとに初期重み・bufferを復元。",
        "- Python3.10/PyTorch2.4/PyG2.6への互換移植。元の古い配布環境との数値一致は未検証。",
        "", "## 実行状況", ""]
    for method in ("rnasmol", "deeprna"):
        current = status[method]
        lines.append(f"- {method}: CPU pilot={current['pilots']['cpu']['status']}, GPU pilot={current['pilots']['gpu']['status']}, 完了学習={len(current['completed_runs'])}/15。")
    lines += [f"- GerNA-Bind: {status['gerna']['status']}。公開Robin重みの試運転と同一CV再学習は区別する。",
        "", "## 根拠と再実行", "",
        f"実験出力：`{root}`。入力・コード・公式sourceのSHA/commitは `protocol.json`、qsubの正確な投入コマンドは `jobs.json`。",
        "前処理・CPU/GPU pilot・fold/seed別のsummaryとscoreを保存し、集計時に元の正例集合から独立再計算する。",
        "", "```bash", ".venv-local/bin/python -m retrieval.collect_comparators", "```", ""]
    (output / "report.md").write_text("\n".join(lines))
    print(json.dumps(dict(report=str(output / "report.md"), completed_runs={m: len(status[m]["completed_runs"]) for m in CONDITIONS})))


def advance(root):
    """After pilots exit, launch successful methods and a dependent audit job."""
    from retrieval.submit_comparators import submit
    check_protocol(root)
    if (root / "advance_decisions.json").exists():
        raise RuntimeError("Continuation already ran; inspect recorded decisions before resubmission")
    jobs = []
    decisions = {}
    for method in CONDITIONS:
        pilot_path = root / method / "gpu_pilot.json"
        pilot = json.loads(pilot_path.read_text()) if pilot_path.exists() else {}
        if pilot.get("status") == "passed":
            hours = max(4, math.ceil(pilot["epoch_seconds"] * 200 * 1.5 / 3600))
            if hours > 168:
                decisions[method] = "not_submitted_estimated_runtime_exceeds_7_days"
                continue
            decisions[method] = "submit_full_cv"
            jobs.append(submit(root, f"cmp_{method}_cv", method, ["train", "--method", method],
                               8, gpu=True, array=True, hours=hours))
        else:
            decisions[method] = "not_submitted_pilot_failed_or_incomplete"
    dump(root / "advance_decisions.json", decisions)
    collect(root, REPORT)
    if jobs:
        submit(root, "cmp_collect", "collector", [], 4, holds=jobs, hours=1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output", type=Path, default=REPORT)
    parser.add_argument("--advance", action="store_true")
    args = parser.parse_args()
    if args.advance:
        advance(args.root.resolve())
    else:
        collect(args.root.resolve(), args.output.resolve())
