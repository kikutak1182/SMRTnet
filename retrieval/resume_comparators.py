"""Submit validated comparator CV arrays and their collector from a login node.

Compute-node jobs never need a qsub client: all dependent jobs are submitted
here before execution. The previously frozen model/data protocol is retained.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import shutil

from retrieval.comparator_experiment import DEFAULT_ROOT, CONDITIONS, check_protocol, dump, sha
from retrieval.submit_comparators import submit


def resume(root):
    if os.environ.get("JOB_ID"):
        raise RuntimeError("Submit this workflow from the login node, not a compute job")
    if not shutil.which("qsub"):
        raise RuntimeError("The login-node qsub client is unavailable; no jobs submitted")
    with (root / "resume_submission.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        check_protocol(root)
        manifest_path = root / "recovery_20261115.json"
        if manifest_path.exists():
            raise RuntimeError("Recovery already recorded; inspect jobs before resubmitting")
        if any(root.glob("*/cv*/seed*/history.json")):
            raise RuntimeError("Training history exists; inspect partial runs before resubmitting")
        prior = json.loads((root / "jobs.json").read_text())
        if any(job.get("array") and not job.get("disposition", "").startswith("cancelled") for job in prior):
            raise RuntimeError("CV array jobs already registered; refusing duplicate submission")
        protocol_digest = sha(root / "protocol.json")
        budgets = {}
        for method in CONDITIONS:
            pilot = json.loads((root / method / "gpu_pilot.json").read_text())
            if pilot.get("status") != "passed" or pilot.get("protocol_sha256") != protocol_digest:
                raise RuntimeError(f"{method}: a matching successful GPU pilot is required")
            hours = max(4, math.ceil(pilot["epoch_seconds"] * 200 * 1.5 / 3600))
            if hours > 168:
                raise RuntimeError(f"{method}: estimated runtime exceeds seven days")
            budgets[method] = hours
        record = dict(date="2026-11-15", status="submitting", protocol_sha256=protocol_digest,
            launcher_sha256=sha(__file__), cause="630546: FileNotFoundError for qsub on compute node",
            correction="Pre-submit CV arrays and dependent collector from login node; no nested submission",
            model_data_or_evaluation_changed=False, jobs={})
        dump(manifest_path, record)
        for method, hours in budgets.items():
            record["jobs"][method] = submit(root, f"cmp_{method}_cv", method,
                ["train", "--method", method], 8, gpu=True, array=True, hours=hours)
            dump(manifest_path, record)
        record["jobs"]["collector"] = submit(root, "cmp_collect", "collector", [], 4,
            holds=list(record["jobs"].values()), hours=1)
        record["status"] = "submitted"
        dump(manifest_path, record)
        print(json.dumps(record, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    resume(parser.parse_args().root.resolve())
