"""Queue the complete external evaluation DAG behind the existing GPU pilots.

The unchanged workers verify each pilot's successful artifact before fitting.
This is useful when all GPUs are occupied and pilots cannot finish this turn.
No model is loaded by this submission command.
"""
from __future__ import annotations

import argparse
import subprocess
import time

from retrieval.external_benchmark import DEFAULT_ROOT, REPO, METHODS, check, data_check, read_json, dump, sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=__import__("pathlib").Path, default=DEFAULT_ROOT)
    args = parser.parse_args()
    root = args.root.resolve()
    check(root)
    data_check(root)
    path = root / "jobs.json"
    jobs = read_json(path)
    pilots = {method:next(j["job_id"] for j in jobs if j["name"] == f"ext_{method}_pilot") for method in METHODS}
    def launch(name, runtime, arguments, holds, *, gpu=False, array=None, hours=2):
        if any(j["name"] == name for j in jobs):
            raise RuntimeError(f"Job {name} already registered; inspect before restarting")
        memory = 8 if gpu else 4
        command = ["qsub", "-terse", "-N", name, "-q", "h.q" if gpu else "tsmall",
            "-pe", "OpenMP", "2", "-l", f"mem_req={memory}g,h_vmem=32g,h_rt={hours:02d}:00:00" + (",gpu=1" if gpu else ""),
            "-cwd", "-j", "y", "-o", str(root / "logs" / (name + (".$TASK_ID.log" if array else ".log"))),
            "-v", f"SMRTNET_ROOT={REPO},EXTERNAL_ROOT={root}", "-hold_jid", ",".join(holds)]
        if array:
            command += ["-t", array, "-tc", "1"]
        command += [str(REPO / "retrieval/run_external_benchmark.sh"), runtime, *arguments]
        answer = subprocess.check_output(command, text=True).strip()
        value = dict(stage="run", name=name, job_id=answer.split(".")[0], response=answer,
            command=command, holds=list(holds), queued_before_pilot_completion=True,
            submission_helper_sha256=sha(__file__), submitted_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
        jobs.append(value)
        dump(path, jobs)
        print(f"{name}: {answer}", flush=True)
        return value["job_id"]
    feature = launch("ext_smrt_features", "local", ["features"], list(pilots.values()), gpu=True, array="1-5", hours=72)
    reference = launch("ext_smrtnet", "local", ["reference"], [feature])
    workers = {}
    for method in METHODS:
        workers[method] = launch(f"ext_{method}", method, ["worker", "--method", method],
            [pilots[method]], gpu=True, array="1-3", hours=168)
    scorers = []
    for method in METHODS:
        scorers.append(launch(f"ext_{method}_score", method, ["score", "--method", method],
            [workers[method], feature], gpu=True, array="1-3", hours=48))
    launch("ext_collect", "local", ["collect"], [reference,*scorers])


if __name__ == "__main__":
    main()
