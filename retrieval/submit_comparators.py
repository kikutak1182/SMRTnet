"""Submit bounded comparator stages, recording exact qsub commands and job IDs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import time

from retrieval.comparator_experiment import DEFAULT_ROOT, REPO, dump


def submit(root, name, runtime, arguments, memory, *, gpu=False, holds=(), array=False, hours=1):
    jobs_path = root / "jobs.json"
    jobs = json.loads(jobs_path.read_text()) if jobs_path.exists() else []
    serial = len(jobs) + 1
    name = f"{name}_{serial}"
    resources = f"mem_req={memory}g,h_vmem=32g,h_rt={hours:02d}:00:00"
    if gpu:
        resources += ",gpu=1"
    command = ["qsub", "-terse", "-N", name, "-q", "h.q" if gpu else "tsmall",
        "-pe", "OpenMP", "2", "-l", resources, "-cwd", "-j", "y",
        "-o", str(root / "logs" / (name + (".$TASK_ID.log" if array else ".log"))),
        "-v", f"SMRTNET_ROOT={REPO},COMPARATOR_ROOT={root}"]
    if holds:
        command += ["-hold_jid", ",".join(holds)]
    if array:
        command += ["-t", "1-15", "-tc", "1"]
    command += [str(REPO / "retrieval/run_comparator.sh"), runtime, *arguments]
    answer = subprocess.check_output(command, text=True).strip()
    job_id = answer.split(".")[0]
    jobs.append(dict(name=name, job_id=job_id, submitted_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        qsub_response=answer, command=command, holds=list(holds), gpu=gpu, array=array,
        slots=2, memory_per_slot_gib=memory, virtual_limit_per_slot_gib=32, hours=hours,
        concurrent_array_tasks=1 if array else None))
    dump(jobs_path, jobs)
    print(f"{name}: {answer}", flush=True)
    return job_id


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["cpu", "gpu", "train", "gerna"])
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--holds", nargs="*", default=[])
    parser.add_argument("--method", choices=["rnasmol", "deeprna"])
    args = parser.parse_args()
    root = args.root.resolve()
    if args.stage == "cpu":
        prep = submit(root, "cmp_prepare", "rnasmol", ["prepare"], 4, holds=args.holds)
        for method in ("rnasmol", "deeprna"):
            submit(root, f"cmp_{method}_cpu", method, ["pilot", "--method", method, "--device", "cpu"], 8, holds=[prep])
    elif args.stage == "gpu":
        for method in ("rnasmol", "deeprna"):
            submit(root, f"cmp_{method}_gpu", method, ["pilot", "--method", method, "--device", "cuda"],
                   8, gpu=True, holds=args.holds)
    elif args.stage == "train":
        methods = [args.method] if args.method else ["rnasmol", "deeprna"]
        for method in methods:
            pilot = json.loads((root / method / "gpu_pilot.json").read_text())
            if pilot["status"] != "passed":
                raise ValueError(f"{method}: GPU pilot has not passed")
            submit(root, f"cmp_{method}_cv", method, ["train", "--method", method], 8,
                   gpu=True, holds=args.holds, array=True, hours=168)
    else:
        submit(root, "cmp_gerna_pilot", "gerna", ["--device", "cuda"], 16,
               gpu=True, holds=args.holds, hours=4)


if __name__ == "__main__":
    main()
