#!/usr/bin/env bash
# Site-specific AGE submission: one GPU, two CPUs, 16 GB total requested RAM.
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
run_name="${CV1_RUN_NAME:-cv1_baseline_seed42}"
if [[ ! "$run_name" =~ ^[a-zA-Z0-9_-]+$ ]]; then
    echo "CV1_RUN_NAME must contain only letters, digits, underscores or hyphens" >&2
    exit 1
fi
run_dir="$repo_root/retrieval/runs/$run_name"
log_dir="$repo_root/retrieval/runs/joblogs"
if [[ -e "$run_dir" || -e "$log_dir/$run_name.jobid" ]]; then
    echo "Experiment already exists: $run_name; choose a new CV1_RUN_NAME" >&2
    exit 1
fi
mkdir -p "$log_dir"
# The site's submission verifier requires h_vmem and mem_req, lowercase g.
job_id=$(qsub -terse -N "smrtnet_$run_name" -q fsmall -pe OpenMP 2 \
    -l gpu=1,mem_req=8g,h_vmem=8g,h_rt=02:00:00 \
    -cwd -j y -o "$log_dir/$run_name.log" \
    -v "SMRTNET_ROOT=$repo_root,RNA_RETRIEVAL_ROOT=${RNA_RETRIEVAL_ROOT:-$(dirname -- "$repo_root")/rna-retrieval},CV1_TRAINING_SCRIPT=${CV1_TRAINING_SCRIPT:-cv1_baseline.py}" \
    "$repo_root/retrieval/run_cv1_baseline.sh" --output-dir "$run_dir" "$@")
printf '%s\n' "$job_id" > "$log_dir/$run_name.jobid"
printf 'Submitted job %s\nLog: %s\nResults: %s\n' "$job_id" "$log_dir/$run_name.log" "$run_dir"
