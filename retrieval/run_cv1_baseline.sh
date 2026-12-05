#!/usr/bin/env bash
set -euo pipefail

# qsub executes a copy of this script from its spool directory.
repo_root="${SMRTNET_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
retrieval_repo="${RNA_RETRIEVAL_ROOT:-$(dirname -- "$repo_root")/rna-retrieval}"
runtime_root="$retrieval_repo/.model-runtime"
model_python="$runtime_root/venv/bin/python"
if [[ ! -x "$model_python" || ! -d "$retrieval_repo/src/rna_retrieval" ]]; then
    echo "Retrieval runtime/source missing under $retrieval_repo" >&2
    exit 1
fi
export PYTHONPATH="$retrieval_repo/src:$repo_root"
export LD_LIBRARY_PATH="$runtime_root/system-libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export DGLBACKEND=pytorch
export OMP_NUM_THREADS="${NSLOTS:-2}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
# Keep mutable caches inside this project, including on compute nodes.
export HF_HOME="$repo_root/retrieval/runs/runtime_cache/huggingface"
export MPLCONFIGDIR="$repo_root/retrieval/runs/runtime_cache/matplotlib"
export PYTHONDONTWRITEBYTECODE=1

# AGE exposes assigned GPU IDs but does not set CUDA_VISIBLE_DEVICES here.
# Hide all GPUs except the one assigned to this job before importing torch.
if [[ -n "${JOB_ID:-}" ]]; then
    assigned_gpu="${SGE_HGR_TASK_gpu:-${SGE_HGR_gpu:-}}"
    if [[ ! "$assigned_gpu" =~ ^[0-9]+$ ]]; then
        echo "Expected one assigned GPU ID, received: $assigned_gpu" >&2
        exit 1
    fi
    export CUDA_VISIBLE_DEVICES="$assigned_gpu"
    printf 'JOB_ID=%s assigned GPU=%s visible as cuda:0\n' "$JOB_ID" "$assigned_gpu"
fi

training_script="${CV1_TRAINING_SCRIPT:-cv1_baseline.py}"
case "$training_script" in
    cv1_baseline.py|cv1_step2.py|cv1_step3.py|cv1_step4.py|cv1_terminal_continue.py|cv1_search_objectives.py) ;;
    *) echo "Unknown CV1 training script: $training_script" >&2; exit 1 ;;
esac
exec "$model_python" -u "$repo_root/retrieval/$training_script" "$@"
