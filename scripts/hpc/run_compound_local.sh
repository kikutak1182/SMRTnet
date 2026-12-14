#!/usr/bin/env bash
set -euo pipefail
repo_root="${SMRTNET_ROOT:?SMRTNET_ROOT is required}"
runtime_root="$(dirname -- "$repo_root")/rna-retrieval/.model-runtime"
export PYTHONPATH="$(dirname -- "$repo_root")/rna-retrieval/src:$repo_root"
export LD_LIBRARY_PATH="$runtime_root/system-libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export DGLBACKEND=pytorch PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${NSLOTS:-2}" MKL_NUM_THREADS="${NSLOTS:-2}" OPENBLAS_NUM_THREADS="${NSLOTS:-2}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HOME="$repo_root/retrieval/runs/runtime_cache/huggingface" MPLCONFIGDIR="$repo_root/retrieval/runs/runtime_cache/matplotlib"
if [[ "${1:-}" == worker || "${1:-}" == extract ]]; then
    assigned_gpu="${SGE_HGR_TASK_gpu:-${SGE_HGR_gpu:-}}"
    [[ "$assigned_gpu" =~ ^[0-9]+$ ]] || { echo 'Expected one assigned GPU' >&2; exit 1; }
    export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
    printf 'job=%s task=%s host=%s assigned=%s visible=%s\n' "$JOB_ID" "$SGE_TASK_ID" "$(hostname)" "$assigned_gpu" "$CUDA_VISIBLE_DEVICES"
fi
cd "$repo_root"
exec "$repo_root/.venv-local/bin/python" -u -m retrieval.compound_local_experiment "$@"
