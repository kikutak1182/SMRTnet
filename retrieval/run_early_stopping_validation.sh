#!/usr/bin/env bash
set -euo pipefail
repo_root="${SMRTNET_ROOT:?}"
other_root="$(dirname -- "$repo_root")/rna-retrieval"
mode="${1:?}"
shift
export PYTHONPATH="$repo_root:$other_root/src:$other_root/third_party/SMARTBind"
export LD_LIBRARY_PATH="$other_root/.model-runtime/system-libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONDONTWRITEBYTECODE=1 DGLBACKEND=pytorch
export OMP_NUM_THREADS="${NSLOTS:-2}" MKL_NUM_THREADS="${NSLOTS:-2}" OPENBLAS_NUM_THREADS="${NSLOTS:-2}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled WANDB_DISABLED=true
export HF_HOME="$repo_root/retrieval/runs/runtime_cache/huggingface"
export TORCH_HOME="$other_root/.smartbind-runtime/cache/torch"
export MPLCONFIGDIR="$repo_root/retrieval/runs/runtime_cache/matplotlib"
python_path="$repo_root/.venv-local/bin/python"
if [[ "$mode" == worker-* ]]; then
    assigned_gpu="${SGE_HGR_TASK_gpu:-${SGE_HGR_gpu:-}}"
    [[ "$assigned_gpu" =~ ^[0-9]+$ ]] || { echo 'Expected one assigned GPU' >&2; exit 1; }
    # The scheduler's starter may expose the allocation as logical device 0.
    export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
fi
if [[ "$mode" == worker-smart ]]; then
    python_path="$other_root/.smartbind-runtime/venv/bin/python"
fi
cd "$repo_root"
exec "$python_path" -u -m retrieval.early_stopping_validation "$mode" "$@"
