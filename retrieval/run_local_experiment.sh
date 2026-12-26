#!/usr/bin/env bash
set -euo pipefail
repo_root="${SMRTNET_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
retrieval_repo="${RNA_RETRIEVAL_ROOT:-$(dirname -- "$repo_root")/rna-retrieval}"
runtime_root="${SMRTNET_RUNTIME_ROOT:-$retrieval_repo/.model-runtime}"
local_env="${SMRTNET_LOCAL_VENV:-$repo_root/.venv-local}"
local_python="$local_env/bin/python"
if [[ ! -x "$local_python" || ! -f "$retrieval_repo/src/rna_retrieval/__init__.py" ]]; then
    printf 'RiboGraph environment or rna-retrieval source is missing. See environments/README.md.\n' >&2
    exit 1
fi
export PYTHONPATH="$retrieval_repo/src:$repo_root"
export LD_LIBRARY_PATH="$runtime_root/system-libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export DGLBACKEND=pytorch OMP_NUM_THREADS="${NSLOTS:-2}" MKL_NUM_THREADS="${NSLOTS:-2}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export HF_HOME="${HF_HOME:-$repo_root/retrieval/runs/runtime_cache/huggingface}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$repo_root/retrieval/runs/runtime_cache/matplotlib}"
if [[ -n "${JOB_ID:-}" ]]; then
    assigned_gpu="${SGE_HGR_TASK_gpu:-${SGE_HGR_gpu:-}}"
    [[ "$assigned_gpu" =~ ^[0-9]+$ ]] || { echo "Missing assigned GPU" >&2; exit 1; }
    # The site's starter now maps assigned devices to logical indices. Preserve
    # its mapping rather than applying a physical ID a second time.
    if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
        # GPU jobs run in a device-filtered container; the one assigned device
        # is logical 0 even in queues without a starter_method.
        export CUDA_VISIBLE_DEVICES=0
    fi
    printf 'job=%s assigned=%s visible=%s host=%s\n' "$JOB_ID" "$assigned_gpu" "$CUDA_VISIBLE_DEVICES" "$(hostname)"
fi
cd "$repo_root"
exec "$local_python" -u -m retrieval.local_experiment "$@"
