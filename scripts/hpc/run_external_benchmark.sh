#!/usr/bin/env bash
set -euo pipefail
repo_root="${SMRTNET_ROOT:-/home/kikutakyohei/SMRTnet}"
experiment_root="${EXTERNAL_ROOT:-$repo_root/retrieval/runs/external_benchmark_20261117_r2}"
other_root="$(dirname -- "$repo_root")/rna-retrieval"
comparator_root="$repo_root/retrieval/runs/comparator_cv_20261109"
runtime_method="${1:?runtime required}"
shift
export PYTHONPATH="$repo_root:$other_root/src:$other_root/third_party/SMARTBind:$other_root/scripts:$comparator_root/sources/rnafm"
export LD_LIBRARY_PATH="$other_root/.model-runtime/system-libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS="${NSLOTS:-2}" MKL_NUM_THREADS="${NSLOTS:-2}" OPENBLAS_NUM_THREADS="${NSLOTS:-2}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 DGLBACKEND=pytorch
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled WANDB_DISABLED=true
export HF_HOME="$experiment_root/runtime/cache/huggingface"
export MPLCONFIGDIR="$experiment_root/runtime/cache/matplotlib"
export XDG_CACHE_HOME="$experiment_root/runtime/cache"
export TORCH_HOME="$other_root/.smartbind-runtime/cache/torch"
export PATH="/opt/age/bin/lx-amd64:/home/condauser/miniforge3/envs/prokka-1.14.5/bin:$PATH"
if [[ -n "${SGE_HGR_TASK_gpu:-${SGE_HGR_gpu:-}}" && -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    export CUDA_VISIBLE_DEVICES=0
fi
python_path="$repo_root/.venv-local/bin/python"
if [[ "$runtime_method" == smartbind ]]; then
    python_path="$other_root/.smartbind-runtime/venv/bin/python"
elif [[ "$runtime_method" == rnasmol || "$runtime_method" == deeprna ]]; then
    python_path="$comparator_root/runtime/$runtime_method/bin/python"
elif [[ "$runtime_method" != local && "$runtime_method" != model_c ]]; then
    echo "Unknown runtime: $runtime_method" >&2
    exit 2
fi
printf 'job=%s task=%s host=%s runtime=%s visible_gpu=%s\n' "${JOB_ID:-none}" "${SGE_TASK_ID:-none}" "$(hostname)" "$runtime_method" "${CUDA_VISIBLE_DEVICES:-none}"
cd "$repo_root"
exec "$python_path" -u -m retrieval.external_benchmark "$@" --root "$experiment_root"
