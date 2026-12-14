#!/usr/bin/env bash
set -euo pipefail
repo_root="${SMRTNET_ROOT:-/home/kikutakyohei/SMRTnet}"
scale_root="${SCALE_ROOT:-$repo_root/retrieval/runs/real_rna_scale_20261117}"
other_root="$(dirname -- "$repo_root")/rna-retrieval"
mode="${1:?module required}";shift
export PYTHONPATH="$repo_root:$other_root/src:$other_root/scripts:$other_root/third_party/SMARTBind:$repo_root/retrieval/runs/comparator_cv_20261109/sources/rnafm"
export LD_LIBRARY_PATH="$other_root/.model-runtime/system-libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS="${NSLOTS:-2}" MKL_NUM_THREADS="${NSLOTS:-2}" OPENBLAS_NUM_THREADS="${NSLOTS:-2}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 DGLBACKEND=pytorch HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HOME="$scale_root/cache/huggingface" MPLCONFIGDIR="$scale_root/cache/matplotlib" XDG_CACHE_HOME="$scale_root/cache"
export PATH="/opt/age/bin/lx-amd64:/home/condauser/miniforge3/envs/prokka-1.14.5/bin:$PATH"
if [[ -n "${SGE_HGR_TASK_gpu:-${SGE_HGR_gpu:-}}" && -z "${CUDA_VISIBLE_DEVICES:-}" ]];then export CUDA_VISIBLE_DEVICES=0;fi
printf 'job=%s task=%s host=%s module=%s gpu=%s\n' "${JOB_ID:-none}" "${SGE_TASK_ID:-undefined}" "$(hostname)" "$mode" "${CUDA_VISIBLE_DEVICES:-none}"
cd "$repo_root"
python_path="$repo_root/.venv-local/bin/python"
if [[ "${SCALE_RUNTIME:-local}" == smartbind ]];then
    python_path="$other_root/.smartbind-runtime/venv/bin/python"
elif [[ "${SCALE_RUNTIME:-local}" == rnasmol || "${SCALE_RUNTIME:-local}" == deeprna ]];then
    python_path="$repo_root/retrieval/runs/comparator_cv_20261109/runtime/$SCALE_RUNTIME/bin/python"
fi
export TORCH_HOME="$other_root/.smartbind-runtime/cache/torch"
exec "$python_path" -u -m "retrieval.rna_scale_$mode" "$@" --root "$scale_root"
