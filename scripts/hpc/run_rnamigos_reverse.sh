#!/usr/bin/env bash
set -euo pipefail
repo_root="${SMRTNET_ROOT:-$PWD}"
other_root="${RNA_RETRIEVAL_ROOT:-$(dirname -- "$repo_root")/rna-retrieval}"
experiment_root="${RNAMIGOS_ROOT:-$repo_root/retrieval/runs/rnamigos_reverse_20261117}"
export PYTHONPATH="$repo_root:$other_root/src:$experiment_root/source:$repo_root/retrieval/runs/comparator_cv_20261109/sources/rnafm:$repo_root/retrieval/runs/comparator_cv_20261109/sources/rhofold"
export LD_LIBRARY_PATH="$other_root/.model-runtime/system-libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS="${NSLOTS:-2}" MKL_NUM_THREADS="${NSLOTS:-2}" OPENBLAS_NUM_THREADS="${NSLOTS:-2}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 DGLBACKEND=pytorch
export MPLCONFIGDIR="$experiment_root/cache/matplotlib" XDG_CACHE_HOME="$experiment_root/cache"
export TORCH_HOME="$other_root/.smartbind-runtime/cache/torch"
mode="${1:?reverse, setup, native}";shift
cd "$repo_root"
python_path="$repo_root/.venv-local/bin/python"
if [[ "$mode" == native || "$mode" == cv ]];then python_path="$experiment_root/runtime/bin/python";fi
if [[ "$mode" == predict ]];then python_path="$repo_root/retrieval/runs/comparator_cv_20261109/runtime/gerna/bin/python";fi
if [[ -n "${SGE_HGR_TASK_gpu:-${SGE_HGR_gpu:-}}" && -z "${CUDA_VISIBLE_DEVICES:-}" ]];then export CUDA_VISIBLE_DEVICES=0;fi
if [[ "$mode" == reverse ]];then
    exec "$python_path" -u -m retrieval.reverse_retrieval "$@" --root "$experiment_root"
elif [[ "$mode" == setup ]];then
    exec "$python_path" -u -m retrieval.rnamigos_setup "$@" --root "$experiment_root"
elif [[ "$mode" == predict ]];then
    exec "$python_path" -u -m retrieval.rnamigos_predict "$@" --root "$experiment_root"
elif [[ "$mode" == cv ]];then
    exec "$python_path" -u -m retrieval.rnamigos_cv "$@" --root "$experiment_root"
else
    exec "$python_path" -u -m retrieval.rnamigos_native "$@" --root "$experiment_root"
fi
