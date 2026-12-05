#!/usr/bin/env bash
set -euo pipefail
repo_root="${SMRTNET_ROOT:-/home/kikutakyohei/SMRTnet}"
experiment_root="${COMPARATOR_ROOT:-$repo_root/retrieval/runs/comparator_cv_20261109}"
runtime_method="${1:?runtime: rnasmol, deeprna, or gerna}"
shift
export PYTHONPATH="$repo_root:$experiment_root/sources/rnafm:$experiment_root/sources/rhofold"
export LD_LIBRARY_PATH="/home/kikutakyohei/rna-retrieval/.model-runtime/system-libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS="${NSLOTS:-2}" MKL_NUM_THREADS="${NSLOTS:-2}" OPENBLAS_NUM_THREADS="${NSLOTS:-2}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export MPLCONFIGDIR="$experiment_root/runtime/cache/matplotlib" HF_HOME="$experiment_root/runtime/cache/huggingface"
export XDG_CACHE_HOME="$experiment_root/runtime/cache" TORCH_HOME="$experiment_root/runtime/cache/torch"
export PATH="/opt/age/bin/lx-amd64:/home/condauser/miniforge3/envs/prokka-1.14.5/bin:$PATH"
if [[ -n "${SGE_HGR_TASK_gpu:-${SGE_HGR_gpu:-}}" && -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    export CUDA_VISIBLE_DEVICES=0
fi
printf 'job=%s task=%s host=%s slots=%s visible_gpu=%s\n' "${JOB_ID:-none}" "${SGE_TASK_ID:-none}" "$(hostname)" "${NSLOTS:-none}" "${CUDA_VISIBLE_DEVICES:-none}"
cd "$repo_root"
if [[ "$runtime_method" == downloader ]]; then
    exec "$experiment_root/runtime/rnasmol/bin/python" -u -m retrieval.download_comparator_weights --root "$experiment_root" "$@"
fi
if [[ "$runtime_method" == collector || "$runtime_method" == advance ]]; then
    args=()
    [[ "$runtime_method" != advance ]] || args+=(--advance)
    exec "$experiment_root/runtime/rnasmol/bin/python" -u -m retrieval.collect_comparators --root "$experiment_root" "${args[@]}" "$@"
fi
if [[ "$runtime_method" == gerna ]]; then
    exec "$experiment_root/runtime/gerna/bin/python" -u -m retrieval.comparator_gerna --root "$experiment_root" "$@"
fi
exec "$experiment_root/runtime/$runtime_method/bin/python" -u -m retrieval.comparator_experiment "$@" --root "$experiment_root"
