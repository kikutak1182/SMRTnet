#!/usr/bin/env bash
set -euo pipefail
repo="${SGE_O_WORKDIR:?Submit from the repository with qsub -cwd}"
other="$(dirname -- "$repo")/rna-retrieval"
export PYTHONPATH="$repo:$other/src"
export LD_LIBRARY_PATH="$other/.model-runtime/system-libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS="${NSLOTS:-2}" MKL_NUM_THREADS="${NSLOTS:-2}" OPENBLAS_NUM_THREADS="${NSLOTS:-2}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 DGLBACKEND=pytorch
export MPLCONFIGDIR="$repo/retrieval/runs/runtime_cache/matplotlib"
if [[ "${1:-}" == pilot || "${1:-}" == train ]]; then
    assigned_gpu="${SGE_HGR_TASK_gpu:-${SGE_HGR_gpu:-}}"
    [[ "$assigned_gpu" =~ ^[0-9]+$ ]] || { echo 'Expected exactly one assigned GPU' >&2; exit 1; }
    export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
fi
cd "$repo"
exec .venv-local/bin/python -u -m retrieval.rna_fusion_cv "$@"
