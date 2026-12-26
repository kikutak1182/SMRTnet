#!/usr/bin/env bash
set -euo pipefail
cd "${SGE_O_WORKDIR:?Submit with qsub -cwd from SMRTnet}"
other="$(dirname "$PWD")/rna-retrieval"
export PYTHONPATH="$PWD:$other/src"
export LD_LIBRARY_PATH="$other/.model-runtime/system-libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 DGLBACKEND=pytorch
export OMP_NUM_THREADS="${NSLOTS:-2}" MKL_NUM_THREADS="${NSLOTS:-2}" OPENBLAS_NUM_THREADS="${NSLOTS:-2}"
export MPLCONFIGDIR="$PWD/retrieval/runs/runtime_cache/matplotlib"
if [[ "$1" == train || "$1" == pilot ]]; then
    gpu="${SGE_HGR_TASK_gpu:-${SGE_HGR_gpu:-}}"
    [[ "$gpu" =~ ^[0-9]+$ ]] || { echo "One scheduled GPU required" >&2; exit 1; }
    export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
fi
exec .venv-local/bin/python -u -m retrieval.bidirectional_cv "$@"
