#!/usr/bin/env bash
set -euo pipefail
cd "${SGE_O_WORKDIR:?Submit with qsub -cwd}"
export PYTHONPATH="$PWD:$PWD/../rna-retrieval/src"
export LD_LIBRARY_PATH="$PWD/../rna-retrieval/.model-runtime/system-libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS="${NSLOTS:-2}" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
if [[ "$1" == train ]]; then
    gpu="${SGE_HGR_TASK_gpu:-${SGE_HGR_gpu:-}}"
    [[ "$gpu" =~ ^[0-9]+$ ]] || exit 2
    export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
    shift
    exec .venv-local/bin/python -u -m retrieval.dual_landmark_cv --fold "${SGE_TASK_ID:?}" "$@"
fi
exec .venv-local/bin/python -u -m retrieval.dual_report "$@"
