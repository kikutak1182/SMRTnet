#!/usr/bin/env bash
set -euo pipefail
cd "${SGE_O_WORKDIR:?Submit from repository with qsub -cwd}"
export LD_LIBRARY_PATH="$PWD/../rna-retrieval/.model-runtime/system-libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS="${NSLOTS:-2}" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
gpu="${SGE_HGR_TASK_gpu:-${SGE_HGR_gpu:-}}"
[[ "$gpu" =~ ^[0-9]+$ ]] || exit 2
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-$gpu}"
exec .venv-local/bin/python -u -m retrieval.dual_refine --fold "${SGE_TASK_ID:?}" "$@"
