#!/usr/bin/env bash
set -euo pipefail
repo="${SGE_O_WORKDIR:?Submit from the repository with qsub -cwd}"
other="$(dirname -- "$repo")/rna-retrieval"
export PYTHONPATH="$repo:$other/src"
export LD_LIBRARY_PATH="$other/.model-runtime/system-libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS="${NSLOTS:-2}" MKL_NUM_THREADS="${NSLOTS:-2}" OPENBLAS_NUM_THREADS="${NSLOTS:-2}"
export PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1 DGLBACKEND=pytorch
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
printf 'job=%s host=%s visible_gpu=%s\n' "${JOB_ID:?Expected SGE job}" "$(hostname)" "$CUDA_VISIBLE_DEVICES"
cd "$repo"
exec "$repo/.venv-local/bin/python" -u -m experiments.real_rna_search.evaluate_recall run --root "$1"
