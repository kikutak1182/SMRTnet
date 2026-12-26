#!/usr/bin/env bash
set -euo pipefail
cd "${SGE_O_WORKDIR:?Submit from SMRTnet with qsub -cwd}"
export PYTHONPATH="$PWD:$PWD/../rna-retrieval/src"
export LD_LIBRARY_PATH="$PWD/../rna-retrieval/.model-runtime/system-libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1
export OMP_NUM_THREADS="${NSLOTS:-1}" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
stage="$1"
shift
if [[ "$stage" == control ]]; then
    gpu="${SGE_HGR_TASK_gpu:-${SGE_HGR_gpu:-}}"
    [[ "$gpu" =~ ^[0-9]+$ ]] || { echo "One scheduled GPU required" >&2; exit 1; }
    export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
fi
case "$stage" in
  prior|cv|control) exec .venv-local/bin/python -u -m "retrieval.multiview_$stage" --fold "${SGE_TASK_ID:?}" "$@" ;;
  report) exec .venv-local/bin/python -u -m retrieval.multiview_report "$@" ;;
  *) echo "Expected prior, cv, control or report" >&2; exit 2 ;;
esac
