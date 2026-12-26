#!/usr/bin/env bash
set -euo pipefail
cd "${SGE_O_WORKDIR:?Submit from root with qsub -cwd}"
export PYTHONPATH="$PWD:$PWD/../rna-retrieval/src"
export LD_LIBRARY_PATH="$PWD/../rna-retrieval/.model-runtime/system-libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
stage="$1"
shift
case "$stage" in
 pack) exec .venv-local/bin/python -u -m retrieval.dual_pack "$@" ;;
 report) exec .venv-local/bin/python -u -m retrieval.dual_report "$@" ;;
 *) echo 'Expected pack or report' >&2; exit 2 ;;
esac
