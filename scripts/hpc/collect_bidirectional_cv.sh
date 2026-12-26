#!/usr/bin/env bash
set -euo pipefail
cd "${SGE_O_WORKDIR:?Submit from SMRTnet}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export LD_LIBRARY_PATH="$PWD/../rna-retrieval/.model-runtime/system-libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
.venv-local/bin/python -u -m retrieval.bidirectional_report "$@"
exec .venv-local/bin/python -u -m retrieval.bidirectional_diagnostics "$@"
