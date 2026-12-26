#!/bin/bash
set -euo pipefail
cd "${SGE_O_WORKDIR:-$PWD}"
export PYTHONPATH="$PWD:$PWD/../rna-retrieval/src"
export LD_LIBRARY_PATH="$PWD/../rna-retrieval/.model-runtime/system-libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 DGLBACKEND=pytorch TOKENIZERS_PARALLELISM=false
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
if [[ "$1" == backbone || "$1" == replay ]]; then
    gpu="${SGE_HGR_TASK_gpu:-${SGE_HGR_gpu:-}}"
    export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-${gpu:?GPU allocation required}}"
else
    export CUDA_VISIBLE_DEVICES=""
fi
exec .venv-local/bin/python -u -m experiments.library_expansion.run "$@"
