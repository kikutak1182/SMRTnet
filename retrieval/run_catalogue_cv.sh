#!/usr/bin/env bash
set -euo pipefail
repo="${SGE_O_WORKDIR:?Submit from the repository with qsub -cwd}"
other="$(dirname -- "$repo")/rna-retrieval"
runtime="$other/.model-runtime"
comparators="$repo/retrieval/runs/comparator_cv_20261109"
export PYTHONPATH="$repo:$other/src:$other/scripts:$other/third_party/SMARTBind:$comparators/sources/rnafm"
export LD_LIBRARY_PATH="$runtime/system-libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS="${NSLOTS:-2}" MKL_NUM_THREADS="${NSLOTS:-2}" OPENBLAS_NUM_THREADS="${NSLOTS:-2}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONUTF8=1 DGLBACKEND=pytorch
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
export TORCH_HOME="$other/.smartbind-runtime/cache/torch"
export HF_HOME="$runtime/cache/huggingface"
export MPLCONFIGDIR="${TMPDIR:-/tmp}/smrtnet-catalogue-cv-mpl"
cd "$repo"
python="$repo/.venv-local/bin/python"
if [[ "$1" != collect ]]; then
    assigned_gpu="${SGE_HGR_TASK_gpu:-${SGE_HGR_gpu:-}}"
    [[ "$assigned_gpu" =~ ^[0-9]+$ ]] || { echo 'Expected exactly one assigned GPU' >&2; exit 1; }
    export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
    case "$2" in
        smrtnet) python="$runtime/venv/bin/python" ;;
        smartbind) python="$other/.smartbind-runtime/venv/bin/python" ;;
        rnasmol|deeprna) python="$comparators/runtime/$2/bin/python" ;;
    esac
fi
exec "$python" -u -m retrieval.catalogue_cv "$@"
