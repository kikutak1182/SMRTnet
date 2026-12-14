#!/usr/bin/env bash
set -euo pipefail
repo_root="${SGE_O_WORKDIR:-$(pwd)}"
other_root="$(dirname -- "$repo_root")/rna-retrieval"
export PYTHONPATH="$repo_root:$other_root/src"
export LD_LIBRARY_PATH="$other_root/.model-runtime/system-libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS="${NSLOTS:-2}" MKL_NUM_THREADS="${NSLOTS:-2}" OPENBLAS_NUM_THREADS="${NSLOTS:-2}"
export PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1 DGLBACKEND=pytorch HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HOME="$other_root/.model-runtime/cache/huggingface" MPLCONFIGDIR="${TMPDIR:-/tmp}/smrtnet-thesis-mpl"
cd "$repo_root"
if [[ "${1:-}" == figures ]]; then
    shift
    exec .venv-local/bin/python -u -m retrieval.build_thesis_figures "$@"
fi
python_path="$repo_root/.venv-local/bin/python"
comparator_root="$repo_root/retrieval/runs/comparator_cv_20261109"
rnamigos_root="$repo_root/retrieval/runs/rnamigos_reverse_20261117"
export TORCH_HOME="$other_root/.smartbind-runtime/cache/torch"
case "${1:-}" in
    smartbind)
        python_path="$other_root/.smartbind-runtime/venv/bin/python"
        export PYTHONPATH="$PYTHONPATH:$other_root/scripts:$other_root/third_party/SMARTBind"
        ;;
    rnasmol|deeprna)
        python_path="$comparator_root/runtime/$1/bin/python"
        ;;
    rnamigos)
        python_path="$rnamigos_root/runtime/bin/python"
        export PYTHONPATH="$PYTHONPATH:$rnamigos_root/source"
        ;;
esac
exec "$python_path" -u -m retrieval.thesis_search_benchmark "$@"
