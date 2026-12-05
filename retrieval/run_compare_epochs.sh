#!/usr/bin/env bash
# Use the same Python, libraries and retrieval source as scripts/model_cli.sh.
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
retrieval_repo="${RNA_RETRIEVAL_ROOT:-$(dirname -- "$repo_root")/rna-retrieval}"
runtime_root="$retrieval_repo/.model-runtime"
model_python="$runtime_root/venv/bin/python"
if [[ ! -x "$model_python" || ! -d "$retrieval_repo/src/rna_retrieval" ]]; then
    echo "Retrieval runtime/source is missing under $retrieval_repo; set RNA_RETRIEVAL_ROOT." >&2
    exit 1
fi
export PYTHONPATH="$retrieval_repo/src"
export LD_LIBRARY_PATH="$runtime_root/system-libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export DGLBACKEND=pytorch
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HOME="$runtime_root/cache/huggingface"
export MPLCONFIGDIR="$runtime_root/cache/matplotlib"
export PYTHONDONTWRITEBYTECODE=1

exec "$model_python" "$repo_root/retrieval/compare_epochs.py" --retrieval-repo "$retrieval_repo" "$@"
