#!/usr/bin/env bash
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
retrieval_repo="${RNA_RETRIEVAL_ROOT:-$(dirname -- "$repo_root")/rna-retrieval}"
runtime_root="${SMRTNET_RUNTIME_ROOT:-$retrieval_repo/.model-runtime}"
local_env="${SMRTNET_LOCAL_VENV:-$repo_root/.venv-local}"
runtime_python="$runtime_root/venv/bin/python"
local_python="$local_env/bin/python"
if [[ ! -x "$runtime_python" || ! -f "$retrieval_repo/src/rna_retrieval/__init__.py" ]]; then
    printf 'Model runtime or rna-retrieval source is missing. See environments/README.md.\n' >&2
    exit 1
fi
export UV_CACHE_DIR="${UV_CACHE_DIR:-/tmp/smrtnet-local-uv}"
if [[ ! -x "$local_python" ]]; then
    uv venv --python "$runtime_python" "$local_env"
fi
site_path=$("$local_python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
runtime_site=$("$runtime_python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
printf '%s\n' "$runtime_site" > "$site_path/smrtnet-runtime.pth"
uv pip install --python "$local_python" -r "$repo_root/retrieval/requirements-local.txt"
export PYTHONPATH="$retrieval_repo/src:$repo_root"
export LD_LIBRARY_PATH="$runtime_root/system-libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
"$local_python" -c 'from pathlib import Path; from rna_retrieval.runtime import check_requirements; import sys; check_requirements(Path(sys.argv[1]), installed=True)' "$repo_root/model_runtime/requirements.lock"
