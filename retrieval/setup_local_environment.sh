#!/usr/bin/env bash
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
runtime_root="${SMRTNET_RUNTIME_ROOT:-$(dirname -- "$repo_root")/rna-retrieval/.model-runtime}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-/tmp/smrtnet-local-uv}"
if [[ ! -x "$repo_root/.venv-local/bin/python" ]]; then
    uv venv --python "$runtime_root/venv/bin/python" "$repo_root/.venv-local"
fi
site_path=$("$repo_root/.venv-local/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
runtime_site=$("$runtime_root/venv/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
printf '%s\n' "$runtime_site" > "$site_path/smrtnet-runtime.pth"
uv pip install --python "$repo_root/.venv-local/bin/python" -r "$repo_root/retrieval/requirements-local.txt"
export PYTHONPATH="$(dirname -- "$repo_root")/rna-retrieval/src:$repo_root"
export LD_LIBRARY_PATH="$runtime_root/system-libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
"$repo_root/.venv-local/bin/python" -c 'from pathlib import Path; from rna_retrieval.runtime import check_requirements; import sys; check_requirements(Path(sys.argv[1]), installed=True)' "$repo_root/model_runtime/requirements.lock"
