#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
job_script="${1:-}"
if [[ ! "$job_script" =~ ^(run|submit)_[a-z0-9_]+\.sh$ ]] ||
    [[ ! -f "$repo_root/retrieval/$job_script" ]]; then
    printf 'Usage: bash scripts/hpc/launch.sh run_NAME.sh [arguments...]\n' >&2
    exit 2
fi
shift
export SMRTNET_ROOT="$repo_root"
cd "$repo_root"
exec bash "$repo_root/retrieval/$job_script" "$@"
