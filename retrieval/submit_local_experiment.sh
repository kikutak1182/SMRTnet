#!/usr/bin/env bash
# Usage: bash retrieval/submit_local_experiment.sh OUTPUT_ROOT [QUEUE] [GRAPH_CACHE]
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
output_root="${1:?Specify a new output directory}"
queue="${2:-tsmall}"
graph_cache="${3:-$repo_root/retrieval/runs/local_structure_audit/graphs.pt}"
[[ "$graph_cache" = /* ]] || graph_cache="$repo_root/$graph_cache"
[[ -f "$graph_cache" ]] || { echo "Missing graph cache: $graph_cache" >&2; exit 1; }
[[ "$output_root" = /* ]] || output_root="$repo_root/$output_root"
[[ ! -e "$output_root" ]] || { echo "Output already exists: $output_root" >&2; exit 1; }
mkdir -p "$output_root"
for fold in 1 2 3 4 5; do
    job=$(qsub -terse -N "smrtnet_local_cv$fold" -q "$queue" -pe OpenMP 2 \
        -l gpu=1,mem_req=16g,h_vmem=16g,h_rt=03:00:00 -cwd -j y \
        -o "$output_root/fold$fold.log" -v "SMRTNET_ROOT=$repo_root" \
        "$repo_root/retrieval/run_local_experiment.sh" --fold "$fold" \
        --graph-cache "$graph_cache" --output-dir "$output_root/fold$fold")
    printf '%s\t%s\n' "$fold" "$job" >> "$output_root/jobs.tsv"
    printf 'fold=%s job=%s\n' "$fold" "$job"
done
