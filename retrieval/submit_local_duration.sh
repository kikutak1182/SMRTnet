#!/usr/bin/env bash
# Prepare the protocol and run tests before invoking this script.
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
output="$(realpath -- "${1:?Specify the prepared experiment output directory}")"
queue="${2:-h.q}"
[[ -f "$output/protocol.json" && ! -e "$output/jobs.json" ]]
training_job=$(qsub -terse -N local200_ACE -q "$queue" -pe OpenMP 2 \
    -l gpu=1,mem_req=16g,h_vmem=16g,h_rt=02:00:00 -t 1-15 -tc 2 \
    -cwd -j y -o "$output/joblogs/" -v "SMRTNET_ROOT=$repo_root" \
    "$repo_root/retrieval/run_local_duration.sh" worker --output "$output")
training_id="${training_job%%.*}"
printf '%s\n' "$training_job" > "$output/joblogs/training.jobid"
collect_job=$(qsub -terse -N local200_collect -q tsmall -pe OpenMP 2 \
    -l mem_req=8g,h_vmem=8g,h_rt=01:00:00 -hold_jid "$training_id" \
    -cwd -j y -o "$output/joblogs/collect.log" -v "SMRTNET_ROOT=$repo_root" \
    "$repo_root/retrieval/run_local_duration.sh" collect --output "$output")
printf '%s\n' "$collect_job" > "$output/joblogs/collect.jobid"
"$repo_root/.venv-local/bin/python" - "$output" "$training_job" "$collect_job" "$queue" <<'PY'
import json, sys
from pathlib import Path
output, training, collect, queue = sys.argv[1:]
(Path(output) / 'jobs.json').write_text(json.dumps(dict(training=training, collect=collect,
    queue=queue, tasks=15, max_concurrent_gpus=2, conditions_per_task=3), indent=2)+'\n')
PY
printf 'Training: %s\nDependent collection: %s\nOutput: %s\n' "$training_job" "$collect_job" "$output"
