#!/usr/bin/env bash
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
output="$(realpath -- "${1:?Specify prepared output}")"
queue="${2:-h.q}"
[[ -f "$output/protocol.json" && ! -e "$output/jobs.json" && ! -e "$output/joblogs/priority1.jobid" ]]
hold=()
for spec in priority1:30 priority2:45 priority3:15; do
    stage="${spec%:*}"
    count="${spec#*:}"
    job=$(qsub -terse -N "C200_$stage" -q "$queue" -pe OpenMP 2 \
        -l gpu=1,mem_req=16g,h_vmem=16g,h_rt=02:00:00 -t "1-$count" -tc 2 "${hold[@]}" \
        -cwd -j y -o "$output/joblogs/" -v "SMRTNET_ROOT=$repo_root" \
        "$repo_root/retrieval/run_local_c_ablations.sh" worker --stage "$stage" --output "$output")
    printf '%s\n' "$job" > "$output/joblogs/$stage.jobid"
    hold=(-hold_jid "${job%%.*}")
    printf '%s: %s\n' "$stage" "$job"
done
collect=$(qsub -terse -N C200_collect -q tsmall -pe OpenMP 2 \
    -l mem_req=8g,h_vmem=8g,h_rt=01:00:00 "${hold[@]}" \
    -cwd -j y -o "$output/joblogs/collect.log" -v "SMRTNET_ROOT=$repo_root" \
    "$repo_root/retrieval/run_local_c_ablations.sh" collect --output "$output")
printf '%s\n' "$collect" > "$output/joblogs/collect.jobid"
"$repo_root/.venv-local/bin/python" - "$output" "$queue" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1])
jobs={s:(p/'joblogs'/f'{s}.jobid').read_text().strip() for s in ('priority1','priority2','priority3','collect')}
(p/'jobs.json').write_text(json.dumps(dict(jobs=jobs,queue=sys.argv[2],max_concurrent_gpus=2,new_models=90),indent=2)+'\n')
PY
printf 'Dependent collection: %s\nOutput: %s\n' "$collect" "$output"
