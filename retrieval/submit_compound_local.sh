#!/usr/bin/env bash
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
output="$(realpath -- "${1:?Specify prepared experiment directory}")"
[[ -f "$output/protocol.json" && ! -e "$output/joblogs/extract.jobid" ]]
extract=$(qsub -terse -N comp_local_atoms -q tsmall -l 'h=tn4.spatialomics.local|tn6.spatialomics.local' \
    -pe OpenMP 2 -l gpu=1,mem_req=16g,h_vmem=16g,h_rt=01:00:00 -t 1-5 -tc 2 \
    -cwd -j y -o "$output/joblogs/" -v "SMRTNET_ROOT=$repo_root" \
    "$repo_root/retrieval/run_compound_local.sh" extract --output "$output")
printf '%s\n' "$extract" > "$output/joblogs/extract.jobid"
train=$(qsub -terse -N comp_local_train -q tsmall -l 'h=tn4.spatialomics.local|tn6.spatialomics.local' \
    -pe OpenMP 2 -l gpu=1,mem_req=16g,h_vmem=16g,h_rt=02:00:00 -t 1-75 -tc 2 -hold_jid "${extract%%.*}" \
    -cwd -j y -o "$output/joblogs/" -v "SMRTNET_ROOT=$repo_root" \
    "$repo_root/retrieval/run_compound_local.sh" worker --output "$output")
printf '%s\n' "$train" > "$output/joblogs/training.jobid"
collect=$(qsub -terse -N comp_local_collect -q tsmall -pe OpenMP 2 \
    -l mem_req=8g,h_vmem=8g,h_rt=01:00:00 -hold_jid "${train%%.*}" \
    -cwd -j y -o "$output/joblogs/collect.log" -v "SMRTNET_ROOT=$repo_root" \
    "$repo_root/retrieval/run_compound_local.sh" collect --output "$output")
printf '%s\n' "$collect" > "$output/joblogs/collect.jobid"
"$repo_root/.venv-local/bin/python" - "$output" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1])
jobs={k:(p/'joblogs'/v).read_text().strip() for k,v in [('extract','extract.jobid'),('training','training.jobid'),('collect','collect.jobid')]}
(p/'jobs.json').write_text(json.dumps(dict(jobs=jobs,hosts=['tn4','tn6'],max_concurrent_gpus=2,new_models=75),indent=2)+'\n')
print(json.dumps(jobs))
PY
