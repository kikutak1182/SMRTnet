"""Inspect result files without loading models or using scheduler resources."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from retrieval.comparator_experiment import dump

REPO = Path(__file__).resolve().parents[1]
DEFAULT = REPO / 'retrieval/runs/rnamigos_reverse_20261117'


def status(root):
    def read(path):
        return json.loads(path.read_text()) if path.exists() else None

    prediction = list((root / 'predicted').glob('seq*/structure.json'))
    graphs = list((root / 'graphs').glob('seq*.json'))
    completed = list((root / 'cv').glob('fold*/seed*/summary.json'))
    logs = {f.name: [line for line in f.read_text(errors='replace').splitlines()
                     if 'Traceback (most recent call last)' in line or 'Error:' in line]
            for pattern in ('rnami_predict.o*', 'rnami_annotate.o*', 'rnami_cv.o*',
                            'rnami_verify.o*', 'rnami_collect.o*', 'rnami_public_ref.o*')
            for f in (root / 'logs').glob(pattern)}
    return dict(checked_at_utc=datetime.now(timezone.utc).isoformat(),
                full_rna_candidates=6129, required_unique_sequences=4838,
                predicted_sequences=len(prediction), annotated_sequences=len(graphs),
                graphs_verification=read(root / 'graphs_verified.json'),
                cv_runs_completed=len(completed), cv_runs_required=15,
                cv_verification=read(REPO / 'reports/rnamigos_cv_20261117/compat_cv_verification.json'),
                fixed_public_verification=read(REPO / 'reports/rnamigos_cv_20261117/verification.json'),
                existing_five_reverse=read(REPO / 'reports/reverse_retrieval_20261117/verification.json'),
                jobs=read(root / 'native_jobs.json'),
                error_logs={k: v for k, v in logs.items() if v})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=DEFAULT)
    parser.add_argument('--write', action='store_true')
    args = parser.parse_args()
    result = status(args.root.resolve())
    # Keep the terminal view small; full verification manifests stay on disk.
    view = dict(result)
    if view['graphs_verification']:
        view['graphs_verification'] = {k: v for k, v in view['graphs_verification'].items() if k != 'files'}
    view['jobs'] = [{k: j[k] for k in ('name', 'job_id', 'holds', 'aligned_hold')} for j in result['jobs'] or []]
    print(json.dumps(view, ensure_ascii=False, indent=2))
    if args.write:
        dump(REPO / 'reports/rnamigos_cv_20261117/status.json', view)
