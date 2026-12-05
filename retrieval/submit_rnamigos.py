"""Submit the RNAmigos2 full-catalogue pipeline, retaining exact scheduler arguments."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess

from retrieval.comparator_experiment import dump, sha
from retrieval.rnamigos_cv import check

REPO = Path(__file__).resolve().parents[1]
DEFAULT = REPO / 'retrieval/runs/rnamigos_reverse_20261117'


def submit(root):
    check(root)
    for name in ('native_pilot', 'cv_training_pilot'):
        if json.loads((root / f'{name}.json').read_text())['status'] != 'passed':
            raise ValueError(f'{name} has not passed')
    cat = json.loads((root / 'catalogue.json').read_text())
    if (len(cat['sequences']), len(cat['rnas'])) != (4838, 6129):
        raise ValueError('Full candidate catalogue required')
    ledger = root / 'native_jobs.json'
    jobs = json.loads(ledger.read_text()) if ledger.exists() else []
    names = {job['name']: job for job in jobs}

    def queue(name, mode, stage=None, *, tasks=None, concurrency=None,
              holds=(), aligned_hold=None, memory='4g', hours=4, args=()):
        if name in names:
            return names[name]['job_id']
        command = ['qsub', '-terse', '-N', name, '-q', 'tsmall', '-pe', 'OpenMP', '2',
                   '-l', f'mem_req={memory},h_vmem=16g,h_rt={hours:02d}:00:00',
                   '-cwd', '-j', 'y', '-o', str(root / 'logs')]
        if tasks:
            command += ['-t', tasks, '-tc', str(concurrency)]
        if holds:
            command += ['-hold_jid', ','.join(holds)]
        if aligned_hold:
            command += ['-hold_jid_ad', aligned_hold]
        command += [str(REPO / 'retrieval/run_rnamigos_reverse.sh'), mode]
        if stage:
            command.append(stage)
        command += list(args)
        result = subprocess.run(command, cwd=REPO, text=True, capture_output=True, check=True)
        job_id = result.stdout.strip().split('.')[0]
        if not job_id.isdecimal():
            raise RuntimeError(f'Unrecognized qsub response: {result.stdout!r}')
        entry = dict(name=name, job_id=job_id, command=command, holds=list(holds),
                     aligned_hold=aligned_hold, protocol_sha256=sha(root / 'native_protocol.json'),
                     scheduler_response=result.stdout.strip(), scheduler_stderr=result.stderr)
        jobs.append(entry)
        names[name] = entry
        dump(ledger, jobs)
        print(name, job_id, flush=True)
        return job_id

    prediction = queue('rnami_predict', 'predict', tasks='1-97', concurrency=4,
                       args=('--device', 'cpu'))
    annotation = queue('rnami_annotate', 'native', 'annotate', tasks='1-97', concurrency=2,
                       aligned_hold=prediction, memory='2g')
    verified = queue('rnami_verify', 'native', 'verify', holds=(annotation,), memory='2g', hours=1)
    training = queue('rnami_cv', 'cv', 'train', tasks='1-15', concurrency=3,
                     holds=(verified,), hours=48)
    queue('rnami_collect', 'cv', 'collect', holds=(training,), memory='2g', hours=1)
    queue('rnami_public_ref', 'native', 'evaluate', holds=(verified,), hours=8)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=DEFAULT)
    submit(parser.parse_args().root.resolve())
