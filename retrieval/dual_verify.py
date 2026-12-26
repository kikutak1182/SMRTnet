"""Independent public-label check and consolidation of the supplementary FAISS replays."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import numpy as np

from retrieval.retrieval_validation_audit import ROOT, read_json, sha, write_csv, write_json


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def check(path,digest):
    if sha(path)!=digest:
        raise ValueError(f'Checksum mismatch: {path}')


def verify(final, search, base, out):
    score = final/'checked'
    audit = read_json(score/'verification.json')
    check(final/'protocol.json',audit['protocol_sha256'])
    plan = read_json(final/'protocol.json')['protocol']
    for name,digest in plan['sources'].items():
        check(ROOT/name,digest)
    for name,digest in audit['checked'].items():
        check(score/name,digest)
    with (ROOT/'data/SMRTnet_data.txt').open() as f:
        raw = list(csv.reader(f,delimiter='\t'))
    molecules = sorted({v[0] for v in raw})
    targets = sorted({(v[1],v[2]) for v in raw})
    positives = {(s,(r,d)) for s,r,d,y in raw if y=='1'}
    tests = rows(score/'queries.csv')
    by_id = {int(v['compound_id']):v for v in tests}
    table = {(int(v['fold']),v['method']):v for v in rows(score/'folds.csv')}
    result = {'molecules':len(molecules),'targets':len(targets),'queries':len(tests),
              'scoring_protocol':audit['protocol_sha256'],'verifier':sha(Path(__file__)),
              'secondary_code':sha(ROOT/'retrieval/dual_search.py'),'folds':[]}
    extra = []
    visited = set()
    for fold in range(1,6):
        files = final/f'fold{fold}'
        check(files/'selection.json',plan['folds'][str(fold)]['sha256'])
        sel = read_json(files/'selection.json')
        control = base/'dual_control_20261216'/f'fold{fold}.npz'
        check(control,sel['inputs']['control']['vectors'])
        check(files/'vectors.npz',sel['files']['vectors.npz'])
        with np.load(control) as x, np.load(files/'vectors.npz') as z:
            pairs = {'c200':(x['compound'],x['rna']),
                     'compact320':(z['compact320_compound'],z['compact320_rna'])}
        names = (ROOT/f'dataset_cv_best/smi_test{fold}.txt').read_text().splitlines()
        recalls = {m:[] for m in pairs}
        for smi in names:
            i = molecules.index(smi)
            rec = by_id[i]
            if i in visited or fold!=int(rec['fold']):
                raise ValueError('Fold mapping mismatch')
            visited.add(i)
            n = sum(s==smi for s,_ in positives)
            if n!=int(rec['positives']):
                raise ValueError('Positive count mismatch')
            for k,(c,r) in pairs.items():
                scores = r @ c[i]
                top = sorted(range(len(targets)),key=scores.__getitem__,reverse=True)[:100]
                hits = sum((smi,targets[j]) in positives for j in top)
                if hits!=int(rec[k+'_hits']):
                    raise ValueError(f'Hit mismatch for {k}, {fold}, {i}')
                recalls[k].append(hits/n)
        summary = {'fold':fold,'n':len(names)}
        for k,v in recalls.items():
            summary[k] = sum(v)/len(v)
            np.testing.assert_allclose(summary[k],float(table[fold,k]['compound_recall100']),
                                       rtol=0,atol=1e-12)
        result['folds'].append(summary)
        replay = rows(search/f'fold{fold}/raw.csv')
        if sorted(x['method'] for x in replay)!=['c200','fusion','inductive']:
            raise ValueError('Missing secondary results')
        for row in replay:
            if (row['source_sha256']!=result['secondary_code'] or int(row['fold'])!=fold
                    or int(row['n'])!=len(names)):
                raise ValueError('Stale replay')
            row['recall_delta'] = float(row['recall100'])-float(table[fold,row['method']]['compound_recall100'])
            extra.append(row)
    if len(visited)!=len(tests):
        raise ValueError('Unexpected test queries')
    result['min_secondary_overlap'] = min(float(v['overlap']) for v in extra)
    result['max_secondary_recall_difference'] = max(abs(v['recall_delta']) for v in extra)
    out.mkdir(exist_ok=False,parents=True)
    write_csv(out/'raw.csv',extra)
    result['raw_sha256'] = sha(out/'raw.csv')
    write_json(out/'crosscheck.json',result)
    print(result)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base',type=Path,default=ROOT/'runs')
    parser.add_argument('--final',type=Path,default=ROOT/'runs/dual_final_20261218')
    parser.add_argument('--search',type=Path,default=ROOT/'runs/dual_search_20261218')
    parser.add_argument('--out',type=Path)
    a = parser.parse_args()
    verify(a.final,a.search,a.base,a.out or a.search/'crosscheck')
