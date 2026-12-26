"""Generate the offline comparison page from measured pairs and audited hit changes."""
import csv
import json
from pathlib import Path
from statistics import mean

OUT = Path(__file__).resolve().parents[2] / 'results/riboprint_prefilter'


def read(name):
    with (OUT/name).open() as stream:
        return list(csv.DictReader(stream))


def main():
    pairs = read('paired_queries.csv')
    metrics = {}
    for row in read('paired.csv'):
        key = row['sample']
        selected = [r for r in pairs if r['sample'] == key]
        metrics[key] = {field: mean(float(r[field]) for r in selected)
                        for field in ('flat_ms', 'filter_ms', 'flat_build_ms', 'build_ms')}
        metrics[key].update(cross=int(row['amortized_queries']), ratio=float(row['median_ratio']))
    changes = [[r['method'] + '/' + r['policy'], r['change'], int(r['fold']), int(r['compound_id']),
                int(r['rna_id']), r['tier'], int(r['full_rank']), int(r['proxy_rank'])]
               for r in read('turnover.csv')]
    data = json.dumps(dict(metrics=metrics, changes=changes), separators=(',', ':'))
    template = Path(__file__).with_name('viewer.html').read_text()
    (OUT/'index.html').write_text(template.replace('__MEASUREMENTS__', data))


if __name__ == '__main__':
    main()
