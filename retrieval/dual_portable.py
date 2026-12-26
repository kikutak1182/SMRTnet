"""Deploy one of the compressed two-tower models without the CV dataset."""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch

from retrieval.dual_fast import FastCompoundBasis, FastRNABasis
from retrieval.dual_index import IPIndex
from retrieval.dual_landmarks import DualLandmarks
from retrieval.dual_refine import ContextDual


def separate_heads(checkpoints, matrix, bias, directory):
    """Write independent tower files. Neither file needs the other at inference."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for side in ('chem', 'rna'):
        entries = []
        key = side + '_centres'
        centres = checkpoints[0][1][key]
        for arch, item in checkpoints:
            if centres != item[key]:
                raise ValueError('Incompatible frozen centres')
            for params in item['states']:
                own = {k.split('.',1)[1]:v for k,v in params.items() if k.startswith(side+'.')}
                entries.append((arch, item['config'], own))
        torch.save(dict(side=side, centres=centres, entries=entries,
                        projection=torch.from_numpy(np.ascontiguousarray(matrix)),
                        offset=torch.from_numpy(bias) if side=='rna' else None),
                   directory/f'{side}.pt')


class Encoder:
    """An independent map from SMILES or (31-nt sequence, dot-bracket) to R^d."""
    def __init__(self, path):
        state = torch.load(path, map_location='cpu', weights_only=True)
        self.side = state['side']
        basis = {'chem': FastCompoundBasis, 'rna': FastRNABasis}[self.side]
        self.transform = basis(state['centres'])
        self.heads = []
        for arch, cfg, weights in state['entries']:
            factory = {'landmarks':DualLandmarks, 'refine':ContextDual}[arch]
            tower = getattr(factory(**cfg), self.side)
            tower.load_state_dict(weights)
            self.heads.append(tower.eval())
        self.projection = state['projection']
        self.offset = state['offset']

    @torch.inference_mode()
    def __call__(self, records):
        inputs = torch.from_numpy(self.transform(records))
        x = torch.cat([h(inputs) for h in self.heads], dim=1)
        result = x @ self.projection
        if self.offset is not None:
            result += self.offset
        return result.numpy()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory', type=Path, help='One selected fold directory')
    p.add_argument('--smiles', required=True)
    p.add_argument('-k', type=int, default=100)
    args = p.parse_args()
    torch.set_num_threads(1)
    query = Encoder(args.directory/'chem.pt')([args.smiles])
    index = IPIndex.load(args.directory/'index')
    scores, ids = index.search(query, args.k)
    w = csv.writer(sys.stdout)
    w.writerow(('rank','rna_id','score'))
    w.writerows((i, j, v) for i,(j,v) in enumerate(zip(ids[0],scores[0]),1))


if __name__ == '__main__':
    main()
