"""Uniform sequence-only RNA 3D prediction for the complete frozen catalogue."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import random
import time
import numpy as np
from retrieval.comparator_experiment import DEFAULT_ROOT as COMPARATOR,sha,dump


def run(root,task,limit=None,device='cpu'):
    if not os.environ.get('JOB_ID'):raise RuntimeError('Use GPU qsub')
    from retrieval.rnamigos_cv import check
    protocol=check(root)
    import torch
    from rhofold.rhofold import RhoFold
    from rhofold.config import rhofold_config
    from rhofold.utils.alphabet import get_features
    torch.set_num_threads(int(os.environ.get('NSLOTS','2')))
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    if device.startswith('cuda') and not torch.cuda.is_available():raise RuntimeError('GPU unavailable')
    catalogue=json.loads((root/'catalogue.json').read_text())
    start=(task-1)*50;stop=min(start+50,len(catalogue['sequences']))
    if limit is not None:stop=min(stop,start+limit)
    weights=COMPARATOR/'weights/RhoFold_pretrained.pt'
    model=RhoFold(rhofold_config.copy_and_resolve_references())
    model.load_state_dict(torch.load(weights,map_location='cpu',weights_only=False)['model'],strict=True)
    model.to(device).eval();weight_sha=sha(weights);started=time.monotonic()
    if weight_sha!=protocol['rhofold_weights_sha256']:raise ValueError('Changed RNA structure predictor weights')
    for sid in range(start,stop):
        sequence=catalogue['sequences'][sid]
        output=root/'predicted'/f'seq{sid:05d}';output.mkdir(parents=True,exist_ok=True)
        record=output/'structure.json';pdb=output/'model.pdb'
        if record.exists():
            old=json.loads(record.read_text())
            if old['sequence']!=sequence or old['pdb_sha256']!=sha(pdb):raise ValueError('Changed prediction cache')
            continue
        random.seed(42+sid);np.random.seed(42+sid);torch.manual_seed(42+sid);torch.cuda.manual_seed_all(42+sid)
        fasta=output/'sequence.fasta';fasta.write_text(f'>seq{sid:05d}\n{sequence}\n')
        features=get_features(str(fasta),str(fasta))
        with torch.inference_mode():
            result=model(tokens=features['tokens'].to(device),rna_fm_tokens=features['rna_fm_tokens'].to(device),seq=features['seq'])[-1]
        coordinates=result['cord_tns_pred'][-1].squeeze(0).cpu().numpy()
        if not np.isfinite(coordinates).all():raise ValueError('Nonfinite predicted 3D coordinates')
        model.structure_module.converter.export_pdb_file(features['seq'],coordinates,path=str(pdb),chain_id=None,
            confidence=result['plddt'][0].cpu().numpy())
        dump(record,dict(status='passed',sequence=sequence,sequence_id=sid,pdb_sha256=sha(pdb),rhofold_weights_sha256=weight_sha,
            condition='single-sequence RhoFold, unrelaxed, full 31nt fragment',seed=42+sid,device=device,job_id=os.environ['JOB_ID']))
        print('predicted',sid,stop,time.monotonic()-started,flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True,type=Path);p.add_argument('--task',type=int);p.add_argument('--limit',type=int);p.add_argument('--device',default='cpu')
    a=p.parse_args();run(a.root,a.task or int(os.environ['SGE_TASK_ID']),a.limit,a.device)


if __name__=='__main__':main()
