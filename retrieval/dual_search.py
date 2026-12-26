"""Offline export and raw SMILES inference for the frozen secondary models.

The primary, compact320, uses retrieval.dual_portable and needs no SMRTnet.
No fitting or model selection is performed here. The stored fusion is replayed
using the same per-tower transforms that were folded into its archived vectors.
"""
from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
import sys
from time import perf_counter_ns

import faiss
import numpy as np
import torch

from retrieval import dual_control as control
from retrieval import dual_inductive as inductive
from retrieval.bidirectional_cv import save_json
from retrieval.dual_index import IPIndex
from retrieval.dual_pack import BASE, DEFAULT, PRIMARY, calibrate, checked_inputs, compress, labels
from retrieval.dual_portable import Encoder
from retrieval.local_inference import LocalRetrievalModel
from retrieval.retrieval_validation_audit import LOCAL, catalogue, read_json, sha, write_csv

SEARCH = BASE/'dual_search_20261218'
METHODS = ('c200','inductive','fusion')


def factors(compact, other, alpha, train, seen):
    params = {}
    for name,pair,weight in (('main',compact,1-alpha),('aux',other,alpha)):
        mu,scale = calibrate(pair,train,seen)
        params[name+'_mean'] = mu
        params[name+'_scale'] = np.float32(scale * weight**.5)
    return params


def combine(main, aux, params, side):
    if side not in ('chem','rna'):
        raise ValueError('Unknown side')
    parts = []
    for name,block in (('main',main),('aux',aux)):
        if side=='rna':
            block = block - params[name+'_mean']
        parts.append(block * params[name+'_scale'])
    return np.concatenate(parts,1)


class Secondary:
    """Read the fold-specific backbone and fixed chemistry heads once."""
    def __init__(self, directory, base=BASE, final=DEFAULT, methods=METHODS):
        info = read_json(directory/'export.json')
        f = info['fold']
        self.branch = info['branch']
        self.directory = directory
        self.methods = methods
        self.indices = {k:IPIndex.load(directory/k) for k in methods}
        self.heads = {}
        needed = set(methods)
        if 'fusion' in methods:
            needed.add(self.branch)
            source = final/f'fold{f}'/'chem.pt'
            if sha(source)!=info['chem'] or sha(directory/'scales.npz')!=info['scales']:
                raise ValueError('Fusion input mismatch')
            self.compact = Encoder(source)
            with np.load(directory/'scales.npz') as z:
                self.params = dict(z)
        for name in needed & {'c200','concat'}:
            self.heads[name] = control.load_heads(f,name)
        if 'inductive' in needed:
            path = base/'dual_inductive_20261216'/f'fold{f}.pt'
            if sha(path)!=info['inductive']:
                raise ValueError('Checkpoint mismatch')
            self.mlp = inductive.Ensemble.load(path)
        cache = LOCAL/f'fold{f}/C_seed42/best.pt'
        if sha(cache)!=info['base_checkpoint']:
            raise ValueError('Backbone specification mismatch')
        self.runtime = LocalRetrievalModel(cache,device='cpu').backend

    @torch.inference_mode()
    def encode(self, smiles, method):
        if method not in self.methods:
            raise ValueError('Model was not loaded')
        x = torch.cat([self.runtime._encode_compound_one(s) for s in smiles])
        name = self.branch if method=='fusion' else method
        if name=='inductive':
            v = self.mlp.encode_compound(inductive.views(inductive.chemical_inputs(smiles),x)).numpy()
        else:
            v = control.encode_compound(self.heads[name],x)
        if method=='fusion':
            return combine(self.compact(smiles),v,self.params,'chem')
        return v

    def search(self, smiles, method, k=100):
        return self.indices[method].search(self.encode(smiles,method),k)


def export(base, final, root, fold):
    """Reproduce transforms from the frozen choice and check single-query retrieval."""
    target = root/f'fold{fold}'
    folder = final/f'fold{fold}'
    plan = read_json(final/'protocol.json')['protocol']['folds'][str(fold)]
    if sha(folder/'selection.json') != plan['sha256']:
        raise ValueError('Selection changed')
    sel = read_json(folder/'selection.json')
    for k in ('vectors.npz','chem.pt'):
        if sha(folder/k)!=sel['files'][k]:
            raise ValueError('Original vectors or chem tower changed')
    data = catalogue()
    split = data['splits'][fold]
    tr,te = split['train'],split['test']
    pairs, paths, _ = checked_inputs(base,fold,split)
    if paths!=plan['inputs'] or split!=sel['split']:
        raise ValueError('Source mismatch')
    seen = labels(data,tr).any(0)
    compact = compress([pairs[k] for k in sel['selected']],tr,seen,320)[1]
    other = sel['secondary']['branch']
    params = factors(compact,pairs[other],sel['secondary']['weight'],tr,seen)
    with np.load(folder/'vectors.npz') as z:
        pairs['fusion'] = z['fusion_compound'],z['fusion_rna']
        for i,key in enumerate(('compound','rna')):
            replay = combine(z[PRIMARY+'_'+key],pairs[other][i],params,('chem','rna')[i])
            np.testing.assert_allclose(replay,pairs['fusion'][i],rtol=1e-4,atol=2e-4)
    target.mkdir(parents=True,exist_ok=False)
    np.savez(target/'scales.npz',**params)
    for name in METHODS:
        IPIndex(pairs[name][1],backend='faiss').save(target/name)
    save_json(target/'export.json',dict(fold=fold,branch=other,selection=plan['sha256'],
        chem=sel['files']['chem.pt'],scales=sha(target/'scales.npz'),
        base_checkpoint=sha(LOCAL/f'fold{fold}/C_seed42/best.pt'),
        inductive=sha(base/'dual_inductive_20261216'/f'fold{fold}.pt')))
    print('Exported',fold,flush=True)
    model = Secondary(target,base,final)
    results = []
    truth = labels(data,te)
    for name in METHODS:
        c,r = pairs[name]
        np.testing.assert_array_equal(model.indices[name]._vectors(),r)
        reference = np.argsort(-(c[te] @ r.T),axis=1,kind='stable')[:,:100]
        times,found,emb = [],[],[]
        model.search([data['compounds'][te[0]]],name)
        for cid in te:
            smi = [data['compounds'][cid]]
            start = perf_counter_ns()
            v = model.encode(smi,name)
            _,ids = model.indices[name].search(v,100)
            times.append((perf_counter_ns()-start)/1e6)
            found.append(ids[0])
            emb.append(v[0])
        overlap = sum(np.intersect1d(a,b).size for a,b in zip(found,reference))/reference.size
        recalls = np.take_along_axis(truth,np.array(found),1).sum(1)/truth.sum(1)
        results.append(dict(fold=fold,method=name,n=len(te),max_abs_error=np.abs(c[te]-emb).max(),
            overlap=overlap,recall100=recalls.mean(),median_ms=np.median(times),
            p95_ms=np.percentile(times,95),threads=1,job=os.environ.get('JOB_ID'),
            source_sha256=sha(Path(__file__))))
        print(results[-1],flush=True)
    write_csv(target/'raw.csv',results)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fold', type=int,choices=range(1,6),default=os.getenv('SGE_TASK_ID'))
    p.add_argument('--base',type=Path,default=BASE)
    p.add_argument('--final',type=Path,default=DEFAULT)
    p.add_argument('--root',type=Path,default=SEARCH)
    p.add_argument('--method',choices=METHODS,default='fusion')
    p.add_argument('-k',type=int,default=100)
    action = p.add_mutually_exclusive_group(required=True)
    action.add_argument('--export',action='store_true')
    action.add_argument('--smiles')
    args = p.parse_args()
    if args.fold is None:
        p.error('Expected --fold or SGE_TASK_ID')
    torch.set_num_threads(1)
    faiss.omp_set_num_threads(1)
    if args.export:
        export(args.base,args.final,args.root,args.fold)
    else:
        m = Secondary(args.root/f'fold{args.fold}',args.base,args.final,[args.method])
        scores,ids = m.search([args.smiles],args.method,args.k)
        w = csv.writer(sys.stdout)
        w.writerow(('rank','rna_id','score'))
        w.writerows((i,j,v) for i,(j,v) in enumerate(zip(ids[0],scores[0]),1))


if __name__=='__main__':
    main()
