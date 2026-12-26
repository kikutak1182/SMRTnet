"""Validation-only selection, compression and export for a single outer fold."""
from __future__ import annotations

import argparse
from pathlib import Path
import os

import numpy as np
import torch
from sklearn.utils.extmath import randomized_svd

from retrieval.bidirectional_cv import save_json
from retrieval.dual_index import IPIndex
from retrieval.dual_portable import Encoder, separate_heads
from retrieval.retrieval_validation_audit import ROOT, catalogue, read_json, sha

BASE = ROOT/'runs'
DEFAULT = BASE/'dual_final_20261218'
SOURCES = ('control','inductive','landmarks','refine')
PRIMARY = 'compact320'


def labels(data, ids):
    truth = np.zeros((len(ids), len(data['rnas'])), bool)
    for row, i in enumerate(ids):
        truth[row, sorted(data['positive'][i])] = True
    if not truth.any(1).all():
        raise ValueError('Missing positives')
    return truth


def recall(pair, ids, y):
    scores = pair[0][ids] @ pair[1].T
    order = np.argsort(-scores, kind='stable')[:,:100]
    return float(np.mean(np.take_along_axis(y, order, axis=1).sum(1)/y.sum(1)))


def checked_inputs(base, fold, split):
    """Validate frozen inputs and checkpoints before reading vectors."""
    pairs, paths, checks, models = {}, {}, {}, {}
    for family in SOURCES:
        path = base/f'dual_{family}_20261216'/f'fold{fold}.npz'
        meta = read_json(path.with_suffix('.json'))
        if meta['fold'] != fold or meta.get('split', split) != split:
            raise ValueError('Unexpected fold membership')
        refs = meta[{'control':'inputs','inductive':'sources'}.get(family,'source')]
        for src, digest in refs.items():
            if src not in checks:
                checks[src] = sha(ROOT/src)
            if checks[src] != digest:
                raise ValueError(f'Source changed: {src}')
        digest = sha(path)
        if digest != meta.get('embeddings_sha256',meta.get('sha256')):
            raise ValueError(f'Vector hash mismatch: {path}')
        paths[family] = dict(vectors=digest, meta=sha(path.with_suffix('.json')))
        if family == 'inductive' and sha(path.with_suffix('.pt')) != meta['checkpoint_sha256']:
            raise ValueError('Inductive checkpoint mismatch')
        with np.load(path) as f:
            for k in f.files:
                if not k.endswith('compound'):
                    continue
                method = k[:-8].rstrip('_') or ('c200' if family=='control' else family)
                if method in pairs:
                    raise ValueError('Duplicate method')
                pair = f[k], f[k.replace('compound','rna')]
                if (pair[0].shape[0]!=341 or pair[1].shape[0]!=6129 or
                        pair[0].shape[1]!=pair[1].shape[1] or
                        any(v.dtype!=np.float32 or not np.isfinite(v).all() for v in pair)):
                    raise ValueError('Invalid embeddings')
                pairs[method] = pair
                if 'records' in meta:
                    rec = meta['records'][method]
                    ckpt = path.with_name(f'fold{fold}_{method}.pt')
                    if sha(ckpt) != rec['model_sha256']:
                        raise ValueError('Checkpoint mismatch')
                    for seed in rec['seeds']:
                        best = max(seed['history'], key=lambda row:row[2])
                        if best[0]!=seed['step'] or best[2]!=seed['best']:
                            raise ValueError('Selection history mismatch')
                    models[method] = (family, ckpt, rec['validation'])
    if len(models)!=11:
        raise ValueError('Expected eleven landmark recipes')
    return pairs, paths, models


def calibrate(pair, train, seen):
    """One frozen scalar per branch fitted with training inputs only."""
    c, r = pair
    mean = r[seen].mean(0, dtype=np.float64).astype('f')
    centered = r - mean
    rms = np.sqrt(np.mean((c[train] @ centered[seen].T)**2, dtype=np.float64))
    if not np.isfinite(rms) or rms < 1e-8:
        raise ValueError('Degenerate training scores')
    return mean, float(1/np.sqrt(rms))


def compress(branches, train, seen, dim):
    """Project aligned towers onto high-variance directions of training RNA only."""
    cparts, rparts, scales, means = [], [], [], []
    for c,r in branches:
        mean, scale = calibrate((c,r), train, seen)
        scale /= len(branches)**.5
        cparts.append(c*scale)
        rparts.append((r-mean)*scale)
        scales.append(np.full(r.shape[1],scale,dtype='f'))
        means.append(mean)
    c,r = (np.concatenate(parts,1) for parts in (cparts,rparts))
    _,_,vt = randomized_svd(r[seen], n_components=dim, n_iter=4, n_oversamples=32, random_state=42)
    basis = np.ascontiguousarray(vt.T)
    transform = np.concatenate(scales)[:,None]*basis
    offset = -np.concatenate(means) @ transform
    return (c,r), (c @ basis,r @ basis), transform, offset


def blend(pairs, train, seen, alpha):
    cs,rs = [],[]
    for (c,r), weight in zip(pairs, (1-alpha,alpha)):
        mu, scale = calibrate((c,r),train,seen)
        cs.append(c*(scale*weight**.5))
        rs.append((r-mu)*(scale*weight**.5))
    return np.concatenate(cs,1),np.concatenate(rs,1)


def pack(base, root, fold):
    torch.set_num_threads(1)
    data = catalogue()
    split = data['splits'][fold]
    tr, va = split['train'],split['validation']
    out = root/f'fold{fold}'
    out.mkdir(parents=True, exist_ok=False)
    truth, y = labels(data,tr),labels(data,va)
    seen = truth.any(0)
    pairs, paths, models = checked_inputs(base, fold, split)
    scores = {k:recall(v,va,y) for k,v in pairs.items()}
    for k,(_,_,saved) in models.items():
        if abs(saved-scores[k])>1e-8:
            print('Float32 validation cutoff differs',k,fold,saved,scores[k])
    top = sorted(models,key=lambda k:(-scores[k],k))[:3]
    frozen = []
    for method in top:
        family,path,_ = models[method]
        params = torch.load(path,map_location='cpu',weights_only=True)
        if params['chem_centres'] != [data['compounds'][i] for i in tr]:
            raise ValueError('Chemical centres differ from training IDs')
        if params['rna_centres'] != [[data['rnas'][j] for j in np.flatnonzero(row)] for row in truth]:
            raise ValueError('RNA centre not from training positives')
        if len(params['states'])!=3:
            raise ValueError('Expected three seeds')
        frozen.append((family,params))
    full,compact,transform,offset = compress([pairs[k] for k in top],tr,seen,320)
    # Each input archive had already divided its blocks by sqrt(3).
    separate_heads(frozen,transform/np.sqrt(3.),offset,out)
    pairs['top3'],pairs[PRIMARY] = full,compact
    for d in (128,256):
        pairs[f'compact{d}'] = tuple(x[:,:d].copy() for x in compact)
    for key in ('top3', PRIMARY, 'compact128','compact256'):
        scores[key] = recall(pairs[key],va,y)
    # Secondary, never needed to run the primary model.
    grid = []
    for other in ('c200','concat','inductive'):
        for alpha in (.15,.3,.5):
            v = blend([compact,pairs[other]],tr,seen,alpha)
            grid.append(dict(branch=other,weight=alpha,recall100=recall(v,va,y)))
    best = max(grid,key=lambda g:g['recall100'])
    pairs['fusion'] = blend([compact,pairs[best['branch']]],tr,seen,best['weight'])
    scores['fusion'] = best['recall100']
    # Verify standalone towers from raw records with no label or ID inputs.
    enc_c,enc_r = Encoder(out/'chem.pt'), Encoder(out/'rna.pt')
    cc = enc_c(data['compounds'])
    rr = np.concatenate([enc_r(data['rnas'][i:i+256]) for i in range(0,len(data['rnas']),256)])
    differences = [float(np.max(np.abs(x-y))) for x,y in zip((cc,rr), compact)]
    for a,b in zip((cc,rr),compact):
        np.testing.assert_allclose(a,b,atol=2e-4,rtol=1e-4)
    # Operational results always use the raw-input CPU replay.
    for d in (128,256,320):
        name = f'compact{d}'
        pairs[name] = (cc[:,:d].copy(),rr[:,:d].copy())
        scores[name] = recall(pairs[name],va,y)
    IPIndex(rr,backend='faiss').save(out/'index')
    exports = {}
    for key in ('top3','fusion',PRIMARY):
        exports[key+'_compound'],exports[key+'_rna'] = pairs[key]
    np.savez(out/'vectors.npz',**exports)
    files = {str(p.relative_to(out)):sha(p) for p in sorted(out.rglob('*')) if p.is_file()}
    save_json(out/'selection.json',dict(fold=fold,split=split,primary=PRIMARY,
              selected=top,validation=scores,secondary_grid=grid,secondary=best,
              inputs=paths,files=files,errors=differences,job=os.getenv('JOB_ID'),
              sources={k:sha(ROOT/'retrieval'/k) for k in
                       ['dual_pack.py','dual_portable.py','dual_index.py','dual_fast.py']}))
    print('Checked and exported',fold,flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fold', type=int, default=os.getenv('SGE_TASK_ID'),choices=range(1,6))
    p.add_argument('--base',type=Path,default=BASE)
    p.add_argument('--root',type=Path,default=DEFAULT)
    a = p.parse_args()
    pack(a.base,a.root,a.fold)
