"""Fit and select independent encoders on one public fold. Never score test labels."""
from __future__ import annotations
import argparse
import os
from pathlib import Path
import time

import numpy as np
import torch

from retrieval.bidirectional_cv import save_json
from retrieval.dual_landmarks import DualLandmarks, compound_basis, rna_basis, contrastive
from retrieval.retrieval_validation_audit import ROOT, SEEDS, catalogue, sha

# All configurations are tried on every fold. Select each seed's first best
# validation checkpoint, then the recipe with the best validation ensemble.
RECIPES = {
    'position': dict(position_only=True),
    'local': dict(context=False),
    'context': {},
    'broad': dict(heads=2),
    'symmetric': dict(reverse=.35, heads=2),
    'train_catalogue': dict(train_only=True),
}
STEPS = 200
INTERVAL = 10


def episode(query, n):
    """Hold out the complete query compounds, not a subset of their edges."""
    keep = np.ones(n, dtype=bool)
    keep[query] = False
    return np.flatnonzero(keep)


def recall100(score, truth):
    order = torch.argsort(score, descending=True, stable=True)[:, :100]
    return float((truth.gather(1, order).sum(1).double() / truth.sum(1)).mean())


def fit(raw_c, raw_r, target, valid_c, valid_target, seed, config):
    device = raw_c.device
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = DualLandmarks(**{k:v for k,v in config.items() if k not in ('reverse','train_only')}).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=.014, weight_decay=.003)
    history = []
    best = -1.
    n = len(target)
    mask = target.cpu().numpy()
    pool = mask.any(0) if config.get('train_only') else np.ones(len(raw_r),bool)
    for step in range(1, STEPS+1):
        if (step-1)%5 == 0:
            groups = np.array_split(rng.permutation(n), 5)
        q = groups[(step-1)%5]
        ref = episode(q, n)
        pos = mask[q].any(0)
        # All held positives plus a fresh uniform sample of remaining columns.
        rids = np.flatnonzero(pos | ((rng.random(len(pool)) < .18) & pool))
        q, ref, rids = [torch.as_tensor(i, device=device) for i in (q, ref, rids)]
        model.train()
        opt.zero_grad(set_to_none=True)
        logits = model(raw_c[q[:, None], ref], raw_r[rids[:, None], ref])
        loss = contrastive(logits, target[q[:, None], rids], config.get('reverse', 0.))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
        opt.step()
        if step % INTERVAL:
            continue
        model.eval()
        with torch.no_grad():
            score = model.chem(valid_c) @ model.rna(raw_r).T
            val = recall100(score, valid_target)
            history.append([step, float(loss), val])
            if val > best:
                best = val
                best_step = step
                state = {k: v.detach().clone().cpu() for k,v in model.state_dict().items()}
    model.load_state_dict(state)
    return model, state, dict(seed=seed, best=best, step=best_step, history=history)


def inputs(fold):
    source = ['data/SMRTnet_data.txt', 'retrieval/dual_landmarks.py',
              'retrieval/dual_landmark_cv.py', 'retrieval/multiview_compound.py',
              'retrieval/multiview_rna.py', 'retrieval/retrieval_validation_audit.py',
              'retrieval/bidirectional_cv.py', 'scripts/hpc/run_dual_landmarks.sh']
    source += [f'dataset_cv_best/smi_{part}{fold}.txt' for part in ('train','valid','test')]
    return {k:sha(ROOT/k) for k in source}


def run(root, fold):
    start = time.monotonic()
    root.mkdir(parents=True, exist_ok=True)
    if (root/f'fold{fold}.json').exists():
        raise FileExistsError('Use a new directory')
    if not os.getenv('JOB_ID') or not torch.cuda.is_available():
        raise RuntimeError('Schedule one GPU through SGE')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    hashes = inputs(fold)
    data = catalogue()
    split = data['splits'][fold]
    tr, val = split['train'], split['validation']
    rnas = data['rnas']
    def labels(ids):
        y = np.zeros((len(ids),len(rnas)), bool)
        for i,k in enumerate(ids):
            y[i,sorted(data['positive'][k])] = True
        if not y.any(1).all():
            raise ValueError('Missing positive')
        return y
    y = labels(tr)
    centres = [data['compounds'][i] for i in tr]
    bags = [[rnas[j] for j in np.flatnonzero(row)] for row in y]
    x = torch.from_numpy(compound_basis(data['compounds'], centres)).cuda()
    r = torch.from_numpy(rna_basis(rnas, bags)).cuda()
    train, valid = torch.from_numpy(y).cuda(), torch.from_numpy(labels(val)).cuda()
    print('Ready',fold,x.shape,r.shape,time.monotonic()-start,flush=True)
    records = {}
    outputs = {}
    for name,config in RECIPES.items():
        states, logs, compounds, candidates = [], [], [], []
        for seed in SEEDS:
            model, state, log = fit(x[tr], r, train, x[val], valid, seed, config)
            states.append(state)
            logs.append(log)
            with torch.no_grad():
                compounds.append(model.chem(x))
                candidates.append(model.rna(r))
            print('Fit',fold,name,seed,round(time.monotonic()-start,2),flush=True)
        c = torch.cat(compounds,1) / len(SEEDS)**.5
        z = torch.cat(candidates,1) / len(SEEDS)**.5
        if not torch.isfinite(c).all() or not torch.isfinite(z).all():
            raise ValueError('Nonfinite embedding')
        val_score = recall100(c[val] @ z.T, valid)
        cfg = {k:v for k,v in config.items() if k not in ('reverse','train_only')}
        ckpt = root/f'fold{fold}_{name}.pt'
        torch.save(dict(chem_centres=centres, rna_centres=bags, config=cfg, states=states),ckpt)
        records[name] = dict(seeds=logs, validation=val_score, model_sha256=sha(ckpt))
        outputs[name+'_compound'] = c.cpu().numpy()
        outputs[name+'_rna'] = z.cpu().numpy()
    choice = max(records, key=lambda name: records[name]['validation'])
    path = root/f'fold{fold}.npz'
    np.savez(path, **outputs)
    if inputs(fold)!=hashes:
        raise RuntimeError('Source files changed')
    save_json(root/f'fold{fold}.json',dict(fold=fold,split=split,source=hashes,
             seed=list(SEEDS),recipes=RECIPES, records=records, selected=choice,
             sha256=sha(path), job=os.environ['JOB_ID'],seconds=time.monotonic()-start,
             train_positives=int(y.sum()), gpu=torch.cuda.get_device_name(),
             torch_version=torch.__version__,numpy_version=np.__version__))
    print('Done',fold,time.monotonic()-start,flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=ROOT/'runs/dual_landmarks_20261216')
    p.add_argument('--fold',type=int,required=True,choices=range(1,6))
    args = p.parse_args()
    run(args.root, args.fold)
