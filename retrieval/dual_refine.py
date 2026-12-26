"""Contrastive retrieval with learned context and a top-k ranking auxiliary."""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from retrieval.bidirectional_cv import save_json
from retrieval.dual_fast import FastCompoundBasis, FastRNABasis
from retrieval.dual_landmarks import network, contrastive
from retrieval.dual_landmark_cv import episode, inputs, recall100
from retrieval.retrieval_validation_audit import ROOT, SEEDS, catalogue, sha

RECIPES = {
    'nce': {},
    'boundary': dict(boundary=.6),
    'soft': dict(boundary=.6, smooth=True),
    'paired': dict(boundary=.4, reverse=.2),
    'strict': dict(boundary=.6, train_only=True),
}
STEPS = 300


class ContextChem(nn.Module):
    def __init__(self):
        super().__init__()
        self.weights = network(16, 32, 2)
        self.pool = network(16, 32, 12)
        self.register_buffer("power", torch.tensor([2., 6.]))

    def forward(self, x):
        avg = x.mean(-1, keepdim=True).clamp_min(1e-6)
        peak = avg.amax(1, keepdim=True)
        ratio = avg / peak
        local = torch.cat((x * 3, x / x.amax(1, keepdim=True).clamp_min(1e-5),
                           avg * 4, ratio, ratio**4, ratio**12,
                           (avg - peak)*4, peak.expand_as(avg)), -1)
        gate = (self.weights(local) + avg.log()*self.power).softmax(1)
        return torch.cat((F.normalize(gate, dim=1).flatten(1),
                          self.pool(local.amax(1))), dim=1)


class ContextRNA(nn.Module):
    def __init__(self, smooth=False):
        super().__init__()
        self.smooth = smooth
        self.local = network(23, 32, 2)
        self.pool = network(14, 32, 12)

    def forward(self, x):
        # Basis channels 0–5 are maxima, 6–11 are pooled eighth powers.
        pos, joint_pos, seq, joint, struct, centre = x[:, :, :6].unbind(-1)
        close = joint_pos ** (8 if self.smooth else 48)
        kernels = torch.stack([close, joint**4, seq**4, centre**6, struct**8,
                               pos**8, (joint * joint_pos)**4], -1)
        peak = kernels.amax(1)
        summary = torch.cat((peak, torch.log1p(kernels.sum(1))), -1)
        local = torch.cat((x, kernels, peak[:,None,:4].expand_as(kernels[:,:,:4])), -1)
        gate = (.03 + close + joint**2 + seq**3 + centre**4).clamp_max(1)
        base = torch.stack([close, joint**4], -1)
        weights = self.local(local) * gate.unsqueeze(-1) + base
        return torch.cat((weights.flatten(1), self.pool(summary)), dim=1)


class ContextDual(nn.Module):
    def __init__(self, smooth=False):
        super().__init__()
        self.chem = ContextChem()
        self.rna = ContextRNA(smooth)
        self.log_temp = nn.Parameter(torch.tensor(1.65))

    def forward(self, c, r):
        return self.log_temp.exp().clamp(max=30.) * (self.chem(c) @ self.rna(r).T)


def objective(scores, pos, k, boundary=0., reverse=0.):
    nce = contrastive(scores, pos, reverse)
    if not boundary:
        return nce
    # Top-k event: positive p must outrank the kth highest negative.
    # Average the order statistics just around k for smoother gradients.
    w = max(1, k//4)
    competitors = scores.masked_fill(pos, -torch.inf).topk(k+w, dim=1).values
    cutoff = competitors[:,k-w-1:].mean(1,keepdim=True)
    regret = F.softplus(cutoff - scores + .5).masked_fill(~pos, 0)
    rank = (regret.sum(1) / pos.sum(1).clamp_min(1)).mean()
    return (1-boundary)*nce + boundary*rank


def fit(x, r, y, xv, yv, seed, cfg):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    m = ContextDual(cfg.get('smooth', False)).cuda()
    opt = torch.optim.AdamW(m.parameters(), lr=.012, weight_decay=.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=.001)
    target = torch.from_numpy(y).cuda()
    pool = y.any(0) if cfg.get('train_only') else np.ones(len(r),bool)
    best, history = -1, []
    for i in range(STEPS):
        if i % 5 == 0:
            groups = np.array_split(rng.permutation(len(x)), 5)
        held = groups[i%5]
        ref = episode(held, len(x))
        rows = np.flatnonzero(y[held].any(0) | ((rng.random(len(pool)) < .24) & pool))
        q, a, b = [torch.as_tensor(z, device='cuda') for z in (held,ref,rows)]
        m.train()
        opt.zero_grad(set_to_none=True)
        z = m(x[q[:,None],a], r[b[:,None],a])
        # A quarter of the background is sampled, approximate the rank-100
        # threshold by the 24th negative. Evaluation always uses all RNAs.
        loss = objective(z,target[q[:,None],b],24,cfg.get('boundary',0.),cfg.get('reverse',0.))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),5.,error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if (i+1)%15:
            continue
        m.eval()
        with torch.no_grad():
            score = recall100(m.chem(xv) @ m.rna(r).T, yv)
            history.append([i+1,float(loss),score])
            if score > best:
                best, step = score, i+1
                state = {k:t.detach().cpu().clone() for k,t in m.state_dict().items()}
    m.load_state_dict(state)
    return m, state, dict(seed=seed, step=step, best=best, history=history)


def sources(fold):
    extra = ('retrieval/dual_refine.py','retrieval/dual_fast.py','scripts/hpc/run_dual_refine.sh')
    return {**inputs(fold), **{p:sha(ROOT/p) for p in extra}}


def run(root, fold):
    start = time.monotonic()
    if not os.getenv('JOB_ID') or not torch.cuda.is_available():
        raise RuntimeError('Use SGE with one GPU')
    torch.backends.cuda.matmul.allow_tf32 = False
    hashes = sources(fold)
    root.mkdir(exist_ok=True,parents=True)
    out = root/f'fold{fold}.npz'
    if out.exists():
        raise FileExistsError(out)
    data = catalogue()
    split = data['splits'][fold]
    tr,va = split['train'],split['validation']
    centres = [data['compounds'][i] for i in tr]
    bags = [[data['rnas'][j] for j in sorted(data['positive'][k])] for k in tr]
    def labels(ids):
        arr = np.zeros((len(ids),len(data['rnas'])),bool)
        for i,c in enumerate(ids):
            arr[i,sorted(data['positive'][c])] = True
        return arr
    y,yv = labels(tr),torch.from_numpy(labels(va)).cuda()
    c = torch.from_numpy(FastCompoundBasis(centres)(data['compounds'])).cuda()
    r = torch.from_numpy(FastRNABasis(bags)(data['rnas'])).cuda()
    print('Ready',fold,time.monotonic()-start,flush=True)
    records,outputs = {},{}
    for name,cfg in RECIPES.items():
        states,logs,xs,zs = [],[],[],[]
        for seed in SEEDS:
            m,state,log = fit(c[tr],r,y,c[va],yv,seed,cfg)
            states.append(state)
            logs.append(log)
            with torch.no_grad():
                xs.append(m.chem(c))
                zs.append(m.rna(r))
            print('Fit',fold,name,seed,time.monotonic()-start,flush=True)
        x = torch.cat(xs,1)/len(SEEDS)**.5
        z = torch.cat(zs,1)/len(SEEDS)**.5
        if not torch.isfinite(x).all() or not torch.isfinite(z).all():
            raise ValueError('Invalid embedding')
        path = root/f'fold{fold}_{name}.pt'
        torch.save(dict(chem_centres=centres,rna_centres=bags,states=states,
                        config=dict(smooth=cfg.get('smooth',False))),path)
        records[name] = dict(seeds=logs,validation=recall100(x[va] @ z.T,yv),
                             model_sha256=sha(path))
        outputs[name+'_compound'] = x.cpu().numpy()
        outputs[name+'_rna'] = z.cpu().numpy()
    np.savez(out,**outputs)
    if sources(fold)!=hashes:
        raise RuntimeError('Source changed')
    save_json(out.with_suffix('.json'),dict(
        fold=fold,split=split,source=hashes,seed=list(SEEDS),records=records,
        selected=max(records,key=lambda k:records[k]['validation']),recipes=RECIPES,
        train_positives=int(y.sum()),sha256=sha(out),seconds=time.monotonic()-start,
        torch_version=str(torch.__version__),gpu=torch.cuda.get_device_name(),
        numpy_version=np.__version__,job=os.environ['JOB_ID']))
    print('Done',fold,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fold',required=True,type=int,choices=range(1,6))
    parser.add_argument('--root',type=Path,default=ROOT/'runs/dual_refine_20261216')
    a = parser.parse_args()
    run(a.root,a.fold)
