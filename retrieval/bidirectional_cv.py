"""Matched full-catalogue contrastive CV. Use the SGE wrapper for model work."""
from __future__ import annotations

import argparse
import json
import os
import platform
from pathlib import Path
import time

import numpy as np

from retrieval.retrieval_validation_audit import ROOT, SEEDS, catalogue, read_json, sha

DEFAULT = ROOT / 'runs/bidirectional_20261215'
LEGACY = ROOT / 'retrieval/runs'
GRAPH = LEGACY / 'local_structure_audit/graphs.pt'
WEIGHTS = (0, 50, 25, 75, 100)   # percentage assigned to RNA -> compound
PROTOCOLS = ('public', 'cold_rna')
SPLIT_SEED = 20261215
EPOCHS, PATIENCE = 200, 20
TASKS = [(f, s) for f in range(1, 6) for s in SEEDS]
CODE = [Path(__file__), ROOT/'scripts/hpc/run_bidirectional_cv.sh',
        *[ROOT/f'retrieval/{name}.py' for name in (
            'rna_fusion_model', 'losses', 'local_graph', 'local_encoder',
            'retrieval_validation_audit')]]


def save_json(path, obj):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temp.replace(path)


def cold_splits(rnas, seed=SPLIT_SEED):
    """Group all structural variants by sequence. Five test folds, 1/8 of remainder for validation."""
    seqs = sorted({s for s, _ in rnas})
    order = np.random.default_rng(seed).permutation(len(seqs))
    folds = {}
    for f, test in enumerate(np.array_split(order, 5), 1):
        rest = np.setdiff1d(order, test)
        valid = np.random.default_rng([seed, f]).permutation(rest)[:round(len(rest)/8)]
        subsets = (np.setdiff1d(rest, valid), valid, test)
        ids = {}
        for key, group in zip(('train', 'validation', 'test'), subsets):
            keys = {seqs[i] for i in group}
            ids[key] = [i for i, (s, _) in enumerate(rnas) if s in keys]
        groups = [{rnas[i][0] for i in vs} for vs in ids.values()]
        if sum(map(len, groups)) != len(seqs) or len(set.union(*groups)) != len(seqs):
            raise ValueError('Cold split overlap or missing sequence')
        folds[f] = ids
    if sorted(i for s in folds.values() for i in s['test']) != list(range(len(rnas))):
        raise ValueError('Incomplete cold RNA test coverage')
    return folds


def raw_features(data):
    """No supervised SMRTnet features, fitting, or catalogue-level normalization."""
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024, includeChirality=True)
    compounds = np.stack([gen.GetFingerprintAsNumPy(Chem.MolFromSmiles(s))
                          for s in data['compounds']]).astype(np.float32)
    bases = np.eye(4, dtype=np.float32)
    dots = np.eye(3, dtype=np.float32)
    rna = np.stack([np.concatenate((bases[['AUCG'.index(x) for x in seq]],
                                    dots[['.()'.index(x) for x in struct]]), axis=1).ravel()
                    for seq, struct in data['rnas']])
    return rna, compounds


def public_features(fold, data, hashes):
    directory = LEGACY / f'local_features/fold{fold}'
    train = directory/'features.npz'
    test = LEGACY/f'local_cv/test/fold{fold}_test_features.npz'
    meta = read_json(directory/'manifest.json')
    split = data['splits'][fold]
    if meta['fold'] != fold or meta['feature_sha256'] != sha(train):
        raise ValueError('Training feature SHA mismatch')
    if meta['source_sha256'] != sha(ROOT/'data/SMRTnet_data.txt'):
        raise ValueError('Training data changed')
    for suffix in ('train','valid','test'):
        if sha(ROOT/f'dataset_cv_best/smi_{suffix}{fold}.txt') != meta['splits'][suffix]:
            raise ValueError('CV split changed')
    for path in (train, test):
        if sha(path) != hashes[str(path)]:
            raise ValueError(f'Feature file changed since pre-projection experiment: {path}')
    with np.load(train) as a, np.load(test) as b:
        if (a['compound_ids'].tolist() != sorted(split['train']+split['validation'])
                or b['compound_ids'].tolist() != split['test']
                or a['rna_ids'].tolist() != list(range(len(data['rnas'])))):
            raise ValueError('Feature IDs differ')
        c = np.empty((len(data['compounds']), 256), dtype=np.float32)
        for z in (a,b):
            c[z['compound_ids']] = z['compound']
        return a['rna'], c


def prepare(root):
    import rdkit
    import torch
    from retrieval.local_graph import DenseGraphs
    path = root/'protocol.json'
    if path.exists():
        raise FileExistsError('Use a new output root for another protocol')
    (root/'logs').mkdir(parents=True, exist_ok=True)
    data = catalogue()
    cold = cold_splits(data['rnas'])
    orig = read_json(LEGACY/'rna_fusion_cv_20261120/protocol.json')['inputs']
    if sha(GRAPH) != orig[str(GRAPH)]:
        raise ValueError('Unexpected graph cache')
    graphs = torch.load(GRAPH, map_location='cpu', weights_only=False)['graphs']
    if [(int(g.rna_id), g.sequence, g.structure) for g in graphs] != [
            (i,s,t) for i,(s,t) in enumerate(data['rnas'])]:
        raise ValueError('Graph IDs differ')
    dense = DenseGraphs.from_graphs(graphs)
    torch.save(vars(dense), root/'graphs.pt')
    save_json(root/'splits.json', dict(public=data['splits'], cold_rna=cold))
    rna, compound = raw_features(data)
    np.savez(root/'cold_rna.npz', rna=rna, compound=compound)
    for fold in cold:
        rna, compound = public_features(fold, data, orig)
        np.savez(root/f'public{fold}.npz', rna=rna, compound=compound)
    sources = [ROOT/'data/SMRTnet_data.txt', *sorted((ROOT/'dataset_cv_best').glob('smi_*.txt'))]
    assets = [root/'graphs.pt', root/'splits.json', root/'cold_rna.npz',
              *[root/f'public{f}.npz' for f in cold]]
    save_json(path, dict(
        seeds=SEEDS, reverse_percent=WEIGHTS, primary_comparison=[0,50],
        public='Released compound-disjoint 5 folds, paired SMRTnet features, shared RNA catalogue',
        cold_rna='Exact 31nt sequence groups, 70/10/20, 341 compounds, no supervised backbone',
        cold_features='Position-wise base and structure one-hot + R-GCN, chiral Morgan radius 2 (1024 bits)',
        split_seed=SPLIT_SEED, max_epochs=EPOCHS, patience=PATIENCE,
        selection='RNA macro Recall@5 on validation, earliest maximum, no test selection',
        training='Full train matrix, complementary mask, known multi-positive InfoNCE, one AdamW step per epoch',
        optimizer=dict(lr=0.001, weight_decay=0.0001, clip=1.0),
        score='L2 normalized dot product, float32, ascending candidate ID tie break',
        training_files={str(p.relative_to(ROOT)):sha(p) for p in CODE+sources},
        assets={p.name:sha(p) for p in assets}, graph_sha256=sha(GRAPH),
        feature_sha256={str(Path(k).relative_to(ROOT)):v for k,v in orig.items()
                        if k.endswith(('features.npz','.pth'))},
        rdkit=rdkit.__version__, torch=torch.__version__, numpy=np.__version__))
    print('Prepared', len(data['rnas']), 'RNA inputs',len(data['compounds']),'compounds',sha(path))


def split_indices(protocol, split, name, truth):
    """Both axes contain global IDs, ordered by ID. Only one axis is held out."""
    if protocol=='public':
        return np.array(split[name]), np.arange(truth.shape[1])
    if protocol=='cold_rna':
        return np.arange(truth.shape[0]), np.array(split[name])
    raise ValueError(protocol)


def objective(logits, mask, weight):
    from retrieval.losses import masked_per_positive_info_nce as loss
    if not 0 <= weight <= 1:
        raise ValueError('Reverse weight must be in [0,1]')
    forward = loss(logits,mask,~mask) if weight < 1 else 0.
    reverse = loss(logits.T,mask.T,~mask.T) if weight > 0 else 0.
    return (1-weight)*forward + weight*reverse


def make_model(seed, protocol):
    import torch
    from retrieval.rna_fusion_model import PreProjectionConcat
    from retrieval.local_encoder import FeatureProjection
    model = PreProjectionConcat(seed)
    if protocol == 'cold_rna':
        model.rna_projection = FeatureProjection(217+128)
        model.compound_projection = FeatureProjection(1024)
        with torch.no_grad():
            model.rna_projection.layers[0].weight[:,217:].zero_()
    return model


def validation_score(scores, positives):
    # Scores [compound, RNA]; each eligible RNA contributes equally.
    import torch
    known = positives.sum(0)
    order = torch.argsort(scores.T, dim=1, descending=True, stable=True)[:,:5]
    hits = positives.T.gather(1, order).sum(1)
    return (hits.double() / known.clamp_min(1)).sum() / (known>0).sum()


def run_one(output, identity, rna, compounds, graph, split, truth, pilot):
    import torch
    from torch.nn.utils import clip_grad_norm_
    percent, seed, protocol = (identity[k] for k in ('reverse_percent','seed','protocol'))
    model = make_model(seed, protocol).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    def subset(name):
        cids, rids = split_indices(protocol, split, name, truth)
        mask = torch.from_numpy(truth[np.ix_(cids,rids)]).cuda()
        if not mask.any():
            raise ValueError(f'No positive pairs in {name}')
        return compounds[cids],rna[rids],graph.subset(rids),mask
    tc,tr,tg,tp = subset('train')
    vc,vr,vg,vp = subset('validation')
    @torch.inference_mode()
    def scores(model,c,r,g):
        model.eval()
        return model.encode_compound(c) @ model.encode_rna(r,g).T

    output.mkdir(parents=True, exist_ok=True)
    history=[]
    best=-1.
    chosen=0
    start=time.monotonic()
    checkpoint=output/'best.pt'
    for epoch in range(1, (2 if pilot else EPOCHS)+1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits = model.scores(model.encode_compound(tc), model.encode_rna(tr,tg))
        loss = objective(logits, tp, percent / 100)
        loss.backward()
        clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        value=float(validation_score(scores(model,vc,vr,vg),vp))
        if not np.isfinite(value) or not torch.isfinite(loss):
            raise ValueError('Nonfinite training result')
        history.append([epoch,float(loss.detach()),value])
        if value>best:
            best,chosen=value,epoch
            state={name:tensor.detach().clone() for name,tensor in model.state_dict().items()}
        if epoch-chosen>=PATIENCE:
            break
    torch.save(dict(**identity,state=state,epoch=chosen),checkpoint)
    fresh=make_model(seed,protocol).cuda()
    saved=torch.load(checkpoint,map_location='cuda:0',weights_only=True)
    fresh.load_state_dict(saved['state'],strict=True)
    if abs(float(validation_score(scores(fresh,vc,vr,vg),vp))-best)>1e-12:
        raise ValueError('Validation score did not reproduce')
    result=dict(**identity, epoch=chosen, stop_epoch=epoch, validation_recall5=best,
                checkpoint_sha256=sha(checkpoint),job_id=os.environ['JOB_ID'],
                gpu=torch.cuda.get_device_name(),torch=torch.__version__,python=platform.python_version(),
                elapsed_seconds=time.monotonic()-start, train_shape=list(tp.shape),
                train_positive_count=int(tp.sum()), validation_queries=int(vp.any(0).sum()))
    if not pilot:
        cids,rids=split_indices(protocol,split,'test',truth)
        s = scores(fresh,compounds[cids],rna[rids],graph.subset(rids)).cpu().numpy()
        if not np.isfinite(s).all():
            raise ValueError('Nonfinite test scores')
        path=output/'test_scores.npz'
        np.savez_compressed(path, scores=s, compound_ids=cids, rna_ids=rids)
        result['scores_sha256']=sha(path)
    save_json(output/'history.json', history)
    save_json(output/'summary.json',result)
    print(protocol,'lambda',percent/100,'best',chosen,'stop',epoch,'val R5',round(best,5),
          'seconds',round(result['elapsed_seconds'],2),flush=True)


def train(root,task,pilot):
    import torch
    from retrieval.local_graph import DenseGraphs
    if not torch.cuda.is_available() or not 1<=task<=len(TASKS):
        raise RuntimeError('Missing GPU or invalid array task')
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    fold,seed=TASKS[task-1]
    p=read_json(root/'protocol.json')
    version=sha(root/'protocol.json')
    for name,digest in p['training_files'].items():
        if sha(ROOT/name)!=digest:
            raise ValueError('Frozen source changed: '+name)
    for name,digest in p['assets'].items():
        if sha(root/name)!=digest:
            raise ValueError('Prepared inputs changed: '+name)
    if not pilot and read_json(root/'pilot.json')['passed']!=version:
        raise ValueError('GPU pilot not verified')
    print('task',task,'fold',fold,'seed',seed,'gpu',torch.cuda.get_device_name(),flush=True)
    splits=read_json(root/'splits.json')
    data=catalogue()
    truth=np.zeros((len(data['compounds']),len(data['rnas'])),bool)
    for cid,rids in data['positive'].items():
        truth[cid,sorted(rids)]=True
    graph=DenseGraphs(**torch.load(root/'graphs.pt',map_location='cpu',weights_only=True)).to('cuda')
    for protocol in PROTOCOLS:
        split=splits[protocol][str(fold)]
        with np.load(root/('cold_rna.npz' if protocol=='cold_rna' else f'public{fold}.npz')) as feat:
            rna=torch.from_numpy(feat['rna']).cuda()
            compounds=torch.from_numpy(feat['compound']).cuda()
        for percent in ((50,) if pilot else WEIGHTS):
            identity=dict(protocol=protocol,fold=fold,seed=seed,reverse_percent=percent,protocol_sha256=version)
            output=root/('pilot' if pilot else 'train')/protocol/f'fold{fold}'/f'seed{seed}'/f'w{percent}'
            if (output/'summary.json').exists():
                prev=read_json(output/'summary.json')
                if any(prev[k]!=v for k,v in identity.items()):
                    raise ValueError('Prior run is not compatible')
                continue
            run_one(output,identity,rna,compounds,graph,split,truth,pilot)
    if pilot:
        save_json(root/'pilot.json',dict(passed=version,job_id=os.environ['JOB_ID']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['prepare','pilot','train'])
    parser.add_argument('--root',type=Path,default=DEFAULT)
    parser.add_argument('--task',type=int,default=int(os.environ.get('SGE_TASK_ID','1').replace('undefined','1')))
    args=parser.parse_args()
    if not os.environ.get('JOB_ID'):
        raise RuntimeError('Submit through scripts/hpc/run_bidirectional_cv.sh')
    if args.stage=='prepare':
        prepare(args.root.resolve())
    else:
        train(args.root.resolve(),args.task,args.stage=='pilot')


if __name__=='__main__':
    main()
