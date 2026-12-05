"""Same-split RNAmigos2 Compat refit, genuine predicted-3D RNA inputs."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import random
import time
import numpy as np
from retrieval.comparator_experiment import dump,sha,catalogue,metrics,SEEDS


def fresh(root,seed):
    from retrieval.rnamigos_native import imports,read_graph
    torch,dgl,_,MolEncoder,_=imports(root)
    from omegaconf import OmegaConf
    from rnamigos.learning.models import cfg_to_model
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    cfg=OmegaConf.load(root/'source/results/trained_models/is_native/native_42/config.yaml')
    cfg.model.pretrained_path=str(root/'source/pretrained/hungarian_64/model.pth')
    model=cfg_to_model(cfg,for_loading=False)
    return model


def score(model,graphs,molecules,ids,expand):
    import torch,dgl
    model.eval();rnas=[]
    with torch.inference_mode():
        for start in range(0,len(graphs),64):
            graph=dgl.batch(graphs[start:start+64]);g,h=model.encoder(graph);rnas.append(model.pool(g,h))
        rnas=torch.cat(rnas)[torch.tensor(expand)]
        chemical=model.lig_encoder(dgl.batch([molecules[c] for c in ids]))
        output=[]
        for vector in chemical:
            output.append(torch.cat([model.decoder(torch.cat([chunk,vector[None].expand(len(chunk),-1)],dim=1)).flatten() for chunk in rnas.split(2048)]).numpy())
    return np.stack(output)


def check(root):
    protocol=json.loads((root/'native_protocol.json').read_text())
    for path,digest in {**protocol['code'],**protocol['inputs']}.items():
        if sha(path)!=digest:raise ValueError(f'Frozen RNAmigos2 input/code changed: {path}')
    return protocol


def training_pilot(root):
    import torch,dgl
    from retrieval.rnamigos_native import imports
    _,_,_,MolEncoder,_=imports(root)
    data=catalogue();sequence=(Path(__file__).resolve().parents[1]/'retrieval/runs/comparator_cv_20261109/gerna/pilot/input.fasta').read_text().splitlines()[1]
    ci={c:i for i,c in enumerate(data['compounds'])};train=set(data['splits'][1]['train'])
    rows=[r for r in data['rows'] if ci[r[0]] in train and r[1]==sequence][:8]
    if not rows:raise ValueError('No matching training-only pilot rows')
    from retrieval.rnamigos_native import read_graph
    graph=read_graph(root/'native_pilot/graph.bin')
    encoder=MolEncoder(cache=False);molecules=[encoder.smiles_to_graph_one(r[0]) for r in rows]
    model=fresh(root,42);model.train();optimizer=torch.optim.Adam(model.parameters(),lr=.0001)
    pred,_=model(dgl.batch([graph]*len(rows)),dgl.batch(molecules))
    target=torch.tensor([int(r[3]) for r in rows],dtype=torch.float32)
    loss=torch.nn.functional.binary_cross_entropy(pred.flatten(),target)
    if not torch.isfinite(loss):raise ValueError('Nonfinite native training loss')
    loss.backward()
    gradients=[p.grad for p in model.parameters() if p.grad is not None]
    if not gradients or not all(torch.isfinite(g).all() for g in gradients):raise ValueError('Invalid native gradients')
    optimizer.step();model.eval()
    with torch.inference_mode():expected=model.predict_ligands(graph.clone(),dgl.batch(molecules)).numpy()
    checkpoint=root/'cv_training_pilot.pt';torch.save(model.state_dict(),checkpoint)
    other=fresh(root,42);other.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=False),strict=True);other.eval()
    with torch.inference_mode():actual=other.predict_ligands(graph.clone(),dgl.batch(molecules)).numpy()
    np.testing.assert_allclose(expected,actual,atol=2e-5,rtol=2e-5)
    dump(root/'cv_training_pilot.json',dict(status='passed',loss=float(loss),strict_reload=True,training_only=True,
        initialization='self-supervised RNA Hungarian64 + unsupervised OptiMol; fresh attention pool/decoder; no interaction checkpoint',
        native_objective='BCELoss',optimizer='Adam lr=0.0001',job_id=os.environ['JOB_ID']))


def train(root,task):
    import torch,dgl
    from retrieval.rnamigos_native import imports
    from retrieval.reverse_retrieval import evaluate as reverse
    check(root)
    if json.loads((root/'graphs_verified.json').read_text())['status']!='passed':raise ValueError('Full 6129-candidate graph coverage not verified')
    if json.loads((root/'cv_training_pilot.json').read_text())['status']!='passed':raise ValueError('Training pilot missing')
    _,_,_,MolEncoder,_=imports(root);data=catalogue();cat=json.loads((root/'catalogue.json').read_text())
    fold=(task-1)//3+1;seed=SEEDS[(task-1)%3]
    out=root/'cv'/f'fold{fold}/seed{seed}';out.mkdir(parents=True,exist_ok=True)
    if (out/'summary.json').exists():return
    if (out/'history.json').exists():raise RuntimeError('Partial run exists; explicitly recover rather than silently restart')
    graphs=[]
    for sid,sequence in enumerate(cat['sequences']):
        path=root/'graphs'/f'seq{sid:05d}.bin';record=json.loads(path.with_suffix('.json').read_text())
        if record['sequence']!=sequence or record['graph_sha256']!=sha(path):raise ValueError('Incomplete/changed graph catalogue')
        from retrieval.rnamigos_native import read_graph
        graphs.append(read_graph(path))
    encoder=MolEncoder(cache=False);molecules=[encoder.smiles_to_graph_one(s) for s in data['compounds']]
    ci={s:i for i,s in enumerate(data['compounds'])};si={s:i for i,s in enumerate(cat['sequences'])}
    train_ids=set(data['splits'][fold]['train'])
    pairs=np.array([(ci[s],si[q],int(y)) for s,q,t,y in data['rows'] if ci[s] in train_ids],dtype=np.int64)
    if set(pairs[:,0])!=train_ids:raise ValueError('Wrong training compounds')
    model=fresh(root,seed);optimizer=torch.optim.Adam(model.parameters(),lr=.0001)
    best=-float('inf');chosen=None;history=[];started=time.monotonic()
    for epoch in range(1,201):
        model.train();order=np.random.default_rng(np.random.SeedSequence([seed,epoch])).permutation(len(pairs));total=0.
        batches=[order[start:start+32] for start in range(0,len(order),32)]
        if len(batches[-1])==1:
            batches[-2]=np.concatenate([batches[-2],batches[-1]]);batches.pop()
        for indices in batches:
            group=pairs[indices];optimizer.zero_grad(set_to_none=True)
            prediction,_=model(dgl.batch([graphs[int(s)] for s in group[:,1]]),dgl.batch([molecules[int(c)] for c in group[:,0]]))
            loss=torch.nn.functional.binary_cross_entropy(prediction.flatten(),torch.tensor(group[:,2],dtype=torch.float32))
            if not torch.isfinite(loss):raise ValueError('Nonfinite training loss')
            loss.backward();optimizer.step();total+=float(loss.detach())*len(group)
        val_ids=data['splits'][fold]['validation'];values=score(model,graphs,molecules,val_ids,cat['rna_to_sequence_id'])
        stats,_=metrics(values,val_ids,data)
        row=dict(epoch=epoch,train_loss=total/len(pairs),validation_recall100=stats['recall100'],seconds=time.monotonic()-started)
        history.append(row)
        if stats['recall100']>best:
            best=stats['recall100'];chosen=epoch
            torch.save(dict(state=model.state_dict(),epoch=epoch,fold=fold,seed=seed,validation_recall100=best),out/'best.pt')
        dump(out/'history.json',history)
        print('RNAmigos2-Compat',fold,seed,epoch,row['train_loss'],stats['recall100'],flush=True)
        if epoch-chosen>=20:break
    saved=torch.load(out/'best.pt',map_location='cpu',weights_only=False);model.load_state_dict(saved['state'],strict=True)
    test_ids=data['splits'][fold]['test'];values=score(model,graphs,molecules,test_ids,cat['rna_to_sequence_id'])
    forward,queries=metrics(values,test_ids,data)
    fresh_model=fresh(root,seed);fresh_model.load_state_dict(saved['state'],strict=True)
    replay=score(fresh_model,graphs,molecules,test_ids,cat['rna_to_sequence_id'])
    np.testing.assert_allclose(values,replay,atol=2e-5,rtol=2e-5)
    np.savez_compressed(out/'test_scores.npz',scores=values,compound_ids=test_ids,rna_ids=np.arange(6129))
    relevance={}
    for cid in test_ids:
        for rid in data['positive'][cid]:relevance.setdefault(rid,set()).add(cid)
    dump(out/'reverse_queries.json',reverse(values,test_ids,relevance));dump(out/'forward_queries.json',queries)
    dump(out/'summary.json',dict(status='passed',method='RNAmigos2_Compat_CV_predicted3D',fold=fold,seed=seed,
        selected_epoch=chosen,stop_epoch=epoch,test=forward,scores_sha256=sha(out/'test_scores.npz'),
        checkpoint_sha256=sha(out/'best.pt'),fresh_reload=True,training_compounds=data['splits'][fold]['train'],
        protocol_sha256=sha(root/'native_protocol.json'),job_id=os.environ['JOB_ID']))


def collect(root):
    import csv
    from retrieval.reverse_retrieval import evaluate as reverse
    check(root);data=catalogue();forward=[];backward=[]
    for fold in range(1,6):
        for seed in SEEDS:
            run=root/'cv'/f'fold{fold}/seed{seed}';summary=json.loads((run/'summary.json').read_text())
            if summary['status']!='passed' or summary['scores_sha256']!=sha(run/'test_scores.npz'):raise ValueError('Incomplete CV')
            with np.load(run/'test_scores.npz') as cache:
                scores,ids=cache['scores'],cache['compound_ids'].tolist()
                np.testing.assert_array_equal(cache['rna_ids'],np.arange(6129))
                if ids!=data['splits'][fold]['test']:raise ValueError('CV query mismatch')
                stats,_=metrics(scores,ids,data)
            if stats!=summary['test']:raise ValueError('Saved CV metric replay differs')
            forward.append(dict(fold=fold,seed=seed,**stats))
            rows=json.loads((run/'reverse_queries.json').read_text());relevance={}
            for cid in ids:
                for rid in data['positive'][cid]:relevance.setdefault(rid,set()).add(cid)
            if rows!=reverse(scores,ids,relevance):raise ValueError('Reverse metric replay differs')
            backward.extend(dict(fold=fold,seed=seed,**r) for r in rows)
    aggregate={key:float(np.mean([np.mean([r[key] for r in forward if r['fold']==fold]) for fold in range(1,6)])) for key in ('recall100','precision100','hit100','recall500','mrr500')}
    rev={key:float(np.mean([np.mean([np.mean([r[key] for r in backward if r['fold']==fold and r['seed']==seed]) for seed in SEEDS]) for fold in range(1,6)])) for key in ('recall5','recall10','precision10','hit10','mrr','ef10')}
    output=Path(__file__).resolve().parents[1]/'reports/rnamigos_cv_20261117';output.mkdir(exist_ok=True,parents=True)
    dump(output/'compat_cv_summary.json',dict(method='RNAmigos2_Compat_CV_predicted3D',forward=aggregate,reverse=rev))
    dump(output/'compat_cv_folds.json',forward)
    dump(output/'compat_cv_verification.json',dict(status='passed',complete_runs=15,full_rna_candidates=6129,test_compounds=207,
        independent_score_recalculation=True,protocol_sha256=sha(root/'native_protocol.json')))
    existing=json.loads((Path(__file__).resolve().parents[1]/'reports/comparator_validation_20261109/comparison.json').read_text())
    lines=['# 化合物→RNA検索：RNAmigos2-Compat追加CV','','RNAmigos2はRhoFold予測31nt立体構造＋FR3Dを入力とするCompat枝の同一CV再学習。公開mixed重みの固定参照は別条件。','',
        '| 手法 | Recall@100 | Precision@100 | HitRate@100 | Recall@500 | MRR@500 |','|---|---:|---:|---:|---:|---:|']
    for row in [r for r in existing if 'recall100' in r]+[dict(method='RNAmigos2-Compat（同CV再学習・予測3D）',**aggregate)]:
        lines.append(f"| {row['method']} | {row['recall100']:.2%} | {row['precision100']:.2%} | {row['hit100']:.2%} | {row['recall500']:.2%} | {row['mrr500']:.4f} |")
    (output/'forward_comparison.md').write_text('\n'.join(lines)+'\n')
    existing_reverse=json.loads((Path(__file__).resolve().parents[1]/'reports/reverse_retrieval_20261117/summary.json').read_text())
    dump(output/'reverse_comparison.json',existing_reverse+[dict(method='RNAmigos2_Compat_CV_predicted3D',**rev)])


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=('training_pilot','train','collect'));p.add_argument('--root',type=Path,required=True);p.add_argument('--task',type=int)
    a=p.parse_args()
    if not os.environ.get('JOB_ID'):raise RuntimeError('Run with qsub')
    root=a.root.resolve()
    if a.stage=='train':train(root,a.task or int(os.environ['SGE_TASK_ID']))
    else:globals()[a.stage](root)


if __name__=='__main__':main()
