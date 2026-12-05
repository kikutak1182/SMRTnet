"""RNA-query / held-out-ligand retrieval using frozen forward-CV checkpoints."""
from __future__ import annotations
import argparse
import csv
import json
import os
from pathlib import Path
import time
import numpy as np
from retrieval.retrieval_validation_audit import catalogue,sha,read_json,local_scores,OLD
from retrieval.comparator_experiment import dump,check_protocol,DEFAULT_ROOT as COMPARATOR

ROOT=Path(__file__).resolve().parents[1]
DEFAULT=ROOT/"retrieval/runs/rnamigos_reverse_20261117"
EARLY=ROOT/"retrieval/runs/early_stopping_validation_20261106"
METHODS=("model_c","smrtnet","smartbind","rnasmol","deeprna")
SEEDS=(42,43,44)


def source_entry(method,fold,seed):
    if method=="smrtnet":return dict(scores=str(OLD/f"cv{fold}/original_smrtnet/test.npz"))
    if method=="smartbind":return dict(scores=str(EARLY/f"SMARTBind_online/cv{fold}/seed{seed}/test.npz"),
        verification=str(EARLY/f"SMARTBind_online/cv{fold}/seed{seed}/test_scores_verified.json"))
    if method in ("rnasmol","deeprna"):
        return dict(scores=str(COMPARATOR/method/f"cv{fold}/seed{seed}/test_scores.npz"))
    selection=next(s for s in read_json(EARLY/"protocol.json")["selections"] if
                   s["model"]=="Proposed_local_C" and s["fold"]==fold and s["seed"]==seed)
    checkpoint=selection["reused_checkpoint"] or str(EARLY/f"Proposed_local_C/fold{fold}/C_seed{seed}/best.pt")
    return dict(checkpoint=checkpoint,rna=str(EARLY/f"Proposed_local_C/fold{fold}_seed{seed}_selected_rna.npz"),
                compound=str(ROOT/f"retrieval/runs/local_cv/test/fold{fold}_test_features.npz"))


def evaluate(scores,candidate_ids,relevance):
    """scores: compounds x RNA; relevance: RNA ID -> positive compound IDs."""
    scores=np.asarray(scores);candidates=list(map(int,candidate_ids))
    if scores.ndim!=2 or scores.shape[0]!=len(candidates) or not np.isfinite(scores).all():raise ValueError("Invalid score orientation/values")
    if candidates!=sorted(set(candidates)):raise ValueError("Stable tie policy needs sorted distinct compound IDs")
    positions={c:i for i,c in enumerate(candidates)};rows=[]
    for rid,positives in sorted(relevance.items()):
        truth={positions[c] for c in positives if c in positions}
        if not truth:continue
        order=np.argsort(-scores[:,rid],kind="stable")
        ranks=np.flatnonzero(np.isin(order,sorted(truth)))+1
        row=dict(rna_id=int(rid),positive_compounds=len(truth),candidate_compounds=len(candidates),
                 mrr=1/float(ranks[0]))
        for k in (1,5,10,20):
            if k>len(candidates):continue
            tp=int((ranks<=k).sum())
            row.update({f"recall{k}":tp/len(truth),f"precision{k}":tp/k,f"hit{k}":int(tp>0),
                        f"ef{k}":(tp/len(truth))/(k/len(candidates))})
        rows.append(row)
    if not rows:raise ValueError("No RNA queries with held-out positives")
    return rows


def plan(root):
    path=root/"reverse_protocol.json"
    if path.exists():raise FileExistsError("Reverse protocol already frozen")
    data=catalogue();entries=[];files={str(ROOT/"data/SMRTnet_data.txt"):sha(ROOT/"data/SMRTnet_data.txt")}
    for fold in range(1,6):
        for method in METHODS:
            for seed in ((0,) if method=="smrtnet" else SEEDS):
                entry=dict(method=method,fold=fold,seed=seed,**source_entry(method,fold,seed))
                entries.append(entry)
                for key in ("scores","checkpoint","rna","compound","verification"):
                    if key in entry:files[entry[key]]=sha(entry[key])
    root.mkdir(parents=True,exist_ok=True);(root/"logs").mkdir(exist_ok=True)
    dump(path,dict(task="RNA query -> test-compound ranking",checkpoint_selection="unchanged forward-validation Recall@100 / patience20; no reverse-test tuning",
        candidates={str(f):len(data["splits"][f]["test"]) for f in range(1,6)},
        relevance="known positive RNA/compound pairs within each fold test ligand library; remaining pairs are not experimentally verified negatives",
        metrics=["Recall@1/5/10/20","known-positive Precision@k","HitRate@k","MRR","EF@k"],
        tie_policy="descending native scores, ascending original CompoundID",aggregation="RNA macro mean -> seed mean within fold -> equal five-fold mean",
        limitations=["RNA queries mostly occur in training; this is cold-ligand screening, not unseen-RNA validation",
            "Only 32-49 held-out compounds per fold; Recall@100 is trivial and not reported",
            "Existing test has been consulted; frozen-checkpoint task transfer, not a newly optimized reverse CV",
            "RNAmigos2 pending genuine structure/pocket correspondence; never substitute unannotated 2D graphs as native inputs"],
        entries=entries,files=files,code={str(Path(__file__)):sha(__file__)},created_date="2026-11-17"))


def run(root):
    if not os.environ.get("JOB_ID"):raise RuntimeError("Run evaluation via qsub")
    protocol=read_json(root/"reverse_protocol.json")
    for path,digest in {**protocol["files"],**protocol["code"]}.items():
        if sha(path)!=digest:raise ValueError(f"Frozen input changed: {path}")
    check_protocol(COMPARATOR)
    import torch
    torch.set_num_threads(int(os.environ.get("NSLOTS","2")))
    data=catalogue();output=ROOT/"reports/reverse_retrieval_20261117";output.mkdir(parents=True,exist_ok=True)
    per_query=[];per_run=[];started=time.monotonic()
    for entry in protocol["entries"]:
        fold,method,seed=entry["fold"],entry["method"],entry["seed"]
        if "scores" in entry:
            with np.load(entry["scores"]) as a:
                scores=a["scores"].copy();ids=a["compound_ids"].tolist()
                if "rna_ids" in a:
                    raw_ids=a["rna_ids"].tolist()
                    expected=list(range(6129)) if method in ("rnasmol","deeprna") else [f"rna_{i:06d}" for i in range(6129)]
                    if raw_ids!=expected:raise ValueError("RNA candidate ID order differs")
                elif method=="smartbind":
                    verified=read_json(entry["verification"])
                    if verified["status"]!="passed" or verified["sha256"]!=sha(entry["scores"]):raise ValueError("Unverified historical SMARTBind scores")
                    # Historical SMARTBind writes canonical catalogue order via
                    # its verified expand map, rather than repeating IDs in NPZ.
                else:raise ValueError("Missing RNA candidate ID order")
        else:scores,ids=local_scores(entry["checkpoint"],entry["rna"],entry["compound"])
        if ids!=data["splits"][fold]["test"] or scores.shape!=(len(ids),6129):raise ValueError("Incomplete held-out ligand library")
        relevance={}
        for cid in ids:
            for rid in data["positive"][cid]:relevance.setdefault(rid,set()).add(cid)
        rows=evaluate(scores,ids,relevance)
        train_ids=set(data["splits"][fold]["train"])
        train_rnas={rid for cid in train_ids for rid in data["positive"][cid]|data["label0"].get(cid,set())}
        train_sequences={data["rnas"][rid][0] for rid in train_rnas}
        for row in rows:
            rid=row["rna_id"]
            row.update(method=method,fold=fold,seed=seed,full_rna_input_seen_train=rid in train_rnas,
                       rna_sequence_seen_train=data["rnas"][rid][0] in train_sequences)
        keys=[k for k in rows[0] if k.startswith(("recall","precision","hit","ef")) or k=="mrr"]
        per_run.append(dict(method=method,fold=fold,seed=seed,queries=len(rows),candidate_compounds=len(ids),
            **{key:float(np.mean([r[key] for r in rows])) for key in keys}))
        per_query.extend(rows)
        print(method,fold,seed,'queries',len(rows),'R10',per_run[-1]['recall10'],flush=True)
    summary=[]
    for method in METHODS:
        runs=[r for r in per_run if r['method']==method]
        keys=[k for k in runs[0] if k.startswith(("recall","precision","hit","ef")) or k=="mrr"]
        fold_means=[{key:float(np.mean([r[key] for r in runs if r['fold']==fold])) for key in keys} for fold in range(1,6)]
        summary.append(dict(method=method,**{key:float(np.mean([r[key] for r in fold_means])) for key in keys},
                            fold_sample_sd_recall10=float(np.std([r['recall10'] for r in fold_means],ddof=1))))
    for name,rows in (("per_query",per_query),("per_run",per_run),("summary",summary)):
        dump(output/f"{name}.json",rows)
        with (output/f"{name}.csv").open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    # Same query identities and relevance sizes must be used by all methods.
    for fold in range(1,6):
        reference=None
        for method in METHODS:
            for seed in ((0,) if method=='smrtnet' else SEEDS):
                actual=[(r['rna_id'],r['positive_compounds']) for r in per_query if (r['fold'],r['method'],r['seed'])==(fold,method,seed)]
                if reference is None:reference=actual
                if actual!=reference:raise ValueError('Reverse RNA query coverage differs')
    lines=['# RNA→化合物検索：既存CV checkpointの固定評価','','各foldのtest化合物だけを候補に使用。32〜49化合物。モデル選択は従来の化合物→RNA validationで固定し、RNA未見の評価とは区別する。','',
        '| 手法 | Recall@5 | Recall@10 | HitRate@10 | MRR | EF@10 |','|---|---:|---:|---:|---:|---:|']
    for row in summary:lines.append(f"| {row['method']} | {row['recall5']:.2%} | {row['recall10']:.2%} | {row['hit10']:.2%} | {row['mrr']:.4f} | {row['ef10']:.3f} |")
    lines+=['','RNAmigos2の結果は本表に含まれない。native 2.5D pocket対応が検証できた共通入力集合で追加比較する。','',
            'Recall@100は全候補数を超えるため掲載しない。ランダム検索のRecall@10は各foldで10/N。未測定ペアを実験的非結合とみなさない。']
    (output/'report.md').write_text('\n'.join(lines)+'\n')
    dump(output/'verification.json',dict(status='passed',protocol_sha256=sha(root/'reverse_protocol.json'),
        source_hashes_checked=True,query_sets_equal_all_methods=True,existing_forward_checkpoint_selection_preserved=True,
        complete_runs=len(per_run),job_id=os.environ['JOB_ID'],elapsed_seconds=time.monotonic()-started))


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=('plan','run'));p.add_argument('--root',type=Path,default=DEFAULT)
    a=p.parse_args();globals()[a.stage](a.root.resolve())


if __name__=='__main__':main()
