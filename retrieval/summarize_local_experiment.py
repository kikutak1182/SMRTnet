"""Paired fold/seed ablations and IVF fidelity using saved validation vectors."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def bootstrap_mean(values, seed=2026):
    values = np.asarray(values)
    rng = np.random.default_rng(seed)
    means = np.mean(rng.choice(values, (10000,len(values)), replace=True), axis=1)
    return np.quantile(means,[.025,.975]).tolist()


def ivf_check(run, seed=42):
    import faiss
    from retrieval.dataset import read_interactions, prepare_interaction_dataset
    with np.load(run / "embeddings.npz") as f:
        rna, queries = np.ascontiguousarray(f["rna"]), np.ascontiguousarray(f["compound"])
        compound_ids = f["compound_ids"].copy()
    source=Path(__file__).resolve().parents[1] / "data/SMRTnet_data.txt"
    frame=prepare_interaction_dataset(read_interactions(source))
    positives=[set(frame.loc[(frame.CompoundID==int(cid)) & (frame.Label=="1"),"RNAID"]) for cid in compound_ids]

    def recall(found,k):
        return float(np.mean([len(set(row[:k]) & pos)/len(pos) for row,pos in zip(found,positives)]))
    faiss.omp_set_num_threads(2)
    exact = faiss.IndexFlatIP(rna.shape[1])
    exact.add(rna)
    _, reference = exact.search(queries,500)
    index = faiss.IndexIVFFlat(faiss.IndexFlatIP(rna.shape[1]),rna.shape[1],64,faiss.METRIC_INNER_PRODUCT)
    index.cp.seed = seed
    index.train(rna)
    index.add(rna)
    rows = []
    for nprobe in (1,4,16,64):
        index.nprobe=nprobe
        _, found = index.search(queries,500)
        rows.append(dict(nlist=64,nprobe=nprobe,
                         exact_recall100=recall(reference,100),exact_recall500=recall(reference,500),
                         ivf_recall100=recall(found,100),ivf_recall500=recall(found,500),
                         overlap100=float(np.mean([len(set(a[:100]) & set(b[:100]))/100 for a,b in zip(reference,found)])),
                         overlap500=float(np.mean([len(set(a) & set(b))/500 for a,b in zip(reference,found)]))))
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--output-dir",type=Path,required=True)
    p.add_argument("--ivf",action="store_true")
    args=p.parse_args()
    args.output_dir.mkdir(parents=True,exist_ok=True)
    rows, query_rows = [], []
    for path in sorted(args.root.glob("fold*/*/completed.json")):
        r=json.loads(path.read_text())
        history=json.loads((path.parent / "history.json").read_text())
        rows.append(dict(fold=r["identity"]["fold"],condition=r["condition"],seed=r["seed"],
            best_epoch=r["best"]["epoch"],**{k:r["best"][k] for k in ("recall@100","recall@500","hit_rate@100","mrr@500","alpha")},
            final_recall100=history[-1]["recall@100"],global_loss=history[-1]["global_loss"],
            local_loss=history[-1]["local_loss"],run=str(path.parent)))
        queries=json.loads((path.parent / "validation" / f"epoch{r['best']['epoch']}.json").read_text())
        for q in queries:
            query_rows.append(dict(fold=r["identity"]["fold"],seed=r["seed"],condition=r["condition"],
                compound_id=q["compound_id"],recall100=q["recall@100"]))
    if not rows:
        raise ValueError("No completed runs")
    df=pd.DataFrame(rows)
    df.to_csv(args.output_dir / "seed_results.tsv",sep="\t",index=False)
    # Summarize seeds within folds before averaging folds. Seed replications
    # do not become additional independent validation sets.
    fold=df.groupby(["condition","fold"])[["recall@100","recall@500","hit_rate@100","mrr@500","final_recall100"]].mean().reset_index()
    fold.to_csv(args.output_dir / "fold_means.tsv",sep="\t",index=False)
    summary=fold.groupby("condition").agg(folds=("fold","count"),recall100=("recall@100","mean"),
        recall100_fold_sd=("recall@100","std"),recall500=("recall@500","mean"),hit100=("hit_rate@100","mean"),
        mrr500=("mrr@500","mean"),final_recall100=("final_recall100","mean")).reset_index()
    summary.to_csv(args.output_dir / "summary.tsv",sep="\t",index=False)
    qf=pd.DataFrame(query_rows)
    paired=[]
    for reference,candidate in (("A","B"),("B","C"),("C","D"),("A","D"),("D","E01"),("D","E03"),("D_nopair","D"),("D_allpool","D")):
        left=df[df.condition==reference];right=df[df.condition==candidate]
        both=left.merge(right,on=["fold","seed"],suffixes=("_ref","_new"))
        if both.empty:
            continue
        for _,r in both.iterrows():
            paired.append(dict(reference=reference,candidate=candidate,fold=r["fold"],seed=r["seed"],
                delta_recall100=r["recall@100_new"]-r["recall@100_ref"],delta_recall500=r["recall@500_new"]-r["recall@500_ref"],
                delta_final_recall100=r.final_recall100_new-r.final_recall100_ref))
    pd.DataFrame(paired).to_csv(args.output_dir / "paired_comparisons.tsv",sep="\t",index=False)
    # Repeated appearances of a compound across folds/seeds are averaged first.
    # This bootstrap is descriptive validation uncertainty after model selection.
    contrasts=[]
    for reference,candidate in sorted({(r["reference"],r["candidate"]) for r in paired}):
        a=qf[qf.condition==reference];b=qf[qf.condition==candidate]
        joint=a.merge(b,on=["fold","seed","compound_id"],suffixes=("_ref","_new"))
        joint["delta"]=joint.recall100_new-joint.recall100_ref
        by_compound=joint.groupby("compound_id").delta.mean()
        contrasts.append(dict(reference=reference,candidate=candidate,unique_validation_compounds=len(by_compound),
             mean_paired_compound_delta=float(by_compound.mean()),descriptive_bootstrap95=bootstrap_mean(by_compound.values),
             improved_compounds=int((by_compound>1e-12).sum()),worsened_compounds=int((by_compound < -1e-12).sum()),
             unchanged_compounds=int((by_compound.abs()<=1e-12).sum())))
    result=dict(validation_only=True,test_evaluated=False,completed_runs=len(df),
                conditions=summary.astype(object).where(pd.notnull(summary),None).to_dict(orient="records"),contrasts=contrasts,
                caveats=["Epochs and lambda selected on validation; these are exploratory comparisons",
                         "Validation compounds can recur across released folds; folds and seeds are not independent samples",
                         "Backbones are released supervised CV weights; original training logs unavailable",
                         "97.36% of RNA inputs have unresolved boundary pairs; motifs use an in-window proxy"])
    if args.ivf:
        best=summary.sort_values("recall100",ascending=False).iloc[0].condition
        selected=df[(df.condition==best)&(df.seed==df.seed.min())].sort_values("fold").iloc[0]
        result["ivf_selected_condition"]=best
        result["ivf_fidelity"]=ivf_check(Path(selected.run))
    (args.output_dir / "summary.json").write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n")
    print(summary.to_string(index=False))


if __name__=="__main__":
    main()
