"""Evaluate held-out compounds only after validation has frozen the choices.

Evaluates preset A, C, D, and E with lambda selected within each fold.
Test metrics never change checkpoint/condition selection or model weights.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from retrieval.local_encoder import LocalBiEncoder
from retrieval.local_inference import LocalRetrievalModel
from retrieval.local_experiment import sha, write_json
from retrieval.dataset import read_interactions, prepare_interaction_dataset, released_cv_split


def main():
    from retrieval.cv1_baseline import validation_relevance
    from retrieval.compare_epochs import evaluate_embeddings
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--validation-summary",type=Path,required=True)
    p.add_argument("--device",default="cpu")
    p.add_argument("--output-dir",type=Path,required=True)
    args=p.parse_args()
    summary=json.loads(args.validation_summary.read_text())
    if summary["completed_runs"] != 120 or any(r["folds"] != 5 for r in summary["conditions"]):
        raise ValueError("All 8 conditions x 3 seeds x 5 folds must complete before test")
    # Never use another fold's validation labels to select a condition for this
    # fold: the released folds can put that same compound into this fold's test.
    selected={}
    for fold in range(1,6):
        means={condition:np.mean([json.loads((args.root / f"fold{fold}/{condition}_seed{seed}/completed.json").read_text())["best"]["recall@100"]
                                 for seed in (42,43,44)]) for condition in ("E01","E03")}
        selected[fold]=max(means,key=means.get)
    conditions=["A","C","D","E_selected"]
    args.output_dir.mkdir(parents=True,exist_ok=False)
    selection=dict(validation_summary_sha256=sha(args.validation_summary),selected_E_by_fold=selected,
                   evaluated_conditions=conditions,
                   selection="Each fold selects E lambda using only its own validation mean over 3 seeds; A/C/D preset; fixed before test scores")
    write_json(args.output_dir / "selection.json",selection)
    root=Path(__file__).resolve().parents[1]
    source=read_interactions(root / "data/SMRTnet_data.txt")
    prepared=prepare_interaction_dataset(source)
    results=[]
    for fold in range(1,6):
        splits=released_cv_split(source,fold=fold)
        ids,relevance=validation_relevance(splits.test)
        compounds=prepared[prepared.CompoundID.isin(ids)].drop_duplicates("CompoundID").sort_values("CompoundID")
        backend=LocalRetrievalModel(args.root / f"fold{fold}/A_seed42/best.pt",device=args.device)
        with torch.inference_mode():
            features=torch.cat([backend.backend._encode_compound_one(s) for s in compounds.SMILES]).detach()
        np.savez(args.output_dir / f"fold{fold}_test_features.npz",compound=features.cpu().numpy(),compound_ids=np.array(ids))
        # Check CPU extraction against previously cached validation features.
        cache=np.load(root / f"retrieval/runs/local_features/fold{fold}/features.npz")
        validation_id=int(cache["compound_ids"][0])
        smiles=prepared.loc[prepared.CompoundID==validation_id,"SMILES"].iloc[0]
        with torch.inference_mode():
            probe=backend.backend._encode_compound_one(smiles).cpu().numpy()[0]
        np.testing.assert_allclose(probe,cache["compound"][0],atol=1e-3,rtol=1e-4)
        for condition in conditions:
            for seed in (42,43,44):
                actual=selected[fold] if condition=="E_selected" else condition
                run=args.root / f"fold{fold}/{actual}_seed{seed}"
                checkpoint=torch.load(run / "best.pt",map_location=args.device,weights_only=False)
                model=LocalBiEncoder(seed=seed,condition=actual).to(args.device).eval()
                model.load_state_dict(checkpoint["state_dict"],strict=True)
                with torch.inference_mode():
                    queries=torch.cat([model.encode_compound(row[None]) for row in features]).cpu().numpy()
                rna=np.load(run / "embeddings.npz")["rna"]
                metrics,per_query=evaluate_embeddings(rna,queries,[f"rna_{i:06d}" for i in range(len(rna))],relevance)
                result=dict(fold=fold,condition=condition,actual_condition=actual,seed=seed,epoch=checkpoint["selected"]["epoch"],**metrics)
                results.append(result)
                write_json(args.output_dir / f"fold{fold}_{condition}_seed{seed}_queries.json",per_query)
                print(f"test fold={fold} {condition} seed={seed} R100={metrics['recall@100']:.6f}",flush=True)
        del backend
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    df=pd.DataFrame(results)
    df.to_csv(args.output_dir / "seed_results.tsv",sep="\t",index=False)
    fold=df.groupby(["condition","fold"])[["recall@100","recall@500","hit_rate@100","mrr@500"]].mean().reset_index()
    fold.to_csv(args.output_dir / "fold_means.tsv",sep="\t",index=False)
    aggregate=fold.groupby("condition")[["recall@100","recall@500","hit_rate@100","mrr@500"]].mean().reset_index()
    aggregate.to_csv(args.output_dir / "summary.tsv",sep="\t",index=False)
    write_json(args.output_dir / "summary.json",dict(**selection,status="completed",test_evaluated=True,
        rows=aggregate.to_dict(orient="records"),caveats=["Released folds can reuse compounds; fold means are descriptive",
            "Released supervised backbone provenance limited to filenames and split lists; original logs unavailable"]))


if __name__=="__main__":
    main()
