"""Measure auxiliary-only retrieval and the size of the learned residual."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from retrieval.dataset import read_interactions, prepare_interaction_dataset, released_cv_split
from retrieval.local_graph import DenseGraphs, load_cache
from retrieval.local_encoder import LocalBiEncoder


def main():
    from retrieval.cv1_baseline import validation_relevance
    from retrieval.compare_epochs import evaluate_embeddings
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    root=Path(__file__).resolve().parents[1]
    source=read_interactions(root / "data/SMRTnet_data.txt")
    prepared=prepare_interaction_dataset(source)
    graph=DenseGraphs.from_graphs(load_cache(root / "retrieval/runs/local_structure_audit/graphs.pt",prepared)["graphs"])
    rows=[]
    for fold in range(1,6):
        cache=np.load(root / f"retrieval/runs/local_features/fold{fold}/features.npz")
        rf=torch.from_numpy(cache["rna"])
        cf=torch.from_numpy(cache["compound"])
        positions={int(c):i for i,c in enumerate(cache["compound_ids"])}
        ids,relevance=validation_relevance(released_cv_split(source,fold=fold).validation)
        queries=cf[[positions[c] for c in ids]]
        for condition in ("D","E01","E03"):
            for seed in (42,43,44):
                path=args.root / f"fold{fold}/{condition}_seed{seed}/best.pt"
                payload=torch.load(path,map_location="cpu",weights_only=False)
                model=LocalBiEncoder(seed=seed,condition=condition).eval()
                model.load_state_dict(payload["state_dict"],strict=True)
                with torch.inference_mode():
                    h=torch.cat([model.local_encoder(graph.subset(slice(i,i+256))) for i in range(0,len(rf),256)])
                    local=F.normalize(model.local_projection(h),dim=-1).numpy()
                    base=torch.cat([model.rna_projection(r[None]) for r in rf])
                    residual=model.alpha * model.fusion_projection(h)
                    ratios=residual.norm(dim=-1)/base.norm(dim=-1)
                    compound=torch.cat([model.encode_compound(r[None]) for r in queries]).numpy()
                    cosine=F.cosine_similarity(base,base+residual,dim=-1)
                metrics,_=evaluate_embeddings(local,compound,[f"rna_{i:06d}" for i in range(len(rf))],relevance)
                rows.append(dict(fold=fold,condition=condition,seed=seed,alpha=float(model.alpha),
                    local_only_recall100=metrics["recall@100"],local_only_recall500=metrics["recall@500"],
                    residual_ratio_median=float(ratios.median()),base_fused_cosine_mean=float(cosine.mean())))
        print(f"Local diagnostics fold {fold}",flush=True)
    pd.DataFrame(rows).to_csv(args.output,sep="\t",index=False)


if __name__=="__main__":
    main()
