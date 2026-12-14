"""Independent CPU reload checks against saved GPU validation embeddings."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from retrieval.dataset import read_interactions, prepare_interaction_dataset, released_cv_split
from retrieval.local_graph import load_cache, DenseGraphs
from retrieval.local_encoder import LocalBiEncoder
from retrieval.local_experiment import embeddings, write_json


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
    graphs=load_cache(root / "retrieval/runs/local_structure_audit/graphs.pt",prepared)["graphs"]
    graph=DenseGraphs.from_graphs(graphs)
    rows=[]
    for fold in range(1,6):
        if not (args.root / f"fold{fold}/suite_completed.json").exists():
            raise ValueError("All folds must be complete")
        cache=np.load(root / f"retrieval/runs/local_features/fold{fold}/features.npz")
        rf=torch.from_numpy(cache["rna"])
        cf=torch.from_numpy(cache["compound"])
        positions={int(c):i for i,c in enumerate(cache["compound_ids"])}
        splits=released_cv_split(source,fold=fold)
        ids,relevance=validation_relevance(splits.validation)
        query=cf[[positions[c] for c in ids]]
        for path in sorted((args.root / f"fold{fold}").glob("*/best.pt")):
            checkpoint=torch.load(path,map_location="cpu",weights_only=False)
            manifest=checkpoint["manifest"]
            model=LocalBiEncoder(seed=manifest["seed"],condition=manifest["condition"]).eval()
            model.load_state_dict(checkpoint["state_dict"],strict=True)
            data=graph
            if manifest["condition"] == "D_allpool":
                data=DenseGraphs(graph.x,graph.adjacency,torch.ones_like(graph.motif_mask),graph.window_mask)
            rna,compound=embeddings(model,rf,query,data)
            saved=np.load(path.parent / "embeddings.npz")
            max_error=max(float(np.abs(rna-saved["rna"]).max()),float(np.abs(compound-saved["compound"]).max()))
            np.testing.assert_allclose(rna,saved["rna"],atol=1e-3,rtol=1e-4)
            np.testing.assert_allclose(compound,saved["compound"],atol=1e-3,rtol=1e-4)
            metrics,_=evaluate_embeddings(rna,compound,[f"rna_{i:06d}" for i in range(len(rf))],relevance)
            deltas={k:metrics[k]-checkpoint["selected"][k] for k in ("recall@100","recall@500","hit_rate@100","mrr@500")}
            rows.append(dict(fold=fold,condition=manifest["condition"],seed=manifest["seed"],
                             max_embedding_error=max_error,metric_deltas=deltas,
                             metrics_identical=all(abs(v)<1e-8 for v in deltas.values())))
        print(f"CPU verified fold {fold}",flush=True)
    write_json(args.output,dict(status="passed",checks=len(rows),all_embeddings_within_tolerance=True,
               metrics_identical_count=sum(r["metrics_identical"] for r in rows),rows=rows))


if __name__=="__main__":
    main()
