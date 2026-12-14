"""Audit raw RNA structures and cache conservative, window-aware PyG graphs."""
import argparse
from collections import Counter
import json
from pathlib import Path

import pandas as pd

from retrieval.dataset import read_interactions, prepare_interaction_dataset
from retrieval.local_graph import build_cache


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data/SMRTnet_data.txt"))
    p.add_argument("--output-dir", type=Path, required=True)
    args = p.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    frame = prepare_interaction_dataset(read_interactions(args.data))
    cache = build_cache(frame, args.output_dir / "graphs.pt")
    positives = Counter(frame.loc[frame.Label == "1", "RNAID"])
    rows = [dict(rna_id=g.rna_id, center_motif=g.center_motif, local_size=int(g.local_mask.sum()),
                 unresolved_count=int(g.unresolved_mask.sum()), boundary_censored=g.boundary_censored,
                 positive_pairs=positives[g.rna_id], sequence=g.sequence, raw_structure=g.structure,
                 motif_proxy=g.motif_proxy) for g in cache["graphs"]]
    df = pd.DataFrame(rows)
    df.to_csv(args.output_dir / "rna_audit.tsv", sep="\t", index=False)
    df.groupby("center_motif").agg(rnas=("rna_id", "count"), positive_pairs=("positive_pairs", "sum"),
        mean_local_size=("local_size", "mean")).to_csv(args.output_dir / "motif_frequencies.tsv", sep="\t")
    summary = dict(rnas=len(rows), graph_parse_success=len(rows),
                   raw_balanced_count=int((~df.boundary_censored).sum()),
                   boundary_censored_count=int(df.boundary_censored.sum()),
                   boundary_censored_fraction=float(df.boundary_censored.mean()),
                   local_size_quantiles={str(k):float(v) for k,v in df.local_size.quantile([0,.25,.5,.75,.95,1]).items()},
                   catalogue_sha256=cache["catalogue_sha256"], policy=cache["policy"],
                   motif_caveat="Motifs of an in-window proxy, not complete native motifs; unmatched partners unknown")
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
