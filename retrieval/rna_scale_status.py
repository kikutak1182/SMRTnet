"""Read-only scale-experiment progress; never imports a model or submits jobs."""
import argparse
import json
from pathlib import Path
from retrieval.rna_scale_data import DEFAULT,ROOT,SOURCES,load


def status(root):
    raw=[]
    for source in SOURCES:
        complete=root/"raw"/f"{source}.fasta.json"
        part=root/"raw"/f"{source}.fasta.gz.part"
        raw.append(dict(source=source,complete=complete.exists(),bytes=load(complete)["bytes"] if complete.exists() else part.stat().st_size if part.exists() else 0))
    inventory=root/"data/inventory.json";pilot=root/"pilot.json"
    final=ROOT/"reports/real_rna_scale_20261117/verification.json"
    return dict(root=str(root),raw_sources=raw,downloaded_sources=sum(r["complete"] for r in raw),
        data=load(inventory) if inventory.exists() else {"status":"pending"},
        cpu_diagnostic=load(root/"smoke_cpu.json") if (root/"smoke_cpu.json").exists() else {"status":"pending"},
        gpu_diagnostic=load(root/"smoke.json") if (root/"smoke.json").exists() else {"status":"pending"},
        gpu_full_data_pilot=load(pilot) if pilot.exists() else {"status":"pending"},
        completed_embedding_chunks=len(list((root/"chunks").glob("chunk*.json"))),total_embedding_chunks=20,
        assembled_embeddings=(root/"embeddings.json").exists(),
        ann_builds=len(list((root/"ann").glob("*_*_*/report.json"))),
        ann_selection_frozen=(root/"ann/selection.json").exists(),
        index_measurement_reports=len(list((root/"measure").glob("*/report.json"))),
        online_reports=len(list((root/"online").glob("*/report.json"))),
        auxiliary_reports=len(list((root/"aux").glob("*/report.json"))),
        independently_verified_complete=final.exists() and load(final).get("status")=="passed")


def main():
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,default=DEFAULT);a=p.parse_args()
    print(json.dumps(status(a.root),ensure_ascii=False,indent=2))


if __name__=="__main__":main()
