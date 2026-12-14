"""Early GPU diagnostic on real Rfam rows while the other exports download."""
import argparse
import gzip
import os
from pathlib import Path
import subprocess
import time
import numpy as np
from retrieval.rna_scale_data import DEFAULT,ROOT,RNAFOLD,records,candidate,load,sha,dump,require_job


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--root",type=Path,default=DEFAULT);parser.add_argument("--device",default="cuda:0");args=parser.parse_args()
    require_job();root=args.root
    source=root/"raw/rfam.fasta.gz";meta=load(source.with_suffix(".json"))
    if sha(source)!=meta["sha256"]:raise ValueError("Unverified source export")
    rows=[];seen=set()
    with gzip.open(source,"rt") as f:
        for header,seq in records(f):
            value,reason=candidate(header,seq)
            if reason or value[4] in seen:continue
            seen.add(value[4]);rows.append(dict(sequence=value[4]))
            if len(rows)==1000:break
    result=subprocess.run([RNAFOLD,"--noPS","-d2"],input="".join(f">w{i}\n{r['sequence']}\n" for i,r in enumerate(rows)),capture_output=True,text=True,check=True)
    lines=result.stdout.splitlines()
    for i,line in enumerate(lines):
        if line.startswith(">w"):rows[int(line[2:])]["structure"]=lines[i+2].split()[0]
    import torch
    from retrieval.rna_scale_model import Model,memory,CHECKPOINT
    start=time.perf_counter();model=Model(args.device);model.sync();loaded=time.perf_counter()
    vectors=[]
    for startrow in range(0,len(rows),64):vectors.append(model.encode(rows[startrow:startrow+64])[0])
    values=np.concatenate(vectors);model.sync();encode_seconds=time.perf_counter()-loaded
    # Check the C branch against the previously audited frozen-feature training path.
    from retrieval.local_graph import DenseGraphs
    training=ROOT/"retrieval/runs/local_features/fold1/features.npz"
    with np.load(training) as data:features=torch.tensor(data["rna"][:8],device=args.device)
    graphs=torch.load(ROOT/"retrieval/runs/local_structure_audit/graphs.pt",map_location="cpu",weights_only=False)["graphs"][:8]
    original=[dict(sequence=g.sequence,structure=g.structure) for g in graphs]
    with torch.inference_mode():expected=model.model.encode_rna(features,DenseGraphs.from_graphs(graphs).to(args.device)).cpu().numpy()
    actual=model.encode(original)[0]
    np.testing.assert_allclose(actual,expected,atol=1e-3,rtol=1e-3)
    output=dict(status="passed",diagnostic_source="first 1000 eligible distinct Rfam windows; not population sample",
        source_sha256=meta["sha256"],windows=len(rows),model_load_seconds=loaded-start,encode_seconds=encode_seconds,
        windows_per_second=len(rows)/encode_seconds,shape=list(values.shape),memory=memory(),
        training_path_fixture_max_error=float(np.max(np.abs(actual-expected))),checkpoint_sha256=sha(CHECKPOINT),
        device=args.device,job_id=os.environ["JOB_ID"])
    if args.device.startswith("cuda"):
        output.update(gpu=torch.cuda.get_device_name(),torch_peak_allocated=torch.cuda.max_memory_allocated(),torch_peak_reserved=torch.cuda.max_memory_reserved())
    dump(root/("smoke_cpu.json" if args.device=="cpu" else "smoke.json"),output);print(output,flush=True)


if __name__=="__main__":main()
