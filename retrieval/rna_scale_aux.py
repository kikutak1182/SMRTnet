"""Common real-RNA cached-scoring supplement for five interaction methods."""
from __future__ import annotations
import argparse
import gc
import os
from pathlib import Path
import time
import numpy as np
from retrieval.rna_scale_data import ROOT,DEFAULT,load,dump,sha,require_job


def worker(root,method):
    import torch
    from retrieval.rna_scale_model import windows,memory,Model
    from retrieval.rna_scale_ann import latency
    from retrieval.rna_scale_run import check
    check(root);torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    if not torch.cuda.is_available():raise RuntimeError("Scheduled GPU needed")
    qmeta=load(root/"queries.json");qids=qmeta["common16_ids"];smiles=[qmeta["smiles"][i] for i in qids]
    for n in ([int(os.environ["SCALE_AUX_SIZE"])] if "SCALE_AUX_SIZE" in os.environ else (1000,10000,100000)):
        directory=root/"aux"/f"{method}_{n}";directory.mkdir(parents=True,exist_ok=True)
        if (directory/"report.json").exists():continue
        rows=windows(root,0,n);test=dict(compounds=smiles,windows=[(r["sequence"],r["structure"]) for r in rows])
        baseline=memory();started=time.perf_counter()
        if method in ("model_c","smrtnet"):
            model=Model();rf=torch.from_numpy(np.concatenate([np.load(root/"chunks"/f"raw{t:02d}.npy",mmap_mode="r") for t in range(1,(n+49999)//50000+1)])[:n].copy()).cuda()
            rawq=torch.from_numpy(np.load(root/"raw_queries.npy")[qids]).cuda()
            if method=="smrtnet":
                from retrieval.reranker import SMRTnetFusionHead
                head=SMRTnetFusionHead(model.backend._backbone).cuda().eval()
                def score_query(i):
                    return torch.cat([head(part,rawq[i][None].expand(len(part),-1)) for part in rf.split(256)])
            else:
                # Exactly the same Model C vectors used in the large ANN experiment.
                rv=torch.tensor(np.load(root/"embeddings.npy",mmap_mode="r")[:n].copy(),device="cuda")
                cq=torch.tensor(np.load(root/"queries.npy")[qids],device="cuda")
                def score_query(i):return rv@cq[i]
        else:
            from retrieval.external_benchmark_models import build,rnasmol_inputs,deeprna_inputs,deep_cache
            trained=ROOT/f"retrieval/runs/external_benchmark_20261117_r2/{method}/seed42/final.pt"
            report=load(trained.with_name("training.json"))
            if report["status"]!="passed" or report["checkpoint_sha256"]!=sha(trained):raise ValueError("Unverified comparator checkpoint")
            trainer=build(method,42);trainer.restore(torch.load(trained,map_location="cpu",weights_only=False)["state"]);trainer.model.eval()
            if method=="smartbind":
                from smartbind.preprocess import convert_smiles_to_pf2
                del trainer.prefix,trainer.fp2,trainer.cache,trainer.known,trainer.positive,trainer.negative,trainer.explicit
                with torch.no_grad():
                    rna=[]
                    for start in range(0,n,64):
                        _,_,tokens=trainer.model.batch_converter([(str(i),r["sequence"]) for i,r in enumerate(rows[start:start+64])])
                        x=trainer.model.rna_fm_model(tokens.cuda(),repr_layers=[12])["representations"][12][:,1:-1].mean(1)
                        rna.append(torch.nn.functional.normalize(trainer.model.rna_featurizer(x),dim=-1))
                    rv=torch.cat(rna);cq=torch.nn.functional.normalize(trainer.model.smol_featurizer(torch.tensor(np.array([convert_smiles_to_pf2(s) for s in smiles],dtype=np.float32),device="cuda")),dim=-1)
                def score_query(i):return rv@cq[i]
            else:
                adapter=trainer.adapter;adapter.features=None
                if method=="rnasmol":
                    dump(directory/"data/rnasmol_folded.json",{r["sequence"]:r["structure"] for r in rows})
                    rnasmol_inputs(directory,adapter,test);adapter.cache()
                    microbatch=1024
                else:
                    deeprna_inputs(adapter,test);deep_cache(adapter);microbatch=16
                def score_query(i):
                    outputs=[]
                    for start in range(0,n,microbatch):
                        ids=np.arange(start,min(start+microbatch,n))
                        pairs=np.stack([np.full(len(ids),i),ids,np.zeros(len(ids),dtype=int)],axis=1)
                        outputs.append(adapter.fast_pairs(pairs))
                    return torch.cat(outputs)
                with torch.no_grad():
                    probe=np.array([[i,i,0] for i in range(4)])
                    torch.testing.assert_close(adapter.direct(probe),adapter.fast_pairs(probe),rtol=5e-5,atol=5e-5)
        torch.cuda.synchronize();precompute=time.perf_counter()-started;resident=memory();torch.cuda.reset_peak_memory_stats()
        times=[];tops=[]
        with torch.no_grad():
            score_query(0);torch.cuda.synchronize()
            for round_id in range(3):
                for i in np.random.default_rng(42+round_id).permutation(16):
                    torch.cuda.synchronize();t=time.perf_counter_ns()
                    scores=score_query(int(i));top=torch.topk(scores,100).indices.cpu().numpy()
                    torch.cuda.synchronize();times.append(dict(query_id=int(qids[i]),round=round_id,ms=(time.perf_counter_ns()-t)/1e6))
                    if not torch.isfinite(scores).all():raise ValueError("Nonfinite auxiliary scores")
                    tops.append(top)
        np.save(directory/"top100.npy",np.stack(tops));dump(directory/"timings.json",times)
        dump(directory/"report.json",dict(status="passed",method=method,n=n,queries=16,rounds=3,latency=latency([t["ms"] for t in times]),
            precompute_seconds=precompute,baseline=baseline,resident=resident,memory=memory(),
            torch_peak_allocated=torch.cuda.max_memory_allocated(),torch_peak_reserved=torch.cuda.max_memory_reserved(),
            gpu=torch.cuda.get_device_name(),scope="cached RNA and chemical representations; native scoring plus GPU top100 and CPU result transfer; input encoding excluded",
            smrtnet_condition="single public CV1 fusion reference" if method=="smrtnet" else None,
            protocol_sha256=sha(root/"protocol.json"),job_id=os.environ["JOB_ID"]))
        # Each size runs in its own subprocess, so no smaller catalogue remains resident.


def main():
    import subprocess,sys
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,default=DEFAULT);p.add_argument("--method",required=True);p.add_argument("--isolated",action="store_true");p.add_argument("--size",type=int)
    a=p.parse_args();require_job()
    if a.isolated:
        # Size restriction is passed to the worker through an explicit environment variable.
        os.environ["SCALE_AUX_SIZE"]=str(a.size);worker(a.root,a.method)
    else:
        for n in (1000,10000,100000):
            subprocess.run([sys.executable,"-m","retrieval.rna_scale_aux","--root",str(a.root),"--method",a.method,"--isolated","--size",str(n)],check=True)


if __name__=="__main__":main()
