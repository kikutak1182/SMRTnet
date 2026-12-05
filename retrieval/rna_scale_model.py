"""Scheduled Model C encoding and end-to-end search measurements."""
from __future__ import annotations
import argparse
import csv
import gc
import os
from pathlib import Path
import resource
import time

import numpy as np
from retrieval.rna_scale_data import ROOT, DEFAULT, dump, load, sha, require_job

CHECKPOINT=ROOT/"retrieval/runs/external_benchmark_20261117_r2/model_c/seed42/final.pt"


def windows(root, start=0, stop=None):
    import itertools
    with (root/"data/windows.tsv").open() as f:
        return list(itertools.islice(csv.DictReader(f,delimiter="\t"),start,stop))


def memory():
    import psutil
    process=psutil.Process()
    return dict(rss_bytes=process.memory_info().rss,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                pss_bytes=getattr(process.memory_full_info(),"pss",None))


class Model:
    def __init__(self, device="cuda:0"):
        import torch
        from torch import nn
        from rna_retrieval import ModelBundle
        from retrieval.local_encoder import LocalBiEncoder
        self.device=device
        torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        if device.startswith("cuda") and not torch.cuda.is_available():raise RuntimeError("Missing allocated GPU")
        report=load(CHECKPOINT.with_name("training.json"))
        if report["status"]!="passed" or sha(CHECKPOINT)!=report["checkpoint_sha256"]:raise ValueError("Unverified Model C")
        bundle=ModelBundle.load(ROOT/"model_distribution/rna_compound_model_epoch20_v1_r2",device=device)
        bundle.verify();self.backend=bundle._backend
        base=ROOT/"results/SMRTnet_model/SMRTnet_cv1.pth"
        expected=load(ROOT/"retrieval/runs/local_features/fold1/manifest.json")["backbone_sha256"]
        if sha(base)!=expected:raise ValueError("Fixed backbone changed")
        state=torch.load(base,map_location="cpu",weights_only=False)
        self.backend._backbone.load_state_dict(state.get("state_dict",state),strict=True)
        self.backend._freeze_molformer_random_features();self.backend._backbone.eval().requires_grad_(False)
        self.backend._rna_projection=nn.Identity();self.backend._compound_projection=nn.Identity()
        self.model=LocalBiEncoder(seed=42,condition="C").to(device).eval()
        self.model.load_state_dict(torch.load(CHECKPOINT,map_location="cpu",weights_only=False)["state"],strict=True)

    def sync(self):
        if self.device.startswith("cuda"):
            import torch
            torch.cuda.synchronize()

    def encode(self, rows):
        import torch
        from retrieval.local_graph import build_graph,DenseGraphs
        graphs=DenseGraphs.from_graphs([build_graph(r["sequence"],r["structure"],i) for i,r in enumerate(rows)]).to(self.device)
        with torch.inference_mode():
            raw=torch.cat([self.backend._encode_rna_one(r["sequence"],r["structure"]) for r in rows])
            output=self.model.encode_rna(raw,graphs).cpu().numpy().astype(np.float32)
        if output.shape!=(len(rows),128) or not np.isfinite(output).all():raise ValueError("Invalid Model C vectors")
        np.testing.assert_allclose(np.linalg.norm(output,axis=1),1,rtol=1e-5,atol=1e-5)
        return output,raw.cpu().numpy().astype(np.float32)

    def compound(self, smiles, raw=False):
        import torch
        with torch.inference_mode():
            feature=self.backend._encode_compound_one(smiles)
            result=self.model.encode_compound(feature).cpu().numpy().astype(np.float32)
        if not np.isfinite(result).all():raise ValueError("Nonfinite chemical vector")
        return (result,feature.cpu().numpy()) if raw else result


def query_candidates():
    import hashlib
    from rdkit import Chem
    values=set()
    for path,offset in ((ROOT/"data/SMRTnet_data.txt",0),(ROOT/"data/SMRTnet_benchmark.txt",1)):
        with path.open() as f:
            for row in csv.reader(f,delimiter="\t"):
                mol=Chem.MolFromSmiles(row[offset])
                if mol is not None:values.add(Chem.MolToSmiles(mol,isomericSmiles=True))
    return sorted(values,key=lambda s:hashlib.sha256(("20261117:"+s).encode()).hexdigest())


def pilot(root):
    import torch
    from retrieval.rna_scale_run import check
    check(root);rows=windows(root,0,1000)
    started=time.perf_counter();model=Model();model.sync();loaded=time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    vectors=[]
    for i in range(0,len(rows),64):vectors.append(model.encode(rows[i:i+64])[0])
    encoded=np.concatenate(vectors);model.sync();seconds=time.perf_counter()-loaded
    pairs=[];queries=[];raw=[];rejected=[]
    for smiles in query_candidates():
        try:
            vector,feature=model.compound(smiles,raw=True)
        except Exception as exc:
            rejected.append(dict(smiles=smiles,error=f"{type(exc).__name__}: {str(exc)[:200]}"));continue
        pairs.append(smiles);queries.append(vector[0]);raw.append(feature[0])
        if len(pairs)==512:break
    if len(pairs)!=512:raise ValueError("Insufficient supported unique real chemical queries")
    order=np.random.default_rng(20261117).permutation(512)
    queries=np.stack(queries)[order];raw=np.stack(raw)[order];pairs=[pairs[i] for i in order]
    np.save(root/"queries.npy",queries);np.save(root/"raw_queries.npy",raw)
    dump(root/"queries.json",dict(smiles=pairs,validation_ids=list(range(256)),test_ids=list(range(256,512)),
        common16_ids=list(range(256,512,16)),rejected=rejected,files={str(p):sha(p) for p in (root/"queries.npy",root/"raw_queries.npy")}))
    probe=encoded[:8].copy();del model;gc.collect();torch.cuda.empty_cache()
    fresh=Model();actual=fresh.encode(rows[:8])[0]
    np.testing.assert_allclose(actual,probe,rtol=3e-5,atol=3e-5)
    np.save(root/"pilot_vectors.npy",encoded)
    dump(root/"pilot.json",dict(status="passed",windows=len(rows),dimension=128,model_load_seconds=loaded-started,
        encode_seconds=seconds,windows_per_second=len(rows)/seconds,estimated_1m_encode_seconds=seconds*1000,
        estimated_time_only=True,strict_reload=True,max_reload_error=float(np.max(np.abs(actual-probe))),
        checkpoint_sha256=sha(CHECKPOINT),protocol_sha256=sha(root/"protocol.json"),memory=memory(),
        torch_peak_allocated=torch.cuda.max_memory_allocated(),torch_peak_reserved=torch.cuda.max_memory_reserved(),
        gpu=torch.cuda.get_device_name(),torch=torch.__version__,job_id=os.environ["JOB_ID"]))


def encode(root,task):
    import torch
    from retrieval.rna_scale_run import check
    protocol=check(root)
    pilot=load(root/"pilot.json")
    if pilot["status"]!="passed" or pilot["protocol_sha256"]!=sha(root/"protocol.json"):raise ValueError("Pilot has not passed")
    start=(task-1)*50000;stop=min(start+50000,1000000)
    directory=root/"chunks";directory.mkdir(exist_ok=True)
    report=directory/f"chunk{task:02d}.json"
    if report.exists():
        for path,digest in load(report)["files"].items():
            if sha(path)!=digest:raise ValueError("Changed completed chunk")
        return
    rows=windows(root,start,stop)
    if len(rows)!=stop-start:raise ValueError("Incomplete RNA chunk")
    output=directory/f"chunk{task:02d}.npy";rawfile=directory/f"raw{task:02d}.npy"
    values=np.lib.format.open_memmap(str(output)+".tmp",mode="w+",dtype="float32",shape=(len(rows),128))
    raw=np.lib.format.open_memmap(str(rawfile)+".tmp",mode="w+",dtype="float32",shape=(len(rows),256))
    model=Model();model.sync();torch.cuda.reset_peak_memory_stats();started=time.perf_counter()
    for offset in range(0,len(rows),64):
        a,b=model.encode(rows[offset:offset+64]);values[offset:offset+len(a)]=a;raw[offset:offset+len(b)]=b
        if offset%4096==0:print(task,offset,len(rows),flush=True)
    model.sync();values.flush();raw.flush();del values,raw
    Path(str(output)+".tmp").replace(output);Path(str(rawfile)+".tmp").replace(rawfile)
    dump(report,dict(status="passed",start=start,stop=stop,first_id=rows[0]["window_id"],last_id=rows[-1]["window_id"],
        files={str(p):sha(p) for p in (output,rawfile)},seconds=time.perf_counter()-started,memory=memory(),
        torch_peak_allocated=torch.cuda.max_memory_allocated(),torch_peak_reserved=torch.cuda.max_memory_reserved(),
        protocol_sha256=sha(root/"protocol.json"),job_id=os.environ["JOB_ID"]))


def assemble(root):
    from retrieval.rna_scale_run import check
    check(root)
    output=np.lib.format.open_memmap(str(root/"embeddings.npy")+".tmp",mode="w+",dtype="float32",shape=(1000000,128))
    for task in range(1,21):
        meta=load(root/"chunks"/f"chunk{task:02d}.json")
        if meta["status"]!="passed" or meta["protocol_sha256"]!=sha(root/"protocol.json"):raise ValueError("Incomplete or changed chunk")
        for path,digest in meta["files"].items():
            if sha(path)!=digest:raise ValueError("Chunk content changed")
        x=np.load(root/"chunks"/f"chunk{task:02d}.npy",mmap_mode="r")
        np.testing.assert_allclose(np.linalg.norm(x,axis=1),1,atol=1e-5,rtol=1e-5)
        output[meta["start"]:meta["stop"]]=x
    output.flush();del output
    Path(str(root/"embeddings.npy")+".tmp").replace(root/"embeddings.npy")
    dump(root/"embeddings.json",dict(status="passed",shape=[1000000,128],dtype="float32",sha256=sha(root/"embeddings.npy"),
        catalogue_sha256=sha(root/"data/windows.tsv"),protocol_sha256=sha(root/"protocol.json")))


def online(root,n,repeat,device,threads=1):
    from retrieval.rna_scale_run import check
    from retrieval.rna_scale_ann import search,latency,choose_paths
    import faiss
    check(root);faiss.omp_set_num_threads(threads)
    selection=load(root/"ann/selection.json");choices=choose_paths(selection,n,repeat)
    # One separate process per backend: no multiple resident indexes in memory.
    backend=os.environ.get("SCALE_BACKEND","flat");choice=choices[backend]
    baseline=memory();began=time.perf_counter();model=Model(device);model.sync();loaded_model=time.perf_counter()
    index=faiss.read_index(choice["path"])
    for key,val in choice["options"].items():
        if key=="efSearch":index.hnsw.efSearch=val
        elif key=="nprobe":index.nprobe=val
    # Account for the application's retained vectors, RNA records and ID map.
    resident_vectors=np.array(np.load(root/"embeddings.npy",mmap_mode="r")[:n])
    from rna_retrieval.records import RNARecord
    rows=windows(root,0,n)
    records=[RNARecord(r["window_id"],r["sequence"],r["structure"]) for r in rows]
    query_info=load(root/"queries.json");smiles=query_info["smiles"]
    def one(qid):
        model.sync();t=time.perf_counter_ns();q=model.compound(smiles[qid]);ids,scores=search(index,q,100)
        result=[dict(rna_id=records[int(i)].rna_id,urs=rows[int(i)]["urs"],start=int(rows[int(i)]["start"]),score=float(s)) for i,s in zip(ids[0],scores[0])]
        model.sync();return (time.perf_counter_ns()-t)/1e6,result
    _,first=one(256);startup=time.perf_counter()-began
    # Verify every returned position against the same frozen vector-space search.
    query_fixture_errors=[]
    for qid in (256,257):
        _,result=one(qid)
        q=model.compound(smiles[qid])
        fixture=np.load(root/"queries.npy")[qid:qid+1]
        np.testing.assert_allclose(q,fixture,atol=1e-3,rtol=1e-3)
        query_fixture_errors.append(float(np.max(np.abs(q-fixture))))
        ids,_=search(index,q,100)
        if [r["rna_id"] for r in result]!=[records[int(i)].rna_id for i in ids[0]]:raise ValueError("Online/index query results disagree")
    for qid in range(256,276):one(qid)
    timings=[];rng=np.random.default_rng(42+repeat)
    if device.startswith("cuda"):
        import torch
        torch.cuda.reset_peak_memory_stats()
    for _ in range(5):
        for qid in rng.permutation(np.arange(256,512)):
            ms,_=one(int(qid));timings.append(dict(query_id=int(qid),ms=ms))
    report=dict(status="passed",n=n,repeat=repeat,backend=backend,device=device,threads=threads,
        model_load_seconds=loaded_model-began,startup_first_result_seconds=startup,
        latency=latency([r["ms"] for r in timings]),baseline=baseline,memory=memory(),
        scope="SMILES preprocessing, chemical encoder, index search, ID and parent-coordinate mapping; warm model/index; query embedding recomputed",
        retained_records=len(records),retained_vector_bytes=resident_vectors.nbytes,options=choice["options"],
        query_fixture_max_error=max(query_fixture_errors),
        job_id=os.environ["JOB_ID"],host=__import__("socket").gethostname())
    if device.startswith("cuda"):
        import torch
        report.update(torch_peak_allocated=torch.cuda.max_memory_allocated(),torch_peak_reserved=torch.cuda.max_memory_reserved(),gpu=torch.cuda.get_device_name())
    directory=root/"online"/f"{device.replace(':','_')}_{n}_{repeat}_{backend}"
    dump(directory/"report.json",report);dump(directory/"timings.json",timings)


def main():
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("pilot","encode","assemble","online"));p.add_argument("--root",type=Path,default=DEFAULT)
    p.add_argument("--task",type=int);p.add_argument("--n",type=int);p.add_argument("--repeat",type=int,default=0);p.add_argument("--device",default="cuda:0");p.add_argument("--threads",type=int,default=1)
    a=p.parse_args();require_job()
    if a.stage=="pilot":pilot(a.root)
    elif a.stage=="encode":encode(a.root,a.task or int(os.environ["SGE_TASK_ID"]))
    elif a.stage=="assemble":assemble(a.root)
    else:online(a.root,a.n,a.repeat,a.device,a.threads)


if __name__=="__main__":main()
