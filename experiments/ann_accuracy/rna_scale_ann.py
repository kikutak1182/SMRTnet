"""Isolated FAISS construction, validation-only selection, and measurement."""
from __future__ import annotations
import argparse
import gc
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import numpy as np
from retrieval.rna_scale_data import DEFAULT,dump,load,sha,require_job

SIZES=(100000,300000,1000000)
VARIANTS=("hnsw16","hnsw32","ivfsmall","ivflarge")


def latency(values):
    x=np.asarray(values,dtype=float)
    return dict(samples=len(x),mean_ms=float(x.mean()),p50_ms=float(np.median(x)),
        p95_ms=float(np.percentile(x,95)),p99_ms=float(np.percentile(x,99)),qps=float(1000/x.mean()))


def search(index,queries,k):
    x=np.ascontiguousarray(queries,dtype=np.float32)
    if x.ndim!=2 or x.shape[1]!=index.d or not np.isfinite(x).all():raise ValueError("Invalid query")
    scores,ids=index.search(x,k)
    if (ids<0).any():raise ValueError("Incomplete ANN results")
    return ids,scores


def quality(gold,actual):
    recalls=np.array([len(set(a.tolist())&set(b.tolist()))/len(a) for a,b in zip(gold,actual)])
    return dict(mean=float(recalls.mean()),minimum=float(recalls.min()),p5=float(np.percentile(recalls,5)),
        fraction_ge99=float((recalls>=.99).mean()),per_query=recalls.tolist())


def setup(root,threads=1):
    from retrieval.rna_scale_run import check
    import faiss
    check(root);faiss.omp_set_num_threads(threads)
    meta=load(root/"embeddings.json")
    if meta["status"]!="passed" or meta["protocol_sha256"]!=sha(root/"protocol.json"):raise ValueError("Unverified embedding catalogue")
    # Full checksum was verified by assembly; each worker checks immutable file size.
    vectors=np.load(root/"embeddings.npy",mmap_mode="r")
    if vectors.shape!=(1000000,128):raise ValueError("Wrong corpus shape")
    qmeta=load(root/"queries.json")
    for p,digest in qmeta["files"].items():
        if sha(p)!=digest:raise ValueError("Changed queries")
    return faiss,vectors,np.load(root/"queries.npy")


def gold(root,task):
    faiss,vectors,queries=setup(root);n=SIZES[task-1]
    directory=root/"ann"/f"gold{n}";directory.mkdir(parents=True,exist_ok=True)
    from retrieval.rna_scale_model import memory
    baseline=memory();started=time.perf_counter();index=faiss.IndexFlatIP(128)
    for i in range(0,n,16384):index.add(np.ascontiguousarray(vectors[i:min(i+16384,n)]))
    built=time.perf_counter()-started
    path=directory/"index.faiss";faiss.write_index(index,str(path))
    for k in (10,100,500):
        ids=[];scores=[]
        for query in queries:
            a,b=search(index,query[None],k);ids.append(a[0]);scores.append(b[0])
        np.save(directory/f"ids{k}.npy",np.stack(ids));np.save(directory/f"scores{k}.npy",np.stack(scores))
    dump(directory/"report.json",dict(status="passed",n=n,path=str(path),sha256=sha(path),options={},
        baseline=baseline,memory=memory(),build_seconds=built,serialized_bytes=path.stat().st_size,
        faiss=faiss.__version__,host=socket.gethostname(),threads=1,protocol_sha256=sha(root/"protocol.json")))


def grid_task(task):
    i=task-1
    return SIZES[i//12],(i%12)//4,VARIANTS[i%4]


def build(root,task):
    faiss,vectors,queries=setup(root);n,repeat,variant=grid_task(task)
    directory=root/"ann"/f"{n}_{repeat}_{variant}";directory.mkdir(parents=True,exist_ok=True)
    if (directory/"report.json").exists():return
    from retrieval.rna_scale_model import memory
    baseline=memory();started=time.perf_counter();seed=42+repeat
    if variant.startswith("hnsw"):
        m=int(variant[4:]);index=faiss.IndexHNSWFlat(128,m,faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efConstruction=200
        rng=faiss.RandomGenerator(seed);index.hnsw.rng=rng
        options=[{"efSearch":e} for e in (100,200,400,800,1600,3200)]
        construction=dict(M=m,efConstruction=200,seed=seed)
    else:
        lists={100000:(256,1024),300000:(512,2048),1000000:(1024,4096)}[n]
        nlist=lists[variant=="ivflarge"]
        index=faiss.IndexIVFFlat(faiss.IndexFlatIP(128),128,nlist,faiss.METRIC_INNER_PRODUCT)
        index.cp.seed=seed
        training_ids=np.sort(np.random.default_rng(seed).choice(n,min(n,200000),replace=False))
        train=np.ascontiguousarray(vectors[training_ids]);index.train(train);del train
        options=[{"nprobe":v} for v in sorted(set([x for x in (8,16,32,64,128,256,512) if x<=nlist]+[nlist]))]
        construction=dict(nlist=nlist,seed=seed,training_samples=len(training_ids))
    for start in range(0,n,16384):index.add(np.ascontiguousarray(vectors[start:min(start+16384,n)]))
    built=time.perf_counter()-started
    path=directory/"index.faiss";faiss.write_index(index,str(path));build_memory=memory()
    expected=np.load(root/"ann"/f"gold{n}"/"ids100.npy")[:256]
    trials=[]
    for opt in options:
        configure(index,opt)
        actual=search(index,queries[:256],100)[0]
        # A small, fixed validation timing pass chooses settings, then test remains untouched.
        for q in queries[:8]:search(index,q[None],100)
        times=[]
        for qid in np.random.default_rng(seed).permutation(256):
            t=time.perf_counter_ns();search(index,queries[qid:qid+1],100);times.append((time.perf_counter_ns()-t)/1e6)
        trials.append(dict(options=opt,quality=quality(expected,actual),latency=latency(times)))
    dump(directory/"report.json",dict(status="passed",n=n,repeat=repeat,variant=variant,path=str(path),
        sha256=sha(path),construction=construction,build_seconds=built,baseline=baseline,build_memory=build_memory,
        memory=memory(),serialized_bytes=path.stat().st_size,validation_trials=trials,faiss=faiss.__version__,
        host=socket.gethostname(),threads=1,protocol_sha256=sha(root/"protocol.json")))


def configure(index,options):
    for key,value in options.items():
        if key=="efSearch":index.hnsw.efSearch=value
        elif key=="nprobe":index.nprobe=value


def select(root):
    from retrieval.rna_scale_run import check
    check(root);result={}
    for n in SIZES:
        gold_report=load(root/"ann"/f"gold{n}"/"report.json")
        for repeat in range(3):
            choices={"flat":dict(path=gold_report["path"],sha256=gold_report["sha256"],options={},variant="flat")}
            for backend in ("hnsw","ivf"):
                valid=[]
                for variant in [v for v in VARIANTS if v.startswith(backend)]:
                    report=load(root/"ann"/f"{n}_{repeat}_{variant}"/"report.json")
                    if report["status"]!="passed" or report["protocol_sha256"]!=sha(root/"protocol.json"):raise ValueError("Changed ANN build")
                    for trial in report["validation_trials"]:
                        if trial["quality"]["mean"]>=.99:
                            valid.append(dict(path=report["path"],sha256=report["sha256"],options=trial["options"],variant=variant,
                                validation_quality=trial["quality"],validation_latency=trial["latency"]))
                if valid:choices[backend]=min(valid,key=lambda x:x["validation_latency"]["p50_ms"])
            result[f"{n}_{repeat}"]=choices
    dump(root/"ann/selection.json",dict(status="frozen",choices=result,criterion="minimum validation p50 with mean ANN recall >= .99; test not consulted",protocol_sha256=sha(root/"protocol.json")))


def choose_paths(selection,n,repeat):return selection["choices"][f"{n}_{repeat}"]


def measure(root,n,repeat,backend,threads):
    faiss,vectors,queries=setup(root,threads)
    from retrieval.rna_scale_model import memory
    choice=choose_paths(load(root/"ann/selection.json"),n,repeat)[backend]
    if sha(choice["path"])!=choice["sha256"]:raise ValueError("Changed selected index")
    baseline=memory();started=time.perf_counter();index=faiss.read_index(choice["path"]);configure(index,choice["options"])
    first=search(index,queries[256:257],100);startup=time.perf_counter()-started
    loaded_memory=memory()
    for q in queries[256:276]:search(index,q[None],100)
    timing=[];rng=np.random.default_rng(20261117+repeat)
    for round_id in range(20):
        for qid in rng.permutation(np.arange(256,512)):
            t=time.perf_counter_ns();search(index,queries[qid:qid+1],100)
            timing.append(dict(round=round_id,query_id=int(qid),ms=(time.perf_counter_ns()-t)/1e6))
    batch_results={}
    for batch in (32,128):
        times=[]
        for _ in range(20):
            t=time.perf_counter();search(index,queries[256:256+batch],100);times.append(time.perf_counter()-t)
        batch_results[str(batch)]=dict(median_seconds=float(np.median(times)),qps=float(batch/np.median(times)))
    qualities={};extra={}
    path=root/"measure"/f"{n}_{repeat}_{backend}_t{threads}"
    path.mkdir(parents=True,exist_ok=True)
    for k in (10,100,500):
        actual=search(index,queries[256:],k)[0]
        np.save(path/f"ids{k}.npy",actual)
        reference=np.load(root/"ann"/f"gold{n}"/f"ids{k}.npy")[256:]
        qualities[str(k)]=quality(reference,actual)
        values=[]
        for q in queries[256:288]:
            t=time.perf_counter_ns();search(index,q[None],k);values.append((time.perf_counter_ns()-t)/1e6)
        extra[str(k)]=latency(values)
    dump(path/"timings.json",timing)
    dump(path/"report.json",dict(status="passed",n=n,repeat=repeat,backend=backend,threads=threads,
        options=choice["options"],variant=choice["variant"],latency=latency([x["ms"] for x in timing]),
        batch=batch_results,quality=qualities,extra_k_latency=extra,baseline=baseline,after_load=loaded_memory,memory=memory(),
        startup_first_result_seconds=startup,serialized_index_bytes=Path(choice["path"]).stat().st_size,
        scope="query array validation + FAISS index.search; encoder and ID mapping excluded",
        host=socket.gethostname(),faiss=faiss.__version__,numpy=np.__version__,job_id=os.environ["JOB_ID"],protocol_sha256=sha(root/"protocol.json")))


def group(root,task,online=False,device="cuda:0",threads=1):
    n=SIZES[(task-1)//3];repeat=(task-1)%3
    choices=choose_paths(load(root/"ann/selection.json"),n,repeat)
    for backend in np.random.default_rng(42+repeat).permutation(list(choices)):
        env=dict(os.environ,SCALE_BACKEND=backend)
        if online:
            command=[sys.executable,"-m","retrieval.rna_scale_model","online","--root",str(root),"--n",str(n),"--repeat",str(repeat),"--device",device,"--threads",str(threads)]
        else:
            command=[sys.executable,"-m","retrieval.rna_scale_ann","measure","--root",str(root),"--n",str(n),"--repeat",str(repeat),"--backend",backend,"--threads",str(threads)]
        subprocess.run(command,env=env,check=True)


def main():
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("gold","build","select","measure","group","online-group"));p.add_argument("--root",type=Path,default=DEFAULT)
    p.add_argument("--task",type=int);p.add_argument("--n",type=int);p.add_argument("--repeat",type=int,default=0);p.add_argument("--backend",default="flat");p.add_argument("--threads",type=int,default=1);p.add_argument("--device",default="cuda:0")
    a=p.parse_args();require_job();task=a.task or (int(os.environ["SGE_TASK_ID"]) if os.environ.get("SGE_TASK_ID","").isdigit() else 1)
    if a.stage=="gold":gold(a.root,task)
    elif a.stage=="build":build(a.root,task)
    elif a.stage=="select":select(a.root)
    elif a.stage=="measure":measure(a.root,a.n,a.repeat,a.backend,a.threads)
    else:group(a.root,task,a.stage=="online-group",a.device,a.threads)


if __name__=="__main__":main()
