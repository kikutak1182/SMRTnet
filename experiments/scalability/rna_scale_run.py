"""Freeze, submit, and collect the real-RNA scale experiment (no login-node model work)."""
from __future__ import annotations
import argparse
import csv
import os
from pathlib import Path
import subprocess
import time
from retrieval.rna_scale_data import ROOT,DEFAULT,SOURCES,BASE,dump,load,sha,require_job


def plan(root):
    path=root/"protocol.json"
    if path.exists():raise FileExistsError("Protocol already exists")
    code=[ROOT/"retrieval"/p for p in ("rna_scale_data.py","rna_scale_model.py","rna_scale_ann.py","rna_scale_aux.py","rna_scale_run.py","run_rna_scale.sh","local_encoder.py","local_graph.py")]
    checkpoint=ROOT/"retrieval/runs/external_benchmark_20261117_r2/model_c/seed42/final.pt"
    model=load(checkpoint.with_name("training.json"))
    if model["status"]!="passed" or sha(checkpoint)!=model["checkpoint_sha256"]:raise ValueError("Full-source Model C is not verified")
    inputs=[checkpoint,checkpoint.with_name("training.json"),ROOT/"data/SMRTnet_data.txt",ROOT/"data/SMRTnet_benchmark.txt"]
    root.mkdir(exist_ok=True,parents=True);(root/"logs").mkdir(exist_ok=True)
    dump(path,dict(date="2026-11-17",source_population="RNAcentral release28 union of five expert-database exports, full scans; not a uniform sample of all RNAcentral",
        source_urls=[BASE+s+".fasta.gz" for s in SOURCES],target_unique_parents=1000000,target_unique_windows=1000000,
        representation="one deterministic real 31nt subsequence per unique parent; standalone RNAfold -d2; hash-ordered nested corpus",
        sizes=[100000,300000,1000000],dimension=128,dtype="float32",model=dict(condition="C",seed=42,epochs=57,checkpoint_sha256=model["checkpoint_sha256"]),
        sources_license="RNAcentral >=20 CC0; no email/contact",metadata_storage="audited SQLite and TSV instead of Parquet; no additional runtime dependency",
        query_count=512,query_split=[256,256],query_selection="canonical supported SMILES in fixed hash order; input compatibility only, no binding-label or performance selection",
        index_selection="validation mean exact-ID ANN-Recall@100 >=99%, minimum validation p50; final query set not used for tuning",
        hnsw=dict(M=[16,32],efConstruction=200,efSearch=[100,200,400,800,1600,3200]),
        ivf=dict(nlist={"100000":[256,1024],"300000":[512,2048],"1000000":[1024,4096]},nprobe="8/16/32/64/128/256/512 if <= nlist, plus exhaustive nlist fallback",training_samples_max=200000),
        repeats=3,build_seeds=[42,43,44],rounds=20,online_rounds=5,threads=[1,2,8],k=[10,100,500],
        scopes=["native cached scoring/index-only", "SMILES-to-result with resident model, RNA records/vectors/index/metadata", "index/model loading and first result"],
        auxiliary=dict(methods=["model_c","smrtnet","smartbind","rnasmol","deeprna"],sizes=[1000,10000,100000],queries=16,rounds=3,
            scope="cached RNA and chemical representations; original scoring and top100",smrtnet="single public CV1 reference, not five-model ensemble"),
        limitations=["Real source sequences; predicted window structures, not experimental full-parent structures",
            "No experimental binding accuracy claim from unlabelled RNA corpus", "Index-only input checks included, RNA ID mapping excluded",
            "CPU vs GPU online results can differ slightly due to floating point; fixture error is recorded",
            "Uncontrolled OS page cache; fresh-process startup is not guaranteed cold-disk startup"],
        code={str(p):sha(p) for p in code},inputs={str(p):sha(p) for p in inputs}))


def check(root):
    protocol=load(root/"protocol.json")
    for path,digest in {**protocol["code"],**protocol["inputs"]}.items():
        if sha(path)!=digest:raise ValueError(f"Frozen source/model changed: {path}")
    inventory=load(root/"data/inventory.json")
    if inventory["status"]!="passed" or inventory["unique_window_sequences"]!=1000000:raise ValueError("Real RNA preparation incomplete")
    windows=root/"data/windows.tsv"
    if sha(windows)!=inventory["files"][str(windows)]:raise ValueError("RNA catalogue changed")
    return protocol


def submit(root):
    # Input RNA generation may still be queued; all model workers check it after holds finish.
    protocol=load(root/"protocol.json")
    for path,digest in protocol["code"].items():
        if sha(path)!=digest:raise ValueError("Code changed after freeze")
    jobs_path=root/"jobs.json";jobs=load(jobs_path) if jobs_path.exists() else []
    def job(name,module,args,holds,*,gpu=False,array=None,slots=1,memory=8,hours=12,tc=1,runtime="local"):
        old=[j for j in jobs if j["name"]==name]
        if old:return old[0]["job_id"]
        queue="h.q" if gpu else "tsmall"
        command=["qsub","-terse","-N",name,"-q",queue,"-pe","OpenMP",str(slots),"-l",
            f"mem_req={memory}g,h_vmem=32g,h_rt={hours:02d}:00:00"+(",gpu=1" if gpu else ""),
            "-cwd","-j","y","-o",str(root/"logs"/(name+(".$TASK_ID.log" if array else ".log"))),
            "-v",f"SMRTNET_ROOT={ROOT},SCALE_ROOT={root},SCALE_RUNTIME={runtime}"]
        if holds:command.extend(["-hold_jid",",".join(holds)])
        if not gpu:command.extend(["-l","h=tn8.spatialomics.local"])
        if array:command.extend(["-t",array,"-tc",str(tc)])
        command.extend([str(ROOT/"retrieval/run_rna_scale.sh"),module,*args])
        answer=subprocess.check_output(command,text=True).strip();identifier=answer.split(".")[0]
        jobs.append(dict(name=name,job_id=identifier,response=answer,command=command,holds=holds,submitted_at=time.strftime("%Y-%m-%dT%H:%M:%S%z")))
        dump(jobs_path,jobs);print(name,answer,flush=True);return identifier
    preparation=next(j["job_id"] for j in jobs if j["name"]=="rscale_prepare")
    pilot=job("rscale_pilot","model",["pilot"],[preparation],gpu=True,slots=2,memory=8,hours=2)
    encode=job("rscale_encode","model",["encode"],[pilot],gpu=True,array="1-20",slots=2,memory=8,hours=24)
    assembled=job("rscale_assemble","model",["assemble"],[encode],slots=2,memory=4,hours=2)
    gold=job("rscale_gold","ann",["gold"],[assembled],array="1-3",hours=8)
    builds=job("rscale_build","ann",["build"],[gold],array="1-36",tc=2,hours=24)
    selected=job("rscale_select","ann",["select"],[builds],memory=2,hours=1)
    measurements=[]
    for threads in (1,2,8):
        measurements.append(job(f"rscale_measure_t{threads}","ann",["group","--threads",str(threads)],[selected],array="1-9",slots=threads,memory=8 if threads==1 else 2,tc=1,hours=24))
    gpuonline=job("rscale_online_gpu","ann",["online-group","--device","cuda:0"],[selected],gpu=True,array="1-9",slots=2,memory=8,hours=24)
    cpuonline=job("rscale_online_cpu","ann",["online-group","--device","cpu"],[selected],array="1-9",slots=2,memory=8,hours=24)
    auxiliary=[]
    for method in protocol["auxiliary"]["methods"]:
        auxiliary.append(job(f"rscale_aux_{method}","aux",["--method",method],[assembled],gpu=True,slots=2,memory=8,hours=24,runtime=method if method in ("smartbind","rnasmol","deeprna") else "local"))
    job("rscale_collect","run",["collect"],[*measurements,gpuonline,cpuonline,*auxiliary],slots=2,memory=4,hours=2)


def collect(root):
    require_job();protocol=check(root)
    from retrieval.rna_scale_ann import quality,SIZES,choose_paths
    import numpy as np
    selection=load(root/"ann/selection.json");index_rows=[];online_rows=[];aux_rows=[]
    for n in SIZES:
        for repeat in range(3):
            choices=choose_paths(selection,n,repeat)
            for backend in choices:
                for threads in (1,2,8):
                    directory=root/"measure"/f"{n}_{repeat}_{backend}_t{threads}"
                    report=load(directory/"report.json")
                    if report["status"]!="passed" or report["protocol_sha256"]!=sha(root/"protocol.json"):raise ValueError("Missing/changed search result")
                    for k in (10,100,500):
                        recomputed=quality(np.load(root/"ann"/f"gold{n}"/f"ids{k}.npy")[256:],np.load(directory/f"ids{k}.npy"))
                        if recomputed!=report["quality"][str(k)]:raise ValueError("ANN quality replay differs")
                    timing=load(directory/"timings.json")
                    from retrieval.rna_scale_ann import latency
                    if latency([t["ms"] for t in timing])!=report["latency"]:raise ValueError("Latency recomputation differs")
                    index_rows.append(dict(n=n,repeat=repeat,backend=backend,threads=threads,
                        **report["latency"],ann_recall100=report["quality"]["100"]["mean"],
                        resident_rss_bytes=report["after_load"]["rss_bytes"],peak_rss_bytes=report["memory"]["peak_rss_bytes"],
                        index_bytes=report["serialized_index_bytes"],host=report["host"]))
                for device in ("cpu","cuda_0"):
                    report=load(root/"online"/f"{device}_{n}_{repeat}_{backend}"/"report.json")
                    if report["status"]!="passed":raise ValueError("Missing online result")
                    online_rows.append(dict(n=n,repeat=repeat,backend=backend,device=device,**report["latency"],
                        peak_rss_bytes=report["memory"]["peak_rss_bytes"],startup_seconds=report["startup_first_result_seconds"]))
    for method in protocol["auxiliary"]["methods"]:
        for n in (1000,10000,100000):
            report=load(root/"aux"/f"{method}_{n}"/"report.json")
            if report["status"]!="passed":raise ValueError("Missing auxiliary measurement")
            aux_rows.append(dict(method=method,n=n,**report["latency"],precompute_seconds=report["precompute_seconds"],peak_rss_bytes=report["memory"]["peak_rss_bytes"]))
    report_dir=ROOT/"reports/real_rna_scale_20261117";report_dir.mkdir(parents=True,exist_ok=True)
    for name,rows in (("index",index_rows),("online",online_rows),("five_methods_cached",aux_rows)):
        with (report_dir/f"{name}.csv").open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for backend in ("flat","hnsw","ivf"):
        entries=[r for r in index_rows if r["backend"]==backend and r["threads"]==1]
        if not entries:continue
        points=sorted({r["n"] for r in entries})
        axes[0].plot(points,[np.mean([r["p50_ms"] for r in entries if r["n"]==n]) for n in points],marker="o",label=backend)
        axes[1].plot(points,[np.mean([r["resident_rss_bytes"]/2**20 for r in entries if r["n"]==n]) for n in points],marker="o",label=backend)
    for ax in axes:ax.set_xscale("log");ax.set_xlabel("Real RNA windows");ax.legend();ax.grid(alpha=.2)
    axes[0].set_ylabel("Median search latency (ms)");axes[1].set_ylabel("Resident RSS (MiB)")
    fig.tight_layout();fig.savefig(report_dir/"scaling.png",dpi=180);fig.savefig(report_dir/"scaling.pdf");plt.close(fig)
    lines=["# Real-RNA scale benchmark","","One distinct source RNA per unique 31nt window; standalone RNAfold structure; Model C seed42 / 57 epochs.","", "| N | Backend | P50 ms | P95 ms | RAM MiB | ANN-Recall@100 |","|---:|---|---:|---:|---:|---:|"]
    for n in SIZES:
        for backend in ("flat","hnsw","ivf"):
            rows=[r for r in index_rows if r["n"]==n and r["backend"]==backend and r["threads"]==1]
            if rows:lines.append(f"| {n:,} | {backend} | {np.mean([r['p50_ms'] for r in rows]):.3f} | {np.mean([r['p95_ms'] for r in rows]):.3f} | {np.mean([r['resident_rss_bytes']/2**20 for r in rows]):.1f} | {np.mean([r['ann_recall100'] for r in rows]):.4f} |")
    lines += ["","![Scaling](scaling.png)","","Timing scopes are separate: index.csv is vector/index only; online.csv includes SMILES encoding and ID/parent mapping. five_methods_cached.csv excludes input encoders and uses a single public CV1 for SMRTnet.","","This measures computational performance, not experimental binding accuracy. See the frozen protocol and per-query records for scope, targets, hardware and variability."]
    (report_dir/"report.md").write_text("\n".join(lines)+"\n")
    dump(report_dir/"verification.json",dict(status="passed",protocol_sha256=sha(root/"protocol.json"),
        catalogue=load(root/"data/inventory.json"),embedding_manifest=load(root/"embeddings.json"),index_rows=len(index_rows),online_rows=len(online_rows),auxiliary_rows=len(aux_rows),
        ranking_and_latency_recomputed=True,source="real RNAcentral release28 fixed five-database union"))


def main():
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("plan","submit","collect"));p.add_argument("--root",type=Path,default=DEFAULT)
    a=p.parse_args();globals()[a.stage](a.root.resolve())


if __name__=="__main__":main()
