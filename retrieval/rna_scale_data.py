"""Scheduled acquisition and audited real-RNA window catalogue construction."""
from __future__ import annotations
import argparse
from collections import Counter
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "retrieval/runs/real_rna_scale_20261117"
SOURCES = ("rfam", "noncode", "refseq", "mirbase", "gtrnadb")
BASE = "https://ftp.ebi.ac.uk/pub/databases/RNAcentral/releases/28.0/sequences/by-database/"
RNAFOLD = "/home/condauser/miniforge3/envs/prokka-1.14.5/bin/RNAfold"


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024), b""):h.update(chunk)
    return h.hexdigest()


def dump(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
    temp.replace(path)


def load(path):return json.loads(Path(path).read_text())


def require_job():
    if not os.environ.get("JOB_ID"):raise RuntimeError("Use qsub for acquisition, preparation and model work")


def fold_command(slots):
    slots=int(slots)
    if slots<1:raise ValueError("Positive allocated CPU count required")
    return [RNAFOLD,"--noPS","-d2",f"--jobs={slots}"]


def records(stream):
    header, parts = None, []
    for line in stream:
        line=line.strip()
        if line.startswith(">"):
            if header is not None:yield header,"".join(parts)
            header,parts=line[1:],[]
        elif line:parts.append(line)
    if header is not None:yield header,"".join(parts)


def candidate(header, sequence, seed=20261117):
    sequence=sequence.upper().replace("T","U")
    if len(sequence)<31:return None,"short"
    if set(sequence)-set("ACGU"):return None,"ambiguous_bases"
    parent=hashlib.sha256(sequence.encode()).hexdigest()
    h=hashlib.sha256(f"{seed}:{parent}".encode()).hexdigest()
    start=int(h[:16],16) % (len(sequence)-30)
    identifier=header.split()[0]
    return (parent,identifier.split("_")[0],len(sequence),start,sequence[start:start+31],h,header),None


def download(root, task):
    require_job()
    source=SOURCES[task-1]; directory=root/"raw";directory.mkdir(parents=True,exist_ok=True)
    path=directory/f"{source}.fasta.gz"; meta=path.with_suffix(".json")
    if meta.exists():
        if sha(path)!=load(meta)["sha256"]:raise ValueError("Changed raw file")
        return
    url=BASE+path.name
    with urllib.request.urlopen(urllib.request.Request(url,method="HEAD"),timeout=60) as r:
        headers=dict(r.headers); expected=int(r.headers["Content-Length"])
    part=path.with_suffix(path.suffix+".part")
    subprocess.run(["curl","--fail","--location","--retry","6","--retry-delay","5",
        "--connect-timeout","60","--max-time","43200","--continue-at","-","--output",str(part),url],check=True)
    if part.stat().st_size!=expected:raise ValueError("Incomplete download")
    part.replace(path)
    dump(meta,dict(source=source,release="28.0",url=url,headers=headers,bytes=expected,
        sha256=sha(path),job_id=os.environ["JOB_ID"],downloaded_at=time.strftime("%Y-%m-%dT%H:%M:%S%z")))


def prepare(root, target=1000000):
    require_job(); start=time.monotonic()
    output=root/"data";output.mkdir(exist_ok=True)
    if (output/"inventory.json").exists():return
    database=output/"parents.sqlite"
    db=sqlite3.connect(database)
    db.execute("PRAGMA journal_mode=WAL");db.execute("PRAGMA synchronous=NORMAL")
    db.execute("CREATE TABLE IF NOT EXISTS parents (parent_sha TEXT PRIMARY KEY, urs TEXT, length INTEGER, start INTEGER, sequence TEXT, priority TEXT, header TEXT, source_bits INTEGER) WITHOUT ROWID")
    # Restart is deliberately idempotent; repeated rows only OR provenance bits.
    progress=output/"source_scan_progress.json"
    prior=load(progress) if progress.exists() else {"complete_sources":[],"counts":{}}
    counts=Counter(prior["counts"]);source_meta=[]
    for bit,source in enumerate(SOURCES):
        path=root/"raw"/f"{source}.fasta.gz";meta=load(path.with_suffix(".json"))
        if sha(path)!=meta["sha256"]:raise ValueError("Changed raw input")
        source_meta.append(meta)
        if source in prior["complete_sources"]:continue
        with gzip.open(path,"rt") as f:
            for header,sequence in records(f):
                counts[source+"_records"]+=1
                row,reason=candidate(header,sequence)
                if reason:counts[source+"_excluded_"+reason]+=1;continue
                db.execute("INSERT INTO parents VALUES (?,?,?,?,?,?,?,?) ON CONFLICT(parent_sha) DO UPDATE SET source_bits=source_bits | excluded.source_bits",(*row,1<<bit))
                if counts[source+"_records"]%50000==0:
                    db.commit();print(source,counts[source+"_records"],flush=True)
        db.commit()
        prior["complete_sources"].append(source)
        dump(progress,dict(complete_sources=prior["complete_sources"],counts=dict(counts)))
    total=db.execute("SELECT count(*) FROM parents").fetchone()[0]
    db.execute("CREATE INDEX IF NOT EXISTS ordered_parents ON parents(priority)");db.commit()
    seen=set();selected=[]
    for row in db.execute("SELECT parent_sha,urs,length,start,sequence,priority,source_bits FROM parents ORDER BY priority,parent_sha"):
        if row[4] in seen:continue
        seen.add(row[4]);selected.append(row)
        if len(selected)==target:break
    if len(selected)!=target:raise ValueError(f"Only {len(selected)} unique real windows available; need {target}")
    db.execute("PRAGMA wal_checkpoint(TRUNCATE)");db.close()
    raw_fasta=output/"selected_windows.fasta"
    with raw_fasta.open("w") as f:
        for i,row in enumerate(selected):f.write(f">w{i}\n{row[4]}\n")
    folded=output/"folded.txt"
    with raw_fasta.open() as inp,folded.with_suffix(".tmp").open("w") as out:
        subprocess.run(fold_command(os.environ.get("NSLOTS","2")),stdin=inp,stdout=out,check=True)
    folded.with_suffix(".tmp").replace(folded)
    structures={}
    with folded.open() as f:
        for line in f:
            if line.startswith(">w"):
                idx=int(line.strip()[2:]);sequence=next(f).strip();structure=next(f).split()[0]
                if sequence.replace("T","U")!=selected[idx][4] or len(structure)!=31 or set(structure)-set("()."):
                    raise ValueError("RNAfold sequence/structure mismatch")
                stack=0
                for c in structure:
                    stack += (c=="(")-(c==")")
                    if stack<0:raise ValueError("Unbalanced predicted structure")
                if stack:raise ValueError("Unbalanced predicted structure")
                structures[idx]=structure
    if len(structures)!=target:raise ValueError("Incomplete RNAfold output")
    windows=output/"windows.tsv"
    with windows.open("w",newline="") as f:
        writer=csv.writer(f,delimiter="\t")
        writer.writerow(("window_id","parent_sha256","urs","parent_length","start","end","sequence","structure","source_bits"))
        for i,row in enumerate(selected):
            parent,urs,length,offset,seq,priority,bits=row
            writer.writerow((f"rna_{i:07d}",parent,urs,length,offset,offset+31,seq,structures[i],bits))
    # The index order is a fixed hash order, shared by all nested scale subsets.
    lengths=Counter(r[2] for r in selected)
    dump(output/"inventory.json",dict(status="passed",release="28.0",sources=source_meta,
        records=dict(counts),eligible_unique_parent_sequences=total,selected_parent_sequences=target,
        unique_window_sequences=len(seen),source_bits={str(1<<i):s for i,s in enumerate(SOURCES)},
        parent_length_histogram=dict(lengths),structure="31nt standalone RNAfold -d2 --noPS",
        RNAfold_version=subprocess.check_output([RNAFOLD,"--version"],text=True).strip(),
        files={str(p):sha(p) for p in (windows,database,raw_fasta,folded)},
        elapsed_seconds=time.monotonic()-start,job_id=os.environ["JOB_ID"]))


def main():
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("download","prepare"));p.add_argument("--root",type=Path,default=DEFAULT)
    p.add_argument("--task",type=int);p.add_argument("--target",type=int,default=1000000)
    a=p.parse_args()
    task=a.task or int(os.environ.get("SGE_TASK_ID","1")) if a.stage=="download" else None
    download(a.root,task) if a.stage=="download" else prepare(a.root,a.target)


if __name__=="__main__":main()
