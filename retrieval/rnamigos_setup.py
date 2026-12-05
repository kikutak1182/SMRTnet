"""Fetch public native RNAmigos2 assets and audit genuine 3D provenance (qsub)."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tarfile
import urllib.request
from retrieval.comparator_experiment import dump,sha

ROOT=Path(__file__).resolve().parents[1]
DEFAULT=ROOT/"retrieval/runs/rnamigos_reverse_20261117"
COMMIT="3dab30ed6f5f63c328f32d2c6215ec14c572c2e2"


def source(root):
    target=root/"source"
    if not (target/".git").exists():
        target.mkdir(exist_ok=True)
        subprocess.run(["git","init",str(target)],check=True)
        subprocess.run(["git","-C",str(target),"remote","add","origin","https://github.com/cgoliver/rnamigos2.git"],check=True)
    if not (root/"source_manifest.json").exists():
        subprocess.run(["git","-C",str(target),"fetch","--depth","1","origin",COMMIT],check=True)
        subprocess.run(["git","-C",str(target),"checkout","--detach",COMMIT],check=True)
        head=subprocess.check_output(["git","-C",str(target),"rev-parse","HEAD"],text=True).strip()
        if head!=COMMIT:raise ValueError("Source commit mismatch")
        dump(root/"source_manifest.json",dict(status="passed",commit=head,
            files={str(p.relative_to(target)):sha(p) for p in target.rglob("*") if p.is_file() and ".git" not in p.parts}))


def download(root,kind):
    record=14803962 if kind=="native_data" else 14986116
    with urllib.request.urlopen(f"https://zenodo.org/api/records/{record}",timeout=60) as response:meta=json.load(response)
    file=next(f for f in meta["files"] if f["key"].endswith('.tar.gz'))
    directory=root/"downloads";directory.mkdir(exist_ok=True)
    path=directory/file["key"];part=path.with_suffix(path.suffix+".part")
    if not path.exists():
        subprocess.run(["curl","--fail","--location","--retry","6","--connect-timeout","60","--max-time","72000","--continue-at","-","--output",str(part),file["links"]["self"]],check=True)
        if part.stat().st_size!=file["size"]:raise ValueError("Incomplete public archive")
        part.replace(path)
    scheme,expected=file["checksum"].split(":",1)
    digest=hashlib.new(scheme)
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):digest.update(block)
    if digest.hexdigest()!=expected:raise ValueError("Provider checksum mismatch")
    dump(directory/(kind+".json"),dict(status="passed",record=record,file=file,
        checksum_verified=True,sha256=sha(path),job_id=os.environ['JOB_ID']))


def environment(root):
    base=ROOT/".venv-local/bin/python";runtime=root/"runtime"
    if not (runtime/"bin/python").exists():subprocess.run([str(base),"-m","venv","--system-site-packages",str(runtime)],check=True)
    sites=next((runtime/"lib").glob('python*/site-packages'))
    inherited=[ROOT/".venv-local/lib/python3.10/site-packages",ROOT.parent/"rna-retrieval/.model-runtime/venv/lib/python3.10/site-packages"]
    (sites/"rnamigos_readonly_inherited.pth").write_text('\n'.join(map(str,inherited))+'\n')
    uv=str(Path.home()/'.local/bin/uv')
    command=[uv,'pip','install','--python',str(runtime/'bin/python'),'--no-deps',
        'dgl==1.1.0','rnaglib==2.0.4','hydra-core==1.3.2','omegaconf==2.3.0','antlr4-python3-runtime==4.9.3','loguru==0.7.3']
    subprocess.run(command,check=True)
    # User-provided mmCIF route is explicitly supported by the official repository.
    subprocess.run([uv,'pip','install','--python',str(runtime/'bin/python'),'--no-deps',
        'git+https://github.com/cgoliver/fr3d-python.git'],check=True)
    packages=subprocess.check_output([str(runtime/'bin/python'),'-m','pip','list','--format=json'],text=True)
    dump(root/'environment.json',dict(status='installed',packages=json.loads(packages),
        source_commit=COMMIT,conditions='PyTorch2.4 compatibility environment; DGL1.1 and rnaglib2.0.4; strict native weight loading required',
        shared_environments_unchanged=True))


def inventory(root,kind):
    metadata=json.loads((root/'downloads'/(kind+'.json')).read_text())
    path=root/'downloads'/metadata['file']['key']
    if sha(path)!=metadata['sha256']:raise ValueError('Changed public archive')
    entries=[];output=root/('native_data' if kind=='native_data' else 'raw_metadata');output.mkdir(exist_ok=True)
    with tarfile.open(path,'r|gz') as archive:
        for member in archive:
            if member.isdir():continue
            name=Path(member.name)
            if name.is_absolute() or '..' in name.parts or not member.isfile():raise ValueError('Unsupported archive path/type')
            entries.append(dict(path=member.name,size=member.size))
            # The raw PDB archive is inventoried completely; extract small textual
            # provenance files first, before selecting structural files for mapping.
            extract=kind=='native_data' or (name.suffix.lower() in ('.txt','.csv','.tsv','.json','.fasta','.fa','.bpseq','.ct') and member.size<10000000)
            if extract:
                target=output/name;target.parent.mkdir(parents=True,exist_ok=True)
                with archive.extractfile(member) as inp,target.open('wb') as out:
                    for block in iter(lambda:inp.read(1024*1024),b''):out.write(block)
    dump(root/(kind+'_inventory.json'),dict(status='passed',files=entries,total_uncompressed_bytes=sum(e['size'] for e in entries),source_sha256=metadata['sha256']))
    print(kind,len(entries),'entries',flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=('source','native_data','raw_data','environment','inventory'));p.add_argument('--kind',choices=('native_data','raw_data'));p.add_argument('--root',type=Path,default=DEFAULT)
    a=p.parse_args()
    if not os.environ.get('JOB_ID'):raise RuntimeError('Run setup via qsub')
    if a.stage=='source':source(a.root)
    elif a.stage=='environment':environment(a.root)
    elif a.stage=='inventory':inventory(a.root,a.kind)
    else:download(a.root,a.stage)


if __name__=='__main__':main()
