"""RNAmigos2 public weights, full-catalogue predicted-3D input condition."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import time
import numpy as np
from retrieval.comparator_experiment import dump,sha,catalogue,metrics

ROOT=Path(__file__).resolve().parents[1]


def read_graph(path):
    import dgl
    graph=dgl.load_graphs(str(path))[0][0]
    # DGL1.1 serializes Boolean node masks as uint8; restore their Boolean
    # semantics before passing the mask to the unmodified native encoder.
    graph.ndata['in_pocket']=graph.ndata['in_pocket'].bool()
    return graph


def imports(root):
    import torch,dgl,ast
    from rnamigos.learning.models import get_model_from_dirpath
    from rnamigos.learning.ligand_encoding import MolGraphEncoder
    # The pinned author's requirements name RNAGlib2.0.4, whereas graph_utils
    # imports newer export locations and an unused RNA-FM transform. Load the
    # exact upstream graph functions with the equivalent 2.0.4 feature map.
    import networkx as nx
    import rnaglib
    from rnaglib.prepare_data import fr3d_to_graph
    from rnaglib.utils import graph_io
    from rnaglib.data_loading.feature_maps import NODE_FEATURE_MAP
    from rnaglib.config.graph_keys import EDGE_MAP_RGLIB
    from loguru import logger
    path=root/'source/rnamigos/utils/graph_utils.py'
    tree=ast.parse(path.read_text())
    functions=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('to_undirected','load_rna_graph','get_dgl_graph')]
    namespace=dict(torch=torch,dgl=dgl,nx=nx,rnaglib=rnaglib,fr3d_to_graph=fr3d_to_graph,graph_io=graph_io,
        NODE_FEATURE_MAP=NODE_FEATURE_MAP,EDGE_MAP_RGLIB=EDGE_MAP_RGLIB,logger=logger,Path=Path)
    exec(compile(ast.Module(body=functions,type_ignores=[]),str(path),'exec'),namespace)
    get_dgl_graph=namespace['get_dgl_graph']
    torch.set_num_threads(int(os.environ.get('NSLOTS','2')))
    os.chdir(root/'source')
    return torch,dgl,get_model_from_dirpath,MolGraphEncoder,get_dgl_graph


def graph_from_pdb(root,pdb,output):
    from Bio.PDB import PDBParser,MMCIFIO
    torch,dgl,_,_,get_graph=imports(root)
    parser=PDBParser(QUIET=True);structure=parser.get_structure('predicted',str(pdb))
    residues=[r for r in structure.get_residues() if r.resname.strip() in {'A','U','C','G'}]
    if len(residues)!=31:raise ValueError(f'Expected complete 31nt predicted RNA, got {len(residues)}')
    if any(not all(atom in r for atom in ("C1'","N1" if r.resname.strip() in {'C','U'} else 'N9')) for r in residues):
        raise ValueError('Incomplete base geometry for FR3D annotation')
    cif=output.with_suffix('.cif');cif.parent.mkdir(parents=True,exist_ok=True)
    writer=MMCIFIO();writer.set_structure(structure);writer.save(str(cif))
    # BioPython's coordinate-only writer omits polymer metadata that native
    # RNAGlib uses to identify RNA chains. Reconstruct it from these actual RNA
    # residues, without adding coordinates, contacts or base-pair annotations.
    from Bio.PDB.MMCIF2Dict import MMCIF2Dict
    content=MMCIF2Dict(str(cif));chains=sorted({r.get_parent().id for r in residues})
    content['_entity_poly.entity_id']=[str(i+1) for i in range(len(chains))]
    content['_entity_poly.type']=['polyribonucleotide']*len(chains)
    content['_entity_poly.pdbx_strand_id']=chains
    content['_entity.id']=content['_entity_poly.entity_id'];content['_entity.type']=['polymer']*len(chains)
    content['_atom_site.label_entity_id']=[str(chains.index(chain)+1) for chain in content['_atom_site.auth_asym_id']]
    writer=MMCIFIO();writer.set_dict(content);writer.save(str(cif))
    graph=get_graph(str(cif),residue_list=None)
    if graph.num_nodes()!=31 or graph.ndata['nt_features'].shape!=(31,4):raise ValueError('Incomplete native graph coverage')
    if not torch.isfinite(graph.ndata['nt_features']).all() or not bool((graph.ndata['nt_features'].sum(1)==1).all()):raise ValueError('Missing canonical nucleotide identity')
    if not bool(graph.ndata['in_pocket'].all()):raise ValueError('Full-fragment pocket mask missing')
    dgl.save_graphs(str(output),[graph])
    return graph


def load_models(root):
    torch,dgl,load_model,MolEncoder,_=imports(root)
    paths=dict(dock=root/'source/results/trained_models/dock/dock_42',
               compat=root/'source/results/trained_models/is_native/native_42')
    models={name:load_model(path) for name,path in paths.items()}
    smiles=catalogue()['compounds'];encoder=MolEncoder(cache=False)
    molecules=[encoder.smiles_to_graph_one(s) for s in smiles]
    from rdkit import Chem
    for smiles,graph in zip(smiles,molecules):
        if graph.num_nodes()!=Chem.MolFromSmiles(smiles).GetNumAtoms() or graph.num_nodes()==0:
            raise ValueError('Native ligand preprocessing returned empty/incomplete graph; no silent fallback')
    with torch.inference_mode():
        chemical={name:model.lig_encoder(dgl.batch(molecules)) for name,model in models.items()}
    return models,molecules,chemical


def score_graph(models,chemical,graph):
    import torch
    out={}
    with torch.inference_mode():
        for name,model in models.items():
            g,h=model.encoder(graph.clone());rna=model.pool(g,h)
            out[name]=model.decoder(torch.cat([rna.expand(len(chemical[name]),-1),chemical[name]],dim=1)).flatten().numpy()
    if not all(np.isfinite(x).all() for x in out.values()):raise ValueError('Nonfinite native scores')
    return out


def pilot(root):
    torch,dgl,_,_,_=imports(root)
    directory=root/'native_pilot';directory.mkdir(exist_ok=True)
    pdb=ROOT/'retrieval/runs/comparator_cv_20261109/gerna/pilot/unrelaxed_model.pdb'
    graph=graph_from_pdb(root,pdb,directory/'graph.bin')
    models,molecules,chemical=load_models(root)
    expected=score_graph(models,chemical,graph)
    serialized=read_graph(directory/'graph.bin')
    serial_scores=score_graph(models,chemical,serialized)
    for name in models:np.testing.assert_allclose(serial_scores[name],expected[name],atol=2e-5,rtol=2e-5)
    errors={}
    for name,model in models.items():
        with torch.inference_mode():actual=model.predict_ligands(graph.clone(),dgl.batch(molecules[:8])).flatten().numpy()
        np.testing.assert_allclose(actual,expected[name][:8],atol=2e-5,rtol=2e-5)
        errors[name]=float(np.max(np.abs(actual-expected[name][:8])))
    # A fresh architecture/strict weight load must reproduce the outputs.
    fresh,_,new_chemical=load_models(root);reloaded=score_graph(fresh,new_chemical,graph)
    for name in models:np.testing.assert_allclose(reloaded[name],expected[name],atol=2e-5,rtol=2e-5)
    dump(root/'native_pilot.json',dict(status='passed',rna_nodes=31,compounds=len(molecules),strict_public_weight_reload=True,
        native_vs_factorized_max_errors=errors,source_pdb_sha256=sha(pdb),graph_sha256=sha(directory/'graph.bin'),
        condition='RhoFold predicted unrelaxed 31nt, official FR3D input route; all 31 residues form query pocket',
        limitation='FR3D differs from DSSR annotations used for official training; not an experimental-structure reproduction',
        torch=torch.__version__,dgl=dgl.__version__,job_id=os.environ['JOB_ID']))


def annotate(root,task):
    from retrieval.rnamigos_cv import check
    check(root)
    torch,dgl,_,_,_=imports(root)
    if json.loads((root/'native_pilot.json').read_text())['status']!='passed':raise ValueError('Native pilot failed')
    data=json.loads((root/'catalogue.json').read_text());start=(task-1)*50;stop=min(start+50,len(data['sequences']))
    for sid in range(start,stop):
        directory=root/'graphs';directory.mkdir(exist_ok=True);path=directory/f'seq{sid:05d}.bin';record=path.with_suffix('.json')
        prediction=root/'predicted'/f'seq{sid:05d}'
        meta=json.loads((prediction/'structure.json').read_text())
        if meta['sequence']!=data['sequences'][sid] or sha(prediction/'model.pdb')!=meta['pdb_sha256']:raise ValueError('RNA/prediction mismatch')
        if record.exists():
            if json.loads(record.read_text())['graph_sha256']!=sha(path):raise ValueError('Changed graph')
            continue
        graph=graph_from_pdb(root,prediction/'model.pdb',path)
        dump(record,dict(status='passed',sequence_id=sid,sequence=meta['sequence'],graph_sha256=sha(path),
            predicted_pdb_sha256=meta['pdb_sha256'],nodes=graph.num_nodes(),edges=graph.num_edges()))


def verify(root):
    from retrieval.rnamigos_cv import check
    check(root);cat=json.loads((root/'catalogue.json').read_text());files={}
    for sid,sequence in enumerate(cat['sequences']):
        path=root/'graphs'/f'seq{sid:05d}.bin';meta=json.loads(path.with_suffix('.json').read_text())
        if meta['status']!='passed' or meta['sequence']!=sequence or meta['nodes']!=31 or meta['graph_sha256']!=sha(path):raise ValueError('Incomplete 3D graph coverage')
        files[str(path)]=meta['graph_sha256']
    dump(root/'graphs_verified.json',dict(status='passed',unique_sequence_graphs=len(cat['sequences']),rna_candidates=len(cat['rnas']),
        files=files,protocol_sha256=sha(root/'native_protocol.json'),no_rna_candidate_removed=True))


def normalize_library(values):
    values=np.asarray(values);low=values.min(axis=0);width=values.max(axis=0)-low
    if not np.isfinite(values).all() or (width<=0).any():raise ValueError('Constant/nonfinite native score channel; cannot apply official min-max mixture')
    return (values-low)/width


def evaluate(root):
    from retrieval.rnamigos_cv import check
    check(root)
    torch,dgl,_,_,_=imports(root);started=time.monotonic();data=catalogue()
    cat=json.loads((root/'catalogue.json').read_text())
    if cat['compounds']!=data['compounds'] or cat['rnas']!=[list(r) for r in data['rnas']]:raise ValueError('Catalogue changed')
    models,molecules,chemical=load_models(root);outputs={k:[] for k in models}
    for sid,sequence in enumerate(cat['sequences']):
        path=root/'graphs'/f'seq{sid:05d}.bin';metadata=json.loads(path.with_suffix('.json').read_text())
        if metadata['status']!='passed' or metadata['sequence']!=sequence or metadata['graph_sha256']!=sha(path):raise ValueError('Incomplete graph catalogue')
        graph=read_graph(path);current=score_graph(models,chemical,graph)
        for name in outputs:outputs[name].append(current[name])
        if sid%100==0:print('scored sequence',sid,len(cat['sequences']),flush=True)
    expand=np.asarray(cat['rna_to_sequence_id']);native=np.stack(outputs['compat'],axis=1)[:,expand];affinity=-np.stack(outputs['dock'],axis=1)[:,expand]
    mixed=.5*(normalize_library(native)+normalize_library(affinity))
    np.savez_compressed(root/'native_all_scores.npz',compat=native,affinity=affinity,mixed=mixed,compound_ids=np.arange(341),rna_ids=np.arange(6129))
    fold_results=[];reverse_results=[];query_rows=[]
    from retrieval.reverse_retrieval import evaluate as reverse_metrics
    for fold in range(1,6):
        ids=data['splits'][fold]['test']
        for name,scores in (('RNAmigos2_Compat_public_predicted3D',native),('RNAmigos2_mixed_public_predicted3D',mixed)):
            stats,rows=metrics(scores[ids],ids,data);fold_results.append(dict(method=name,fold=fold,**stats))
            query_rows.extend(dict(method=name,fold=fold,**r) for r in rows)
        relevance={}
        for cid in ids:
            for rid in data['positive'][cid]:relevance.setdefault(rid,set()).add(cid)
        # Official min-max mixture depends on the ligand library: recompute only
        # from this fold's held-out ligand scores, without consulting its labels.
        local_mixed=.5*(normalize_library(native[ids])+normalize_library(affinity[ids]))
        for name,scores in (('RNAmigos2_Compat_public_predicted3D',native[ids]),('RNAmigos2_mixed_public_predicted3D',local_mixed)):
            rows=reverse_metrics(scores,ids,relevance)
            reverse_results.extend(dict(method=name,fold=fold,seed=0,**r) for r in rows)
    output=ROOT/'reports/rnamigos_cv_20261117';output.mkdir(parents=True,exist_ok=True)
    summary=[]
    for name in sorted({r['method'] for r in fold_results}):
        rows=[r for r in fold_results if r['method']==name]
        keys=('recall100','precision100','hit100','recall500','mrr500')
        summary.append(dict(method=name,**{k:float(np.mean([r[k] for r in rows])) for k in keys}))
    dump(output/'forward_summary.json',summary);dump(output/'forward_folds.json',fold_results);dump(output/'forward_queries.json',query_rows)
    dump(output/'reverse_queries.json',reverse_results)
    reverse_summary=[]
    for name in sorted({r['method'] for r in reverse_results}):
        selected=[r for r in reverse_results if r['method']==name];keys=('recall5','recall10','precision10','hit10','mrr','ef10')
        reverse_summary.append(dict(method=name,**{k:float(np.mean([np.mean([r[k] for r in selected if r['fold']==f]) for f in range(1,6)])) for k in keys}))
    dump(output/'reverse_summary.json',reverse_summary)
    dump(output/'verification.json',dict(status='passed',all_candidate_rnas=6129,unique_predicted_sequences=len(cat['sequences']),
        test_compounds=sum(len(data['splits'][f]['test']) for f in range(1,6)),source_commit='3dab30ed6f5f63c328f32d2c6215ec14c572c2e2',
        models='fixed public weights, no same-CV refit',condition='single-sequence RhoFold unrelaxed + official FR3D annotation',
        ligand_library_for_forward_mixing=341,ligand_library_for_reverse_mixing='only each fold held-out test molecules',
        scores_sha256=sha(root/'native_all_scores.npz'),elapsed_seconds=time.monotonic()-started,job_id=os.environ['JOB_ID']))


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=('pilot','annotate','verify','evaluate'));p.add_argument('--root',type=Path,required=True);p.add_argument('--task',type=int)
    a=p.parse_args()
    if not os.environ.get('JOB_ID'):raise RuntimeError('Run via qsub')
    root=a.root.resolve()
    if a.stage=='annotate':annotate(root,a.task or int(os.environ['SGE_TASK_ID']))
    else:globals()[a.stage](root)


if __name__=='__main__':main()
