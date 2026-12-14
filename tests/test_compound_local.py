import copy
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from retrieval.compound_local_features import group_definition, runtime_molecule, raw_tokens, TokenBatch
from retrieval.compound_local_encoder import CompoundLocalBiEncoder, CompoundLocalPool
from retrieval.local_encoder import LocalBiEncoder
from retrieval.local_graph import build_graph, DenseGraphs
from retrieval.local_experiment import train_one as reference_train
from retrieval.compound_local_train import train_one
from retrieval.losses import masked_per_positive_info_nce


def token_batch():
    torch.manual_seed(5)
    values=torch.randn(2,4,7)
    mask=torch.tensor([[True,True,False,False],[True,True,True,False]])
    families=torch.zeros(2,4,9)
    families[0,0,0]=1
    return TokenBatch(values,mask,families)


def test_brics_partitions_original_atoms_without_dummy_atoms():
    definition=group_definition('CCOC(=O)NCCc1ccccc1')
    assert len(definition['brics'])>1
    assert sorted(i for group in definition['brics'] for i in group)==list(range(definition['atoms']))
    atoms=torch.arange(definition['atoms']*7,dtype=torch.float32).reshape(-1,7)
    tokens=raw_tokens(atoms,definition)
    for group,value in zip(definition['brics'],tokens['brics']):
        torch.testing.assert_close(value,atoms[group].mean(0),rtol=0,atol=0)


def test_smarts_overlapping_groups_and_empty_match_fallback():
    acid=group_definition('CC(=O)O')
    families={g['family'] for g in acid['smarts']}
    assert {'Donor','Acceptor','NegIonizable'}<=families
    assert acid['smarts_memberships']>len({i for g in acid['smarts'] for i in g['atoms']})
    methane=group_definition('C')
    assert methane['smarts_fallback'] and methane['smarts'][0]['atoms']==[0]
    assert methane['smarts'][0]['family_index']==8


def test_atom_order_matches_runtime_dgllife_graph():
    from dgllife.utils import smiles_to_bigraph, CanonicalAtomFeaturizer
    smiles='COC(=O)NCCc1ncccc1'
    mol,_=runtime_molecule(smiles)
    featurizer=CanonicalAtomFeaturizer()
    graph=smiles_to_bigraph(smiles,add_self_loop=True,node_featurizer=featurizer)
    torch.testing.assert_close(graph.ndata['h'],featurizer(mol)['h'],rtol=0,atol=0)
    expected=[edge for b in mol.GetBonds() for edge in ((b.GetBeginAtomIdx(),b.GetEndAtomIdx()),(b.GetEndAtomIdx(),b.GetBeginAtomIdx()))]
    expected += [(i,i) for i in range(mol.GetNumAtoms())]
    src,dst=graph.edges()
    assert list(zip(src.tolist(),dst.tolist()))==expected


@pytest.mark.parametrize('attention',[True,False])
def test_pooling_masks_padding_and_is_order_invariant(attention):
    batch=token_batch()
    model=CompoundLocalPool(7,attention=attention)
    a,weights=model(batch,return_weights=True)
    assert bool((weights[~batch.mask]==0).all())
    torch.testing.assert_close(weights.sum(-1),torch.ones(2))
    if not attention:
        torch.testing.assert_close(weights[0,:2],torch.full((2,),.5))
    permutation=torch.tensor([3,1,0,2])
    shuffled=TokenBatch(batch.values[:,permutation],batch.mask[:,permutation],batch.families[:,permutation])
    torch.testing.assert_close(a,model(shuffled),atol=2e-6,rtol=2e-6)
    altered=copy.deepcopy(batch)
    altered.values[~batch.mask]=10000
    torch.testing.assert_close(a,model(altered),atol=1e-6,rtol=1e-6)


@pytest.mark.parametrize('condition',['F1','F2','F3','F4','S1'])
def test_zero_compound_gate_preserves_entire_c_initial_embeddings(condition):
    reference=LocalBiEncoder(seed=43,condition='C').eval()
    model=CompoundLocalBiEncoder(seed=43,compound_condition=condition,atom_width=7).eval()
    for key,value in reference.state_dict().items():
        assert torch.equal(value,model.state_dict()[key])
    features=torch.randn(2,256)
    torch.testing.assert_close(reference.encode_compound(features),model.encode_compound(features,token_batch()),rtol=0,atol=0)
    graph=DenseGraphs.from_graphs([build_graph('A'*31,'.'*31),build_graph('G'*31,'('*12+'.'*7+')'*12)])
    torch.testing.assert_close(reference.encode_rna(features,graph),model.encode_rna(features,graph),rtol=0,atol=0)


def test_fragment_auxiliary_trains_local_branch_while_gate_is_zero():
    model=CompoundLocalBiEncoder(compound_condition='F4',atom_width=7).eval()
    _,local=model.encode_compound(torch.randn(2,256),token_batch(),return_local=True)
    rna=torch.nn.functional.normalize(torch.randn(3,128),dim=-1)
    positives=torch.tensor([[True,True,False],[False,True,False]])
    loss=masked_per_positive_info_nce(model.scores(local,rna),positives,~positives)
    loss.backward()
    assert sum(float(p.grad.abs().sum()) for p in model.compound_local.parameters() if p.grad is not None)>0
    assert all(p.grad is None for p in model.compound_projection.parameters())


def test_control_c_training_reproduces_original_trainer(tmp_path):
    rng=np.random.default_rng(19)
    rf=rng.normal(size=(2,256)).astype(np.float32)
    cf=rng.normal(size=(3,256)).astype(np.float32)
    cache=dict(rna=rf,compound=cf,compound_ids=np.arange(3))
    payload=dict(atom_width=7,global_compound=torch.from_numpy(cf))
    train=pd.DataFrame(dict(CompoundID=[0,0,1,1],RNAID=[0,1,0,1],Label=['1','0','0','1']))
    validation=pd.DataFrame(dict(CompoundID=[2,2],RNAID=[0,1],Label=['1','0']))
    splits=SimpleNamespace(train=train,validation=validation)
    graphs=[build_graph('A'*31,'.'*31),build_graph('G'*31,'('*12+'.'*7+')'*12)]
    graph_path=tmp_path/'graph-id'
    graph_path.write_text('tiny graphs')
    args=SimpleNamespace(output_dir=tmp_path/'original',fold=1,epochs=2,device='cpu',graph_cache=graph_path,milestones=[])
    reference_train(args,'C',42,cache,{'fold':1},splits,graphs)
    train_one(tmp_path/'new',1,42,'C',rf,payload,splits,graphs,{'fold':1},epochs=2,device='cpu')
    old=tmp_path/'original/C_seed42'
    new=tmp_path/'new/fold1/C_seed42'
    assert json.loads((old/'history.json').read_text())==json.loads((new/'history.json').read_text())
    a=torch.load(old/'best.pt',map_location='cpu',weights_only=False)
    b=torch.load(new/'best.pt',map_location='cpu',weights_only=False)
    for key,value in a['state_dict'].items():
        assert torch.equal(value,b['state_dict'][key])
