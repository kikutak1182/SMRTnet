"""Prepare the frozen CV1 comparators for the common exhaustive search timer."""
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from retrieval.comparator_experiment import DEFAULT_ROOT, sha
from retrieval.retrieval_validation_audit import ROOT, SMART, read_json


EARLY_SMART = ROOT / 'retrieval/runs/early_stopping_validation_20261106/SMARTBind_online'
RNAMIGOS = ROOT / 'retrieval/runs/rnamigos_reverse_20261117'


def smartbind(ids):
    from smartbind import ContactPL
    from train_smartbind_cv import last_features, load_cache, restore

    run = EARLY_SMART / 'cv1/seed42'
    checkpoint = run / 'best.pt'
    reference = run / 'test.npz'
    if sha(reference) != read_json(run / 'test_scores_verified.json')['sha256']:
        raise ValueError('SMARTBind reference changed')
    model = ContactPL(device='cpu', vs_mode=True, isolate_rng=True, seed=42).eval()
    restore(model, torch.load(checkpoint, map_location='cpu', weights_only=False)['state'])
    cache = load_cache(SMART, torch)
    rna = F.normalize(torch.cat([
        model.rna_featurizer(last_features(model, chunk)) for chunk in cache['prefix'].split(128)
    ]), dim=1)[cache['expand']].numpy()
    compounds = F.normalize(model.smol_featurizer(cache['fp2'][ids]), dim=1).numpy()

    def score(i):
        return rna @ compounds[i]

    return rna, compounds, score, reference, [checkpoint, SMART / 'rnafm_prefix.pt']


def trained_adapter(method, ids, batch_size):
    from retrieval.comparator_models import build_adapter

    run = DEFAULT_ROOT / method / 'cv1/seed42'
    checkpoint = run / 'best.pt'
    adapter = build_adapter(DEFAULT_ROOT, method, 'cpu')
    adapter.load(checkpoint)
    if method == 'rnasmol':
        rna, compounds = adapter.cache()
        compounds = compounds[ids]
        rna_batches = rna.split(batch_size)
        classifier = adapter.model.classifier

        def score(i):
            pieces = []
            for chunk in rna_batches:
                compound = compounds[i].expand(len(chunk), -1)
                logits = classifier(torch.cat((chunk, compound), dim=-1))
                pieces.append(logits[:, 1] - logits[:, 0])
            return torch.cat(pieces).numpy()

    else:
        rna, compounds, masks = adapter.cache()
        compounds = [compounds[i] for i in ids]
        rna_batches = tuple(zip(rna.split(batch_size), masks.split(batch_size)))

        def score(i):
            return torch.cat([
                adapter.pair_head(chunk, compounds[i].expand(len(chunk), -1, -1), mask)
                for chunk, mask in rna_batches
            ]).numpy()

        # Exercise the same-CPU reference with the smallest and largest graphs,
        # and the first timed ligand. This check is outside the timer.
        sizes = [len(compound) for compound in compounds]
        indices = sorted({int(np.argmin(sizes)), int(np.argmax(sizes)),
                          int(np.random.default_rng(42).permutation(len(ids))[0])})
        native, _ = adapter.score([ids[i] for i in indices])
        for i, expected in zip(indices, native):
            np.testing.assert_allclose(score(i), expected, atol=2e-5, rtol=2e-5)
        print('DeepRNA-DTI: 256-pair scores verified against the native 32-pair CPU path',
              flush=True)

    return rna, compounds, score, run / 'test_scores.npz', [checkpoint]


def rnamigos(data, ids, batch_size):
    import dgl
    from retrieval.rnamigos_cv import fresh
    from retrieval.rnamigos_native import imports, read_graph

    run = RNAMIGOS / 'cv/fold1/seed42'
    checkpoint = run / 'best.pt'
    catalog = RNAMIGOS / 'catalogue.json'
    cat = read_json(catalog)
    verified = RNAMIGOS / 'graphs_verified.json'
    if read_json(verified)['status'] != 'passed':
        raise ValueError('Unverified RNAmigos2 graph catalogue')
    _, _, _, MolEncoder, _ = imports(RNAMIGOS)
    model = fresh(RNAMIGOS, 42)
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=False)['state'],
                          strict=True)
    model.eval()
    graphs = [read_graph(RNAMIGOS / 'graphs' / f'seq{i:05d}.bin')
              for i in range(len(cat['sequences']))]
    rnas = []
    for start in range(0, len(graphs), 64):
        graph, features = model.encoder(dgl.batch(graphs[start:start + 64]))
        rnas.append(model.pool(graph, features))
    rna = torch.cat(rnas)[torch.as_tensor(cat['rna_to_sequence_id'])]
    encoder = MolEncoder(cache=False)
    molecules = [encoder.smiles_to_graph_one(data['compounds'][i]) for i in ids]
    compounds = model.lig_encoder(dgl.batch(molecules))
    rna_batches = rna.split(batch_size)
    decoder = model.decoder

    def score(i):
        return torch.cat([
            decoder(torch.cat((chunk, compounds[i].expand(len(chunk), -1)), dim=1)).flatten()
            for chunk in rna_batches
        ]).numpy()

    return rna, compounds, score, run / 'test_scores.npz', [checkpoint, catalog, verified]


@torch.inference_mode()
def prepare(method, data, ids, batch_size):
    if method == 'smartbind':
        rna, compounds, score, reference, paths = smartbind(ids)
    elif method == 'rnamigos':
        rna, compounds, score, reference, paths = rnamigos(data, ids, batch_size)
    else:
        rna, compounds, score, reference, paths = trained_adapter(method, ids, batch_size)
    with np.load(reference) as file:
        np.testing.assert_array_equal(file['compound_ids'], ids)
        if method != 'smartbind':
            np.testing.assert_array_equal(file['rna_ids'], np.arange(len(rna)))
        expected = file['scores'].copy()
    if expected.shape != (len(ids), len(rna)):
        raise ValueError('Unexpected reference score shape')
    return rna, compounds, score, expected, [*paths, reference, Path(__file__).resolve()]
