"""Training and extraction for the isolated compound-local study."""
import gc
import json
from pathlib import Path
import shutil
import time

import numpy as np
import torch

from retrieval.compound_local_encoder import CompoundLocalBiEncoder, KINDS, AUXILIARY
from retrieval.compound_local_features import TokenBatch, raw_tokens, runtime_molecule
from retrieval.local_encoder import LocalBiEncoder
from retrieval.local_graph import DenseGraphs
from retrieval.local_experiment import sha, write_json
from retrieval.losses import masked_per_positive_info_nce


def merged_compound_features(root, fold):
    active_path = root / f"retrieval/runs/local_features/fold{fold}/features.npz"
    test_path = root / f"retrieval/runs/local_cv/test/fold{fold}_test_features.npz"
    values = torch.empty(341, 256)
    used = set()
    for path in (active_path, test_path):
        with np.load(path) as cache:
            ids = cache["compound_ids"].tolist()
            if used & set(ids):
                raise ValueError("Train/validation and test feature IDs overlap")
            values[ids] = torch.from_numpy(cache["compound"])
            used.update(ids)
    if used != set(range(341)):
        raise ValueError("Compound feature cache does not cover all 341 compounds")
    return values


def extract_atom_cache(root, output, plan, fold, device="cuda:0"):
    from retrieval.local_inference import LocalRetrievalModel
    definition = json.loads((output / "chemical_groups.json").read_text())
    backend = LocalRetrievalModel(Path(plan["reference_root"]) / f"fold{fold}/C_seed42/best.pt", device=device).backend
    backbone = backend._backbone
    expected = merged_compound_features(root, fold)
    probe_ids = {int(i) for i in np.argsort([r["atoms"] for r in definition])[[0, len(definition)//2, -1]]}
    tokens = {kind:[] for kind in ("atom", "brics", "smarts")}
    errors, probes = [], []
    for cid, row in enumerate(definition):
        assert row["compound_id"] == cid
        mol, order = runtime_molecule(row["smiles"])
        assert order == row["atom_order"]
        graph, _, _ = backend._compound_inputs(row["smiles"])
        # Check atom ordering against the actual runtime node input and topology.
        torch.testing.assert_close(graph.ndata["h"], backend._node_featurizer(mol)["h"], rtol=0, atol=0)
        edges = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()]
        expected_edges = [edge for a,b in edges for edge in ((a,b),(b,a))]
        expected_edges += [(i,i) for i in range(mol.GetNumAtoms())]
        src, dst = graph.edges()
        assert list(zip(src.tolist(), dst.tolist())) == expected_edges
        graph = graph.to(device)
        with torch.inference_mode():
            atoms = backbone.gnn(graph, graph.ndata["h"])
            reconstructed = backbone.LN4(backbone.transform(backbone.readout(graph, atoms))).cpu().numpy()[0]
        target = expected[cid, 128:].numpy()
        np.testing.assert_allclose(reconstructed, target, atol=1e-3, rtol=1e-4)
        errors.append(float(np.max(np.abs(reconstructed-target))))
        if cid in probe_ids:
            observed = []
            hook = backbone.gnn.register_forward_hook(lambda module, inputs, result: observed.append(result.detach().cpu().clone()))
            try:
                with torch.inference_mode():
                    full = backend._encode_compound_one(row["smiles"])
            finally:
                hook.remove()
            assert len(observed) == 1
            torch.testing.assert_close(observed[0], atoms.cpu(), rtol=0, atol=0)
            np.testing.assert_allclose(full.cpu().numpy()[0], expected[cid].numpy(), atol=1e-3, rtol=1e-4)
            probes.append(cid)
        local = raw_tokens(atoms.detach().cpu().clone(), row)
        for kind in tokens:
            tokens[kind].append(local[kind])
        if cid % 50 == 0 or cid == len(definition)-1:
            print(f"fold {fold}: extracted atoms {cid+1}/{len(definition)}", flush=True)
    directory = output / f"features/fold{fold}"
    directory.mkdir(parents=True, exist_ok=False)
    payload = dict(format="compound_local_cache_v1", fold=fold, tokens=tokens,
        definitions=definition, global_compound=expected, compound_ids=list(range(341)),
        atom_width=tokens["atom"][0].shape[1], identity=plan["identities"][str(fold)])
    torch.save(payload, directory / "features.pt")
    write_json(directory / "verification.json", dict(status="passed", compounds=341,
        runtime_atom_order_and_topology_verified=True, full_runtime_probes=probes,
        all_graph_branch_features_within_tolerance=True, max_graph_branch_error=max(errors),
        atom_width=payload["atom_width"], sha256=sha(directory / "features.pt"), identity=payload["identity"]))
    del backend, backbone
    gc.collect()
    torch.cuda.empty_cache()


def load_atom_cache(output, fold, identity):
    path = output / f"features/fold{fold}/features.pt"
    verification = json.loads(path.with_name("verification.json").read_text())
    assert verification["status"] == "passed" and verification["identity"] == identity
    assert sha(path) == verification["sha256"]
    payload = torch.load(path, map_location="cpu", weights_only=False)
    assert payload["format"] == "compound_local_cache_v1" and payload["identity"] == identity
    assert payload["compound_ids"] == list(range(341))
    return payload, verification


def rna_embeddings(model, features, graph):
    with torch.inference_mode():
        base = torch.cat([model.rna_projection(row[None]) for row in features])
        local = torch.cat([model.local_encoder(graph.subset(slice(i,i+256))) for i in range(0,len(features),256)])
        return torch.nn.functional.normalize(base + model.alpha * model.fusion_projection(local), dim=-1).cpu().numpy()


def compound_embeddings(model, features, ids, tokens):
    with torch.inference_mode():
        return torch.cat([model.encode_compound(features[cid:cid+1], None if tokens is None else tokens.subset(slice(cid,cid+1)))
                          for cid in ids]).cpu().numpy()


def train_one(output, fold, seed, condition, raw_rna, payload, splits, graphs, identity, *, epochs=200, device="cuda:0"):
    from retrieval.cv1_baseline import validation_relevance
    from retrieval.compare_epochs import evaluate_embeddings
    run = output / f"fold{fold}/{condition}_seed{seed}"
    run.mkdir(parents=True, exist_ok=False)
    (run / "validation").mkdir()
    model = CompoundLocalBiEncoder(seed=seed, compound_condition=condition, atom_width=payload["atom_width"]).to(device)
    initial = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    head_hash = __import__('hashlib').sha256(b"".join(p.detach().cpu().numpy().tobytes() for head in
        (model.rna_projection, model.compound_projection) for p in head.parameters())).hexdigest()
    rf = torch.from_numpy(raw_rna).to(device)
    cf = payload["global_compound"].to(device)
    graph = DenseGraphs.from_graphs(graphs).to(device)
    tokens = None if condition == "C" else TokenBatch.from_cache(payload, KINDS[condition]).to(device)
    val_ids, relevance = validation_relevance(splits.validation)
    train_ids = np.sort(splits.train.CompoundID.unique())
    positive = torch.zeros(len(train_ids), len(rf), dtype=torch.bool, device=device)
    for i,cid in enumerate(train_ids):
        positive[i, splits.train.loc[(splits.train.CompoundID==cid)&(splits.train.Label=="1"),"RNAID"].tolist()] = True
    positions = {int(cid):i for i,cid in enumerate(train_ids)}
    assert bool((positive.any(1)&(~positive).any(1)).all())
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    manifest = dict(format="smrtnet_compound_local_v1", fold=fold, seed=seed, condition=condition,
        epochs=epochs, atom_width=payload["atom_width"], identity=identity, auxiliary_weight=AUXILIARY[condition],
        rna_architecture="C", selection="validation Recall@100; earliest tie; exclude epoch0",
        training_compound_ids=train_ids.tolist(), test_used_for_training=False,
        local_loss="Attention-pooled fragment branch versus global RNA vectors, same per-positive masks; no per-fragment binding labels")
    write_json(run / "manifest.json", manifest)
    history, best, steps, started = [], None, 0, time.monotonic()
    names = [f"rna_{i:06d}" for i in range(len(rf))]

    def record(epoch, losses):
        nonlocal best
        model.eval()
        rna = rna_embeddings(model, rf, graph)
        compounds = compound_embeddings(model, cf, val_ids, tokens)
        metrics, queries = evaluate_embeddings(rna, compounds, names, relevance)
        row = dict(epoch=epoch, **metrics, alpha=float(model.alpha), **losses)
        if condition != "C":
            row["compound_alpha"] = float(model.compound_alpha)
        history.append(row)
        write_json(run / "validation" / f"epoch{epoch}.json", queries)
        if epoch > 0 and (best is None or metrics["recall@100"] > best["recall@100"]):
            best = row
            torch.save(dict(state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()},
                            manifest=manifest, selected=row, format="smrtnet_compound_local_v1"), run / "best.pt")
        write_json(run / "history.json", history)
        print(f"fold={fold} {condition} seed={seed} epoch={epoch} R100={metrics['recall@100']:.6f} beta={float(model.compound_alpha):.4f} elapsed={time.monotonic()-started:.1f}s", flush=True)

    record(0, dict(global_loss=None, local_loss=None, total_loss=None))
    for epoch in range(1, epochs+1):
        model.train()
        order = np.random.default_rng(np.random.SeedSequence([seed,epoch,11])).permutation(train_ids)
        losses = []
        for offset in range(0,len(order),2):
            cids = order[offset:offset+2]
            cindex = torch.tensor(cids, device=device)
            pindex = torch.tensor([positions[int(c)] for c in cids], device=device)
            pos = positive[pindex]
            optimizer.zero_grad(set_to_none=True)
            compound, local = model.encode_compound(cf[cindex], None if tokens is None else tokens.subset(cindex), return_local=True)
            base = model.rna_projection(rf)
            with torch.random.fork_rng(devices=[0] if str(device).startswith("cuda") else []):
                hidden = model.local_encoder(graph)
            rna = torch.nn.functional.normalize(base + model.alpha * model.fusion_projection(hidden), dim=-1)
            global_loss = masked_per_positive_info_nce(model.scores(compound, rna), pos, ~pos)
            local_loss = masked_per_positive_info_nce(model.scores(local, rna), pos, ~pos) if AUXILIARY[condition] else global_loss.new_zeros(())
            total = global_loss + AUXILIARY[condition] * local_loss
            if not bool(torch.isfinite(total)):
                raise ValueError("Nonfinite loss")
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            steps += 1
            losses.append([float(global_loss), float(local_loss), float(total)])
        record(epoch, dict(zip(("global_loss","local_loss","total_loss"), np.mean(losses,axis=0).tolist())))
        if epoch in (20,50,100,200):
            shutil.copyfile(run / "best.pt", run / f"best_through{epoch}.pt")
    assert steps == epochs*((len(train_ids)+1)//2)
    checkpoint = torch.load(run / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()
    rna = rna_embeddings(model, rf, graph)
    compounds = compound_embeddings(model, cf, val_ids, tokens)
    metrics, _ = evaluate_embeddings(rna, compounds, names, relevance)
    for k,v in metrics.items():
        assert v == best[k]
    for head in ("rna_projection.", "compound_projection."):
        assert any(not torch.equal(v.detach().cpu(), initial[k]) for k,v in model.state_dict().items() if k.startswith(head))
    np.savez(run / "embeddings.npz", rna=rna, compound=compounds, compound_ids=np.array(val_ids))
    result = dict(**manifest, status="completed", best=best, updates=steps, head_initialization_sha256=head_hash,
                  epoch0_metrics=history[0], checkpoint_sha256=sha(run / "best.pt"), checkpoint_reload_verified=True,
                  elapsed_seconds=time.monotonic()-started)
    write_json(run / "completed.json", result)
    del model, optimizer, tokens, rf, cf, graph
    gc.collect()
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()
    return result
