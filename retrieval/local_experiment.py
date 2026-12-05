"""Matched A--E local RNA ablations on released compound-disjoint CV folds.

All RNA candidates and all train positives are used at every update, as in the
active catalogue_all_per_positive baseline. Validation alone selects epochs.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np
import torch

from retrieval.dataset import read_interactions, prepare_interaction_dataset, released_cv_split
from retrieval.local_graph import DenseGraphs, load_cache
from retrieval.local_encoder import LocalBiEncoder
from retrieval.losses import masked_per_positive_info_nce

ROOT = Path(__file__).resolve().parents[1]
CONDITIONS = {"A": 0., "B": 0., "C": 0., "D": 0., "E01": .1, "E03": .3, "D_nopair": 0., "D_allpool": 0.}
CONDITIONS.update(C_nopair=0., C_local01=.1, C_local03=.3, C_allpool=0., C_structure_shuffle=0.)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def feature_cache(args, prepared, splits):
    """Extract each fold with its own strictly loaded backbone and fixed maps."""
    from retrieval.compare_epochs import collect_features
    rnas = prepared.drop_duplicates("RNAID").sort_values("RNAID")
    active = set(splits.train.CompoundID) | set(splits.validation.CompoundID)
    compounds = prepared[prepared.CompoundID.isin(active)].drop_duplicates("CompoundID").sort_values("CompoundID")
    checkpoint = ROOT / f"results/SMRTnet_model/SMRTnet_cv{args.fold}.pth"
    identity = dict(fold=args.fold, backbone_sha256=sha(checkpoint), source_sha256=sha(args.data),
                    splits={s:sha(ROOT / f"dataset_cv_best/smi_{s}{args.fold}.txt") for s in ("train", "valid", "test")},
                    policy="released_runtime_singleton_fixed_random_map_seed42")
    directory = args.feature_root / f"fold{args.fold}"
    if directory.exists():
        meta = json.loads((directory / "manifest.json").read_text())
        if any(meta.get(k) != v for k,v in identity.items()) or meta["feature_sha256"] != sha(directory / "features.npz"):
            raise ValueError("Feature cache provenance mismatch")
        with np.load(directory / "features.npz") as f:
            values = {k:f[k].copy() for k in f.files}
    elif args.fold == 1:
        # Existing verified CV1 cache is the numerical reference, not re-encoded.
        original = ROOT / "retrieval/runs/cv1_baseline_seed42"
        meta = json.loads((original / "run_manifest.json").read_text())
        if (meta["base_checkpoint_sha256"] != identity["backbone_sha256"] or
            meta["source_sha256"] != identity["source_sha256"] or
            meta["split_sha256"] != {"train":identity["splits"]["train"], "validation":identity["splits"]["valid"], "test":identity["splits"]["test"]} or
            meta["feature_cache_sha256"] != sha(original / "features.npz") or meta["runtime_verification_status"] != "passed"):
            raise ValueError("Original CV1 feature provenance mismatch")
        with np.load(original / "features.npz") as f:
            values = {k:f[k].copy() for k in f.files}
        directory.mkdir(parents=True)
        np.savez(directory / "features.npz", **values)
        write_json(directory / "manifest.json", dict(**identity, feature_sha256=sha(directory / "features.npz"),
                   original_manifest_sha256=sha(original / "run_manifest.json")))
    else:
        from rna_retrieval import ModelBundle
        from rna_retrieval.records import RNARecord
        bundle = ModelBundle.load(ROOT / "model_distribution/rna_compound_model_epoch20_v1_r2", device=args.device)
        bundle.verify()  # Verify runtime on its original CV1 fixture BEFORE replacing the backbone.
        backend = bundle._backend
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if "state_dict" in state:
            state = state["state_dict"]
        backend._backbone.load_state_dict(state, strict=True)
        del state
        backend._freeze_molformer_random_features()
        backend._backbone.requires_grad_(False).eval()
        records = [RNARecord(f"rna_{int(i):06d}", s, d) for i,s,d in rnas[["RNAID", "Sequence", "Structure"]].itertuples(index=False, name=None)]
        rf = collect_features(backend._rna_projection, bundle.rna_encoder.encode, records, 256, f"fold{args.fold} RNA")
        cf = collect_features(backend._compound_projection, bundle.compound_encoder.encode, compounds.SMILES.tolist(), 32, f"fold{args.fold} compounds")
        values = dict(rna=rf, compound=cf, rna_ids=rnas.RNAID.to_numpy(dtype=np.int64), compound_ids=compounds.CompoundID.to_numpy(dtype=np.int64))
        directory.mkdir(parents=True)
        np.savez(directory / "features.npz", **values)
        write_json(directory / "manifest.json", dict(**identity, feature_sha256=sha(directory / "features.npz"),
                   runtime_verified_before_fold_swap=True, fold_state_strict_load=True))
        del bundle, backend
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if not np.array_equal(values["rna_ids"], rnas.RNAID.to_numpy()) or not np.array_equal(values["compound_ids"], compounds.CompoundID.to_numpy()):
        raise ValueError("Feature cache RNA/compound IDs do not match")
    for key, ids in (("rna", "rna_ids"), ("compound", "compound_ids")):
        if values[key].shape != (len(values[ids]),256) or values[key].dtype != np.float32 or not np.isfinite(values[key]).all():
            raise ValueError("Invalid cached features")
    return values, dict(**identity, feature_sha256=sha(directory / "features.npz"))


def embeddings(model, rf, cf, graph, chunk=256):
    model.eval()
    with torch.inference_mode():
        # Base head follows deployment's singleton projection arithmetic.
        base = torch.cat([model.rna_projection(row[None]) for row in rf])
        if model.local_encoder is not None:
            local = torch.cat([model.local_encoder(graph.subset(slice(i,i+chunk))) for i in range(0,len(rf),chunk)])
            base = base + model.alpha * model.fusion_projection(local)
        rna = torch.nn.functional.normalize(base, dim=-1).cpu().numpy()
        compound = torch.cat([model.encode_compound(row[None]) for row in cf]).cpu().numpy()
    return rna, compound


def train_one(args, condition, seed, cache, identity, splits, graphs):
    from retrieval.cv1_baseline import validation_relevance
    from retrieval.compare_epochs import evaluate_embeddings
    from retrieval.cv1_step2 import write_tsv
    run = args.output_dir / f"{condition}_seed{seed}"
    if (run / "completed.json").exists():
        previous = json.loads((run / "completed.json").read_text())
        if previous["identity"] != identity or previous["epochs"] != args.epochs:
            raise ValueError("Cannot reuse a run with different provenance or epochs")
        return previous
    run.mkdir(parents=True, exist_ok=False)
    (run / "validation").mkdir()
    device = torch.device(args.device)
    torch.manual_seed(seed)
    model = LocalBiEncoder(seed=seed, condition=condition).to(device)
    graph = DenseGraphs.from_graphs(graphs).to(device)
    if condition == "D_allpool":
        graph.motif_mask[:] = True
    rf = torch.from_numpy(cache["rna"]).to(device)
    cf = torch.from_numpy(cache["compound"]).to(device)
    positions = {int(c):i for i,c in enumerate(cache["compound_ids"])}
    validation_ids, relevance = validation_relevance(splits.validation)
    query_index = torch.tensor([positions[c] for c in validation_ids], device=device)
    train_ids = np.sort(splits.train.CompoundID.unique())
    positive = torch.zeros(len(train_ids),len(rf),dtype=torch.bool,device=device)
    for i,cid in enumerate(train_ids):
        positive[i, splits.train.loc[(splits.train.CompoundID == cid) & (splits.train.Label == "1"), "RNAID"].tolist()] = True
    if not bool((positive.any(1) & (~positive).any(1)).all()):
        raise ValueError("Each train query must have both positives and other candidates")
    train_positions = {int(c):i for i,c in enumerate(train_ids)}
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    names = [f"rna_{i:06d}" for i in range(len(rf))]
    manifest = dict(condition=condition, seed=seed, epochs=args.epochs, identity=identity,
                    auxiliary_weight=CONDITIONS[condition], graph_cache_sha256=sha(args.graph_cache),
                    loss="catalogue_all_per_positive", local_loss="same masks and temperature as global",
                    candidates=len(rf), train_compounds=len(train_ids), validation_compounds=len(validation_ids),
                    hyperparameters=dict(lr=.001, weight_decay=.0001, compounds_per_batch=2, max_grad_norm=1.,
                                         layers=3, hidden=128, dropout=.1, alpha_init=0.),
                    boundary_policy="window", test_evaluated=False, selection_metric="validation recall@100",
                    job_id=os.environ.get("JOB_ID"), code_sha256={n:sha(Path(__file__).parent / n) for n in
                    ("local_experiment.py", "local_graph.py", "local_encoder.py", "losses.py")})
    write_json(run / "manifest.json", manifest)
    rows, best, started = [], None, time.monotonic()
    # The exact same initialized RNA/compound projections across all ablations.
    head_hash = hashlib.sha256(b"".join(p.detach().cpu().numpy().tobytes() for head in
        (model.rna_projection, model.compound_projection) for p in head.parameters())).hexdigest()

    def record(epoch, losses):
        nonlocal best
        rna, compound = embeddings(model, rf, cf[query_index], graph)
        metrics, queries = evaluate_embeddings(rna, compound, names, relevance)
        row = dict(epoch=epoch, **metrics, alpha=float(model.alpha), **losses)
        rows.append(row)
        write_json(run / "validation" / f"epoch{epoch}.json", queries)
        if epoch > 0 and (best is None or row["recall@100"] > best["recall@100"]):
            best = row
            torch.save(dict(state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()},
                            manifest=manifest, selected=row, format="smrtnet_local_v1"), run / "best.pt")
        write_json(run / "history.json", rows)
        print(f"fold={args.fold} {condition} seed={seed} epoch={epoch} R100={metrics['recall@100']:.6f} R500={metrics['recall@500']:.6f} alpha={float(model.alpha):.4f} elapsed={time.monotonic()-started:.1f}s", flush=True)

    record(0, dict(global_loss=None, local_loss=None, total_loss=None))
    for epoch in range(1,args.epochs+1):
        order = np.random.default_rng(np.random.SeedSequence([seed,epoch,11])).permutation(train_ids)
        losses = []
        model.train()
        for offset in range(0,len(order),2):
            cids = order[offset:offset+2]
            cindex = torch.tensor([positions[int(c)] for c in cids],device=device)
            pindex = torch.tensor([train_positions[int(c)] for c in cids],device=device)
            pos = positive[pindex]
            optimizer.zero_grad(set_to_none=True)
            compound = model.encode_compound(cf[cindex])
            base = model.rna_projection(rf)
            local = None
            if model.local_encoder is not None:
                # Isolate new-branch dropout so base projection dropout streams
                # stay matched across A--E, including the following step.
                with torch.random.fork_rng(devices=[device.index or 0] if device.type == "cuda" else []):
                    h = model.local_encoder(graph)
                base = base + model.alpha * model.fusion_projection(h)
                local = torch.nn.functional.normalize(model.local_projection(h), dim=-1)
            fused = torch.nn.functional.normalize(base,dim=-1)
            global_loss = masked_per_positive_info_nce(model.scores(compound,fused),pos,~pos)
            local_loss = masked_per_positive_info_nce(model.scores(compound,local),pos,~pos) if CONDITIONS[condition] else global_loss.new_zeros(())
            total = global_loss + CONDITIONS[condition] * local_loss
            if not bool(torch.isfinite(total)):
                raise ValueError("Nonfinite loss")
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
            losses.append([float(global_loss), float(local_loss), float(total)])
        record(epoch,dict(zip(("global_loss", "local_loss", "total_loss"),np.mean(losses,axis=0).tolist())))
        if epoch in getattr(args, "milestones", []):
            # Copy the validation-selected prefix checkpoint without consuming
            # RNG or changing optimizer state/the training trajectory.
            shutil.copyfile(run / "best.pt", run / f"best_through{epoch}.pt")
    payload = torch.load(run / "best.pt", map_location=device, weights_only=False)
    reloaded = LocalBiEncoder(seed=seed, condition=condition).to(device)
    reloaded.load_state_dict(payload["state_dict"],strict=True)
    rna, compound = embeddings(reloaded,rf,cf[query_index],graph)
    metrics, _ = evaluate_embeddings(rna,compound,names,relevance)
    for k in metrics:
        if metrics[k] != best[k]:
            raise ValueError(f"Checkpoint reload changed {k}")
    np.savez(run / "embeddings.npz",rna=rna,compound=compound,compound_ids=np.array(validation_ids))
    write_json(run / "reload_verification.json",dict(status="passed",device=args.device,metrics=metrics))
    result = dict(**manifest, best=best, head_initialization_sha256=head_hash, epoch0_metrics=rows[0],
                  checkpoint_sha256=sha(run / "best.pt"), elapsed_seconds=time.monotonic()-started,
                  status="completed", checkpoint_reload_verified=True)
    write_json(run / "completed.json",result)
    del model, reloaded, graph, rf, cf, optimizer
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=ROOT / "data/SMRTnet_data.txt")
    p.add_argument("--graph-cache",type=Path,default=ROOT / "retrieval/runs/local_structure_audit/graphs.pt")
    p.add_argument("--feature-root",type=Path,default=ROOT / "retrieval/runs/local_features")
    p.add_argument("--fold",type=int,choices=range(1,6),required=True)
    p.add_argument("--epochs",type=int,default=20)
    p.add_argument("--milestones",type=int,nargs="*",default=[])
    p.add_argument("--seeds",type=int,nargs="+",default=[42,43,44])
    p.add_argument("--conditions",choices=list(CONDITIONS),nargs="+",default=list(CONDITIONS))
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--output-dir",type=Path,required=True)
    p.add_argument("--features-only",action="store_true")
    args = p.parse_args()
    if (args.epochs < 1 or len(args.seeds) != len(set(args.seeds)) or len(args.conditions) != len(set(args.conditions))
            or any(epoch < 1 or epoch > args.epochs for epoch in args.milestones)):
        p.error("Positive epochs, unique seeds/conditions required")
    source = read_interactions(args.data)
    prepared = prepare_interaction_dataset(source)
    splits = released_cv_split(source,fold=args.fold)
    cache, identity = feature_cache(args,prepared,splits)
    if args.features_only:
        return
    graphs = load_cache(args.graph_cache,prepared)["graphs"]
    args.output_dir.mkdir(parents=True,exist_ok=True)
    results = []
    for seed in args.seeds:
        reference = None
        for condition in args.conditions:
            result = train_one(args,condition,seed,cache,identity,splits,graphs)
            initial = result["epoch0_metrics"]
            if reference is None:
                reference = result
            elif result["head_initialization_sha256"] != reference["head_initialization_sha256"] or any(
                initial[k] != reference["epoch0_metrics"][k] for k in ("recall@100","recall@500")):
                raise ValueError("Initial heads or search metrics differ across ablations")
            results.append(result)
            write_json(args.output_dir / "suite_results.json",results)
    write_json(args.output_dir / "suite_completed.json",dict(status="completed",fold=args.fold,
               epochs=args.epochs,seeds=args.seeds,conditions=args.conditions,test_evaluated=False))


if __name__ == "__main__":
    main()
