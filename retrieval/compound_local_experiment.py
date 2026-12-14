"""RNA=C; compound atom/BRICS/SMARTS local pooling: 75 new 200-epoch runs.

Separate files and output keep the concurrently frozen RNA study unchanged.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import shutil

import numpy as np
import pandas as pd
import torch

from retrieval.dataset import read_interactions, prepare_interaction_dataset, released_cv_split
from retrieval.local_experiment import sha, write_json
from retrieval.local_graph import DenseGraphs, load_cache
from retrieval.local_duration import SEEDS, BUDGETS, METRICS, PACKAGES, selected_row, plot_curves
from retrieval.compound_local_features import FDEF, FAMILIES, group_definition, TokenBatch
from retrieval.compound_local_encoder import CONDITIONS, KINDS, AUXILIARY, CompoundLocalBiEncoder
from retrieval import compound_local_train as training

ROOT = Path(__file__).resolve().parents[1]
VERSIONS = (*PACKAGES, "rdkit")


def verify_hashes(values):
    for path, digest in values.items():
        if sha(path) != digest:
            raise ValueError(f"Frozen input/code changed: {path}")


def read_plan(output, *, test=False):
    plan = json.loads((output / "protocol.json").read_text())
    verify_hashes({**plan["code_sha256"], **plan["input_sha256"],
                   **(plan["test_feature_sha256"] if test else {})})
    if {name:version(name) for name in VERSIONS} != plan["packages"]:
        raise ValueError("Software differs from the frozen protocol")
    return plan


def prepare(args):
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    previous = ROOT / "retrieval/runs/local_cv200_20261025"
    old = json.loads((previous / "protocol.json").read_text())
    verify_hashes({**old["input_sha256"], **old["test_feature_sha256"]})
    assert {name:version(name) for name in PACKAGES} == old["packages"]
    inputs = dict(old["input_sha256"])
    inputs[str(FDEF)] = sha(FDEF)
    references = []
    for fold in range(1,6):
        for seed in SEEDS:
            run = previous / f"fold{fold}/C_seed{seed}"
            done = json.loads((run / "completed.json").read_text())
            assert done["epochs"] == 200 and done["checkpoint_reload_verified"]
            assert done["identity"] == old["identities"][str(fold)]
            assert sha(run / "best.pt") == done["checkpoint_sha256"]
            for name in ("best.pt", "best_through20.pt", "completed.json", "history.json", "embeddings.npz"):
                inputs[str(run / name)] = sha(run / name)
            references.append(dict(fold=fold, seed=seed, condition="C", run=str(run)))
    prepared = prepare_interaction_dataset(read_interactions(ROOT / "data/SMRTnet_data.txt"))
    compounds = prepared.drop_duplicates("CompoundID").sort_values("CompoundID")
    assert compounds.CompoundID.tolist() == list(range(341))
    definitions = [dict(compound_id=int(cid), **group_definition(smiles)) for cid,smiles in compounds[["CompoundID","SMILES"]].itertuples(index=False,name=None)]
    audit = dict(compounds=len(definitions), atom_min=min(r["atoms"] for r in definitions), atom_max=max(r["atoms"] for r in definitions),
        brics_no_cut_compounds=sum(not r["brics_cuts"] for r in definitions),
        brics_fragment_mean=float(np.mean([len(r["brics"]) for r in definitions])),
        brics_fragment_max=max(len(r["brics"]) for r in definitions),
        smarts_group_mean=float(np.mean([len(r["smarts"]) for r in definitions])),
        smarts_group_max=max(len(r["smarts"]) for r in definitions),
        smarts_fallback_compounds=sum(r["smarts_fallback"] for r in definitions),
        smarts_mean_coverage=float(np.mean([r["smarts_coverage"] for r in definitions])),
        family_counts=dict(Counter(g["family"] for r in definitions for g in r["smarts"])),
        atom_order="dgllife CanonicalRankAtoms -> RenumberAtoms, checked against runtime features/topology during extraction",
        labels_used_for_groups=False, rdkit_version=version("rdkit"), feature_definition_sha256=sha(FDEF))
    output.mkdir(parents=True)
    (output / "joblogs").mkdir()
    write_json(output / "chemical_groups.json", definitions)
    write_json(output / "chemical_audit.json", audit)
    inputs[str(output / "chemical_groups.json")] = sha(output / "chemical_groups.json")
    files = [ROOT / "retrieval" / name for name in ("compound_local_experiment.py", "compound_local_train.py",
        "compound_local_features.py", "compound_local_encoder.py", "run_compound_local.sh", "dataset.py", "local_encoder.py",
        "local_experiment.py", "local_graph.py", "local_duration.py", "local_inference.py", "losses.py", "compare_epochs.py", "cv1_baseline.py", "train.py")]
    plan = dict(experiment="compound_local_v1", created_utc=datetime.now(timezone.utc).isoformat(), gpu_name="NVIDIA RTX 6000 Ada Generation",
        packages={name:version(name) for name in VERSIONS}, epochs=200, seeds=list(SEEDS), budgets=list(BUDGETS),
        conditions=list(CONDITIONS), expected_new_runs=75, reference_runs=references, reference_root=str(previous),
        feature_root=old["feature_root"], graph_cache=old["graph_cache"], identities=old["identities"],
        input_sha256=inputs, test_feature_sha256=old["test_feature_sha256"], code_sha256={str(p):sha(p) for p in files},
        hyperparameters=old["hyperparameters"], auxiliary_weight=AUXILIARY,
        rna_policy="C architecture; released backbones frozen; RNA local branch and both projection heads retrained from common initialization",
        compound_policy="Frozen GAT contextual atoms; residual 128D local pooling before L2; beta starts at zero; RNA-independent attention",
        fragment_policy="Mean contextual atom features within BRICS groups, not isolated-fragment GNN re-encoding",
        smarts_policy="BaseFeatures.fdef families; overlapping atom sets; family one-hot; full-molecule fallback when no match",
        local_loss="F4 lambda=.1: attention-pooled fragment branch contrasted against fused RNA; no individual fragment binding labels",
        selection="Within fold/seed validation Recall@100; earliest tie; exclude epoch0",
        test_policy="Previously inspected test sets: ongoing comparison, not independent confirmation",
        contrasts=[("C","F1"),("F1","F2"),("F2","F3"),("F3","F4"),("F3","S1"),("C","F3"),("C","S1")],
        sources=["https://www.rdkit.org/docs/GettingStartedInPython.html#chemical-features-and-pharmacophores", "https://www.rdkit.org/docs/source/rdkit.Chem.BRICS.html"])
    write_json(output / "protocol.json", plan)
    for path in files:
        target = output / "source_snapshot" / path.relative_to(ROOT)
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(path,target)
    print(json.dumps(audit,indent=2),flush=True)
    print("Frozen 75-run protocol plus 15 existing C references",flush=True)


def gpu_environment(plan):
    if not os.environ.get("JOB_ID") or not torch.cuda.is_available():
        raise RuntimeError("GPU work requires a scheduled job")
    assert torch.cuda.get_device_name(0) == plan["gpu_name"]
    return dict(host=platform.node(), gpu_name=torch.cuda.get_device_name(0), torch=torch.__version__,
                cuda=torch.version.cuda, job=os.environ["JOB_ID"], task=int(os.environ["SGE_TASK_ID"]))


def extract(args):
    output = args.output.resolve()
    plan = read_plan(output,test=True)
    env = gpu_environment(plan)
    fold = env["task"]
    assert 1 <= fold <= 5
    training.extract_atom_cache(ROOT,output,plan,fold)
    read_plan(output,test=True)
    write_json(output / f"features/fold{fold}/environment.json",dict(status="passed",**env))


def worker(args):
    output = args.output.resolve()
    plan = read_plan(output)
    env = gpu_environment(plan)
    ci, block = divmod(env["task"]-1,15)
    assert 0 <= ci < len(CONDITIONS)
    condition,fold,seed = CONDITIONS[ci],block//3+1,SEEDS[block%3]
    payload, cache_verification = training.load_atom_cache(output,fold,plan["identities"][str(fold)])
    source = read_interactions(ROOT / "data/SMRTnet_data.txt")
    prepared = prepare_interaction_dataset(source)
    splits = released_cv_split(source,fold=fold)
    graphs = load_cache(plan["graph_cache"],prepared)["graphs"]
    raw_rna = np.load(Path(plan["feature_root"]) / f"fold{fold}/features.npz")["rna"]
    passed = output / f"compatibility/fold{fold}/seed{seed}_passed.json"
    reference = Path(plan["reference_root"]) / f"fold{fold}/C_seed{seed}"
    if condition == "F1":
        destination = output / "compatibility"
        training.train_one(destination,fold,seed,"C",raw_rna,payload,splits,graphs,plan["identities"][str(fold)],epochs=20)
        replay = destination / f"fold{fold}/C_seed{seed}"
        assert json.loads((replay / "history.json").read_text()) == json.loads((reference / "history.json").read_text())[:21]
        current = torch.load(replay / "best.pt",map_location="cpu",weights_only=False)
        old = torch.load(reference / "best_through20.pt",map_location="cpu",weights_only=False)
        assert current["selected"] == old["selected"]
        assert all(torch.equal(v,current["state_dict"][k]) for k,v in old["state_dict"].items())
        write_json(passed,dict(status="passed",history_identical=True,reference_tensors_identical=True))
    assert json.loads(passed.read_text())["status"] == "passed"
    result = training.train_one(output,fold,seed,condition,raw_rna,payload,splits,graphs,plan["identities"][str(fold)])
    old = json.loads((reference / "completed.json").read_text())
    assert result["head_initialization_sha256"] == old["head_initialization_sha256"]
    for metric in METRICS:
        assert result["epoch0_metrics"][metric] == old["epoch0_metrics"][metric]
    read_plan(output)
    write_json(output / f"fold{fold}/{condition}_seed{seed}_verified.json",dict(status="passed",**env,
        feature_cache_sha256=cache_verification["sha256"],fold=fold,seed=seed,condition=condition))


def collect(args):
    from retrieval.local_encoder import LocalBiEncoder
    from retrieval.local_experiment import embeddings
    from retrieval.cv1_baseline import validation_relevance
    from retrieval.compare_epochs import evaluate_embeddings
    output = args.output.resolve()
    plan = read_plan(output,test=True)
    new = [dict(fold=f,seed=s,condition=c,run=str(output / f"fold{f}/{c}_seed{s}")) for f in range(1,6) for s in SEEDS for c in CONDITIONS]
    entries = plan["reference_runs"]+new
    selected,curves,validation = [],[],[]
    for entry in entries:
        run = Path(entry["run"])
        done = json.loads((run / "completed.json").read_text())
        history = json.loads((run / "history.json").read_text())
        assert done["status"]=="completed" and done["epochs"]==200 and done["checkpoint_reload_verified"]
        assert sha(run / "best.pt")==done["checkpoint_sha256"]
        assert [r["epoch"] for r in history]==list(range(201))
        assert done["identity"]==plan["identities"][str(entry["fold"])]
        if entry["condition"]!="C":
            assert json.loads((run.parent / f"{entry['condition']}_seed{entry['seed']}_verified.json").read_text())["status"]=="passed"
        best=selected_row(history,200)
        assert best==done["best"]
        selected.append(dict(**entry,epoch=best["epoch"],checkpoint_sha256=done["checkpoint_sha256"]))
        curves.extend(dict(**{k:entry[k] for k in ("condition","fold","seed")},**row) for row in history)
        for budget in BUDGETS:
            row=selected_row(history,budget)
            validation.append(dict(**{k:entry[k] for k in ("condition","fold","seed")},budget=budget,**{k:row[k] for k in METRICS}))
    assert len(selected)==90
    report=output / "report"
    report.mkdir(exist_ok=False)
    write_json(report / "selection_frozen.json",dict(rows=selected,test_used_for_selection=False,protocol_sha256=sha(output / "protocol.json")))
    vf=pd.DataFrame(validation)
    vf.to_csv(report / "validation_seed_results.tsv",sep="\t",index=False)
    vf.groupby(["condition","budget","fold"])[list(METRICS)].mean().groupby(["condition","budget"]).mean().to_csv(report / "validation_by_budget.tsv",sep="\t")
    pd.DataFrame(curves).to_csv(report / "learning_curves.tsv",sep="\t",index=False)
    source=read_interactions(ROOT / "data/SMRTnet_data.txt")
    prepared=prepare_interaction_dataset(source)
    graph=DenseGraphs.from_graphs(load_cache(plan["graph_cache"],prepared)["graphs"])
    reloads,results,attention=[],[],[]
    for fold in range(1,6):
        payload,_=training.load_atom_cache(output,fold,plan["identities"][str(fold)])
        cf=payload["global_compound"]
        raw=np.load(Path(plan["feature_root"]) / f"fold{fold}/features.npz")
        rf=torch.from_numpy(raw["rna"])
        split=released_cv_split(source,fold=fold)
        val_ids,val_labels=validation_relevance(split.validation)
        names=[f"rna_{i:06d}" for i in range(len(rf))]
        token_batches={kind:TokenBatch.from_cache(payload,kind) for kind in ("atom","brics","smarts")}
        for entry in selected:
            if entry["fold"]!=fold:continue
            checkpoint=torch.load(Path(entry["run"]) / "best.pt",map_location="cpu",weights_only=False)
            if entry["condition"]=="C":
                model=LocalBiEncoder(seed=entry["seed"],condition="C").eval()
                model.load_state_dict(checkpoint["state_dict"],strict=True)
                rna,compounds=embeddings(model,rf,cf[val_ids],graph)
            else:
                model=CompoundLocalBiEncoder(seed=entry["seed"],compound_condition=entry["condition"],atom_width=payload["atom_width"]).eval()
                model.load_state_dict(checkpoint["state_dict"],strict=True)
                rna=training.rna_embeddings(model,rf,graph)
                compounds=training.compound_embeddings(model,cf,val_ids,token_batches[KINDS[entry["condition"]]])
            saved=np.load(Path(entry["run"]) / "embeddings.npz")
            np.testing.assert_allclose(rna,saved["rna"],atol=1e-3,rtol=1e-4)
            np.testing.assert_allclose(compounds,saved["compound"],atol=1e-3,rtol=1e-4)
            replay,_=evaluate_embeddings(rna,compounds,names,val_labels)
            for key,value in replay.items():np.testing.assert_allclose(value,checkpoint["selected"][key],atol=1e-8,rtol=0)
            reloads.append(dict(**entry,status="passed"))
        print(f"CPU verified all compound conditions in fold {fold}",flush=True)
    write_json(report / "reload_verification.json",dict(status="passed",rows=reloads))
    for fold in range(1,6):
        payload,_=training.load_atom_cache(output,fold,plan["identities"][str(fold)])
        cf=payload["global_compound"]
        token_batches={kind:TokenBatch.from_cache(payload,kind) for kind in ("atom","brics","smarts")}
        ids,labels=validation_relevance(released_cv_split(source,fold=fold).test)
        for entry in selected:
            if entry["fold"]!=fold:continue
            cp=torch.load(Path(entry["run"]) / "best.pt",map_location="cpu",weights_only=False)
            if entry["condition"]=="C":
                model=LocalBiEncoder(seed=entry["seed"],condition="C").eval()
                model.load_state_dict(cp["state_dict"],strict=True)
                with torch.inference_mode():compounds=torch.cat([model.encode_compound(cf[c:c+1]) for c in ids]).numpy()
            else:
                model=CompoundLocalBiEncoder(seed=entry["seed"],compound_condition=entry["condition"],atom_width=payload["atom_width"]).eval()
                model.load_state_dict(cp["state_dict"],strict=True)
                tokens=token_batches[KINDS[entry["condition"]]]
                compounds=training.compound_embeddings(model,cf,ids,tokens)
                with torch.inference_mode():
                    _,weights=model.compound_local(tokens.subset(ids),return_weights=True)
                for i,cid in enumerate(ids):
                    attention.append(dict(fold=fold,condition=entry["condition"],seed=entry["seed"],compound_id=cid,
                        kind=KINDS[entry["condition"]],weights=weights[i,tokens.mask[cid]].tolist()))
            rna=np.load(Path(entry["run"]) / "embeddings.npz")["rna"]
            metrics,queries=evaluate_embeddings(rna,compounds,[f"rna_{i:06d}" for i in range(len(rna))],labels)
            results.append(dict(**entry,**metrics))
            write_json(report / f"fold{fold}_{entry['condition']}_seed{entry['seed']}_test_queries.json",queries)
        print(f"Scored compound-local test fold {fold}",flush=True)
    write_json(report / "test_attention_weights.json",attention)
    frame=pd.DataFrame(results)
    frame.to_csv(report / "test_seed_results.tsv",sep="\t",index=False)
    fold_means=frame.groupby(["condition","fold"])[list(METRICS)].mean()
    fold_means.to_csv(report / "test_fold_means.tsv",sep="\t")
    summary=fold_means.groupby("condition").mean()
    summary.to_csv(report / "test_summary.tsv",sep="\t")
    paired=[]
    for ref,candidate in plan["contrasts"]:
        a=frame[frame.condition==ref].set_index(["fold","seed"])
        b=frame[frame.condition==candidate].set_index(["fold","seed"])
        delta=b['recall@100']-a['recall@100']
        paired.append(dict(reference=ref,candidate=candidate,delta_recall100=float(delta.groupby('fold').mean().mean()),improved_runs=int((delta>0).sum()),worsened_runs=int((delta<0).sum())))
    pd.DataFrame(paired).to_csv(report / "paired_comparisons.tsv",sep="\t",index=False)
    plot_curves(pd.DataFrame(curves),report)
    lines=["# 化合物局所情報：200 epoch比較", "", "RNA側C、化合物側5条件。新規75モデル＋既存C 15モデル。", "",
        "| 条件 | Recall@100 | Recall@500 | HitRate@100 | MRR@500 |", "| --- | ---: | ---: | ---: | ---: |"]
    for condition in ('C',*CONDITIONS):
        row=summary.loc[condition]
        lines.append(f"| {condition} | {row['recall@100']*100:.2f}% | {row['recall@500']*100:.2f}% | {row['hit_rate@100']*100:.2f}% | {row['mrr@500']:.4f} |")
    lines += ["", "F4の補助loss係数は0.1。S1はSMARTS Chemical Features Attention。",
        "testは参照済みの継続比較。Attention重みは局所結合部位の実験的証明ではない。", ""]
    (report / 'summary.md').write_text('\n'.join(lines))
    write_json(report / "summary.json",dict(status="completed",new_models=75,reference_models=15,cpu_reload_verified=len(reloads),rows=summary.reset_index().to_dict(orient="records"),contrasts=paired,test_policy=plan['test_policy']))
    print(summary.to_string(),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('prepare','extract','worker','collect'))
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    {'prepare':prepare,'extract':extract,'worker':worker,'collect':collect}[args.command](args)


if __name__=='__main__':main()
