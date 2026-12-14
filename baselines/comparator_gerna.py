"""Optional GerNA-Bind predicted-structure pilot, executed only through qsub."""
from __future__ import annotations

import argparse
import ast
import json
import os
from pathlib import Path
import sys
import time
import traceback
import types

import numpy as np
import torch

from retrieval.comparator_experiment import (DEFAULT_ROOT, RNAFM_WEIGHTS, catalogue,
    check_protocol, dump, job_required, load_module, seed_all, sha)


def functions_from_source(path, names, namespace):
    """Import exact pure functions without upstream CLI or unused torchdrug imports."""
    tree = ast.parse(path.read_text())
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    if {n.name for n in nodes} != set(names):
        raise ValueError("Requested upstream function missing")
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)


def predict_structure(root, out, sequence, device):
    from rhofold.rhofold import RhoFold
    from rhofold.config import rhofold_config
    from rhofold.utils.alphabet import get_features
    # Construct the bundled RNA-FM architecture and strictly load the complete
    # RhoFold checkpoint. The upstream CLI's unconditional download is omitted.
    config = rhofold_config.copy_and_resolve_references()
    model = RhoFold(config)
    weights = root / "weights/RhoFold_pretrained.pt"
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=False)["model"], strict=True)
    model.to(device).eval()
    fasta = out / "input.fasta"
    fasta.write_text(">pilot_train_RNA\n" + sequence + "\n")
    features = get_features(str(fasta), str(fasta))
    with torch.inference_mode():
        output = model(tokens=features["tokens"].to(device), rna_fm_tokens=features["rna_fm_tokens"].to(device), seq=features["seq"])[-1]
    pdb = out / "unrelaxed_model.pdb"
    model.structure_module.converter.export_pdb_file(features["seq"],
        output["cord_tns_pred"][-1].squeeze(0).cpu().numpy(), path=str(pdb), chain_id=None,
        confidence=output["plddt"][0].cpu().numpy())
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return pdb, sha(weights)


def run(root, device, structure_only=False, random_init=False):
    job_required(gpu=device == "cuda")
    check_protocol(root)
    seed_all(42)
    start = time.time()
    out = root / "gerna/pilot"
    out.mkdir(parents=True, exist_ok=True)
    result = dict(status="running", job_id=os.environ["JOB_ID"], device=device, test_used=False)
    result_path = out / ("random_init_pilot.json" if random_init else "result.json")
    dump(result_path, result)
    try:
        from rdkit import Chem
        from rdkit.Chem import AllChem
        from Bio.PDB import PDBParser
        from torch_geometric.data import Batch, Data
        sys.path.insert(0, str(root / "sources/gerna_bind"))
        # Upstream utils/ is a namespace directory. Bind it explicitly so the
        # unrelated SMRTnet utils.py cannot shadow GerNA's own utilities.
        utilities = types.ModuleType("utils")
        utilities.__path__ = [str(root / "sources/gerna_bind/utils")]
        sys.modules["utils"] = utilities
        from net.model import GerNA
        from edl_pytorch import evidential_classification
        import fm
        from utils import net_utils
        from utils import features as fea
        data = catalogue()
        train_compounds = set(data["splits"][1]["train"])
        ci = {s: i for i, s in enumerate(data["compounds"])}
        # Select only training inputs; no test metric or test label influences the pilot.
        row = next(r for r in data["rows"] if ci[r[0]] in train_compounds and r[3] == "1")
        smiles, sequence, _, _ = row
        result["stage"] = "structure_prediction"
        dump(result_path, result)
        structure_record = out / "structure.json"
        if structure_record.exists():
            saved = json.loads(structure_record.read_text())
            pdb = out / "unrelaxed_model.pdb"
            if saved["sequence"] != sequence or sha(pdb) != saved["pdb_sha256"]:
                raise ValueError("Cached predicted structure changed")
            rhofold_sha = saved["rhofold_weights_sha256"]
        else:
            pdb, rhofold_sha = predict_structure(root, out, sequence, device)
            dump(structure_record, dict(sequence=sequence, pdb_sha256=sha(pdb),
                rhofold_weights_sha256=rhofold_sha, job_id=os.environ["JOB_ID"]))
        # The pilot uses unrelaxed predicted coordinates. This is an explicit
        # alternate input condition; the native 1000-step relaxation remains a
        # gate for including a full GerNA-Bind comparison.
        namespace = dict(np=np, torch=torch, Chem=Chem, PDBParser=PDBParser)
        functions_from_source(root / "sources/gerna_bind/data_utils/process_data.py",
                              ["extract_atom_coordinates", "parse_rna_structure"], namespace)
        functions_from_source(root / "sources/gerna_bind/utils/tankbind_feature_utils.py",
                              ["binarize", "n_hops_adj", "get_LAS_distance_constraint_mask"], namespace)
        rna_atoms, rna_coords = namespace["extract_atom_coordinates"](str(pdb), ["C4'", "N1", "P"])
        _, rna_c4 = namespace["extract_atom_coordinates"](str(pdb), ["C4'"])
        if rna_c4.shape != (31, 3) or len(rna_atoms) == 0 or not np.isfinite(rna_coords).all():
            raise ValueError("Predicted RNA coordinates incomplete")
        if structure_only:
            result.update(status="structure_passed", RNA_coordinate_atoms=len(rna_atoms),
                coordinate_condition="RhoFold single-sequence, unrelaxed pilot only", native_relaxation_verified=False,
                rhofold_weights_sha256=rhofold_sha, main_comparison_eligible=False)
            return
        rna_model, alphabet = fm.pretrained.rna_fm_t12(str(RNAFM_WEIGHTS))
        rna_model.to(device).eval()
        _, _, tokens = alphabet.get_batch_converter()([("pilot", sequence)])
        with torch.inference_mode():
            embedding = rna_model(tokens.to(device), repr_layers=[12])["representations"][12][0, 1:-1].cpu()
        del rna_model
        catalog = json.loads((root / "features/catalogue.json").read_text())
        edges = namespace["parse_rna_structure"](catalog["predicted_structures"][sequence])
        rna_graph = Data(x=embedding, edge_index=torch.tensor(edges, dtype=torch.long).T.contiguous())
        mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
        if AllChem.EmbedMolecule(mol, randomSeed=42, maxAttempts=5000) != 0:
            raise ValueError("3D conformer generation failed; no silent 2D/zero fallback")
        AllChem.MMFFOptimizeMolecule(mol)
        mol = Chem.RemoveHs(mol)
        mol_coords = mol.GetConformer().GetPositions().astype(np.float32)
        atom_ids = {'C': 1, 'N': 2, 'Br': 3, 'O': 4, 'S': 5, 'Cl': 6, 'F': 7, 'P': 8, 'I': 9}
        mol_atoms = np.array([atom_ids.get(a.GetSymbol(), 9) for a in mol.GetAtoms()])
        mol_graph = fea.simplify_atom_to_graph_data_obj(mol)
        las = namespace["get_LAS_distance_constraint_mask"](mol)
        namespace.update(vars(net_utils), np=np, torch=torch, Batch=Batch)
        functions_from_source(root / "sources/gerna_bind/inference_affinity.py", ["custom_collate_fn"], namespace)
        batch = namespace["custom_collate_fn"]([(embedding, mol_graph, rna_graph, rna_atoms, rna_c4, rna_coords, mol_atoms, mol_coords, las)])
        b = [v.to(device) for v in batch]
        model = GerNA([4, 2, 128, 128], trigonometry=True, rna_graph=True, coors=True, coors_3_bead=True, uncertainty=True).to(device)
        weights = root / "weights/Robin_random.pth"
        if not random_init:
            provenance = json.loads((root / "weights/Robin_random.download.json").read_text())
            if not provenance["checksum_verified"] or weights.stat().st_size != provenance["size"]:
                raise ValueError("Published GerNA checkpoint download is unverified")
            model.load_state_dict(torch.load(weights, map_location=device, weights_only=False), strict=True)
        arguments = [b[0], b[1], b[3], b[2], *b[4:]]
        model.eval()
        with torch.inference_mode():
            alpha, _ = model(*arguments)
            score = (alpha[:, 1] / alpha.sum(-1)).item()
        if not np.isfinite(score):
            raise ValueError("Nonfinite interaction score")
        # Verify gradients on the published architecture with a real training label.
        model.train()
        alpha_train, _ = model(*arguments)
        loss = evidential_classification(alpha_train, torch.tensor([1], device=device), lamb=0.1)
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        if not grads or not all(torch.isfinite(g).all() for g in grads):
            raise ValueError("Nonfinite GerNA gradients")
        result.update(status="passed", interaction_score=score, forward_backward_passed=True,
            checkpoint_strict_load=not random_init, initialization="fresh" if random_init else "published_Robin",
            RNA_coordinate_atoms=len(rna_atoms), ligand_atoms=mol.GetNumAtoms(),
            coordinate_condition="RhoFold single-sequence, unrelaxed pilot only", native_relaxation_verified=False,
            rhofold_weights_sha256=rhofold_sha, gerna_weights_sha256=sha(weights) if not random_init else None,
            main_comparison_eligible=False, full_candidate_coverage=False,
            score_note="Pipeline smoke test only; not a trained frozen-CV accuracy result")
    except Exception as error:
        result.update(status="failed", error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc(), main_comparison_eligible=False)
        raise
    finally:
        result["elapsed_seconds"] = time.time() - start
        dump(result_path, result)
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--structure-only", action="store_true")
    parser.add_argument("--random-init", action="store_true")
    args = parser.parse_args()
    run(args.root.resolve(), args.device, args.structure_only, args.random_init)
