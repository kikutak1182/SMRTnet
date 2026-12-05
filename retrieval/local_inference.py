"""Raw RNA/SMILES inference for experimental local bi-encoder checkpoints.

Returns independent unit vectors for exact cosine or the existing FAISS IVF
interface. The existing distribution bundle is never modified.
"""
from pathlib import Path

import numpy as np
import torch
from torch import nn

from retrieval.local_encoder import LocalBiEncoder
from retrieval.local_graph import build_graph, DenseGraphs
from retrieval.local_experiment import sha


class LocalRetrievalModel:
    def __init__(self, checkpoint, *, root=None, device="cpu"):
        from rna_retrieval import ModelBundle
        root = Path(root) if root else Path(__file__).resolve().parents[1]
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if payload.get("format") != "smrtnet_local_v1":
            raise ValueError("Unsupported local checkpoint format")
        manifest = payload["manifest"]
        if manifest["condition"] == "C_structure_shuffle":
            raise ValueError("This control requires its frozen catalogue shuffle mapping; use the ablation evaluator")
        identity = manifest["identity"]
        fold = identity["fold"]
        base = root / f"results/SMRTnet_model/SMRTnet_cv{fold}.pth"
        if sha(base) != identity["backbone_sha256"]:
            raise ValueError("Base checkpoint hash mismatch")
        bundle = ModelBundle.load(root / "model_distribution/rna_compound_model_epoch20_v1_r2",device=device)
        bundle.verify()
        self.backend = bundle._backend
        state = torch.load(base,map_location="cpu",weights_only=False)
        self.backend._backbone.load_state_dict(state.get("state_dict",state),strict=True)
        self.backend._freeze_molformer_random_features()
        self.backend._backbone.eval().requires_grad_(False)
        # Private singleton feature calls avoid the 128D public finalizer.
        self.backend._rna_projection = nn.Identity()
        self.backend._compound_projection = nn.Identity()
        self.model = LocalBiEncoder(seed=manifest["seed"],condition=manifest["condition"]).to(device).eval()
        self.model.load_state_dict(payload["state_dict"],strict=True)
        self.condition = manifest["condition"]
        self.device = torch.device(device)

    def encode_rna(self, sequences, structures):
        if isinstance(sequences,str) or isinstance(structures,str) or not sequences or len(sequences) != len(structures):
            raise ValueError("Nonempty sequence and structure lists of equal length required")
        graphs = [build_graph(s,d,i) for i,(s,d) in enumerate(zip(sequences,structures))]
        graph = DenseGraphs.from_graphs(graphs).to(self.device)
        if self.condition == "D_allpool":
            graph.motif_mask[:] = True
        with torch.inference_mode():
            features = torch.cat([self.backend._encode_rna_one(s,d) for s,d in zip(sequences,structures)])
            return self.model.encode_rna(features,graph).cpu().numpy().astype(np.float32)

    def encode_compound(self, smiles):
        if isinstance(smiles,str) or not smiles:
            raise ValueError("A nonempty list of SMILES is required")
        with torch.inference_mode():
            return torch.cat([self.model.encode_compound(self.backend._encode_compound_one(s)) for s in smiles]).cpu().numpy().astype(np.float32)
