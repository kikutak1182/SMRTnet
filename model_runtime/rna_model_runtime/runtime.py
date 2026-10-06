"""Inference-only runtime implementing the model distribution interface."""

from __future__ import annotations

import hashlib
import json
from os import PathLike as OSPathLike
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
from typing import Any, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from dgllife.utils import (
    CanonicalAtomFeaturizer,
    CanonicalBondFeaturizer,
    smiles_to_bigraph,
)
from torch import Tensor, nn

from smrtnet.LM_Mol.tokenizer import MolTranBertTokenizer
from smrtnet.fast_transformers.feature_maps.fourier_features import (
    orthogonal_random_matrix_,
)
from smrtnet.model import LM, SmrtNet


PathLike = Union[str, OSPathLike]
_DIMENSION = 128
_RNA_LENGTH = 31
_RNA_ALPHABET = frozenset("AUCG")
_STRUCTURE_ALPHABET = frozenset(".()")
_RNA_TOKEN_IDS = {
    "A": 0,
    "U": 1,
    "C": 2,
    "G": 3,
    "CLS": 18,
}
# sklearn.preprocessing.OneHotEncoder sorts the four fitted categories in the
# released loader, so the CNN channel order differs from the language-model IDs.
_RNA_LOCAL_INDEX = {"A": 0, "C": 1, "G": 2, "U": 3}
_STRUCTURE_IDS = {"(": 0, ")": 1, ".": 2}
_REQUIRED_ARTIFACTS = {
    "base_model",
    "retrieval_projection",
    "model_config",
    "rna_config",
    "mol_vocab",
    "empty_rna_pretrained",
    "empty_mol_pretrained",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _artifact_path(model_dir: Path, relative: str) -> Path:
    pure = PurePosixPath(relative)
    if (
        not relative
        or pure.is_absolute()
        or ".." in pure.parts
        or "." in pure.parts
        or "\\" in relative
        or "//" in relative
        or str(pure) != relative
    ):
        raise ValueError(f"Unsafe artifact path in manifest: {relative!r}")
    path = model_dir.joinpath(*pure.parts)
    if not path.is_file() or path.is_symlink():
        raise FileNotFoundError(f"Model artifact is missing or invalid: {path}")
    return path


def _load_and_verify_manifest(model_dir: Path) -> Tuple[dict, dict]:
    manifest_path = model_dir / "manifest.json"
    if not manifest_path.is_file() or manifest_path.is_symlink():
        raise FileNotFoundError(f"manifest.json not found: {manifest_path}")
    with manifest_path.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    if manifest.get("format_version") != 1:
        raise ValueError("Only model distribution format_version 1 is supported")
    if manifest.get("dimension") != _DIMENSION:
        raise ValueError(f"This runtime requires dimension {_DIMENSION}")
    if manifest.get("output_stage") != "projection_before_normalization":
        raise ValueError("Unsupported output_stage")

    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, dict):
        raise ValueError("manifest.artifacts must be an object")
    missing = sorted(_REQUIRED_ARTIFACTS.difference(artifacts))
    if missing:
        raise ValueError(f"Required model artifacts are missing: {missing}")

    paths = {}
    seen = set()
    for name, descriptor in artifacts.items():
        if not isinstance(descriptor, dict):
            raise ValueError(f"Artifact {name!r} must be an object")
        path = _artifact_path(model_dir, descriptor.get("path", ""))
        if path in seen:
            raise ValueError(f"Artifact file is declared more than once: {path}")
        seen.add(path)
        expected = descriptor.get("sha256")
        actual = _sha256(path)
        if expected != actual:
            raise ValueError(
                f"SHA-256 mismatch for artifact {name!r}: "
                f"expected {expected}, got {actual}"
            )
        paths[name] = path
    return manifest, paths


def _torch_load(path: Path, map_location: Any) -> Any:
    try:
        return torch.load(
            path, map_location=map_location, weights_only=False
        )
    except TypeError:
        return torch.load(path, map_location=map_location)


def _resolve_device(value: str) -> torch.device:
    if not isinstance(value, str) or not value:
        raise ValueError("device must be a non-empty string")
    try:
        device = torch.device(value)
    except (TypeError, RuntimeError) as error:
        raise ValueError(f"Invalid device: {value!r}") from error
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("device must be 'cpu', 'cuda', or 'cuda:N'")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is not available")
        index = 0 if device.index is None else device.index
        if index < 0 or index >= torch.cuda.device_count():
            raise ValueError(
                f"CUDA device {index} requested, but only "
                f"{torch.cuda.device_count()} device(s) are visible"
            )
        torch.cuda.set_device(index)
        return torch.device(f"cuda:{index}")
    return device


class _ProjectionHead(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, output_dim),
            nn.LayerNorm(output_dim),
        )

    def forward(self, features: Tensor) -> Tensor:
        return self.layers(features)


class Model:
    """Loaded epoch-20 model with raw, unnormalized projection outputs."""

    def __init__(
        self,
        backbone: SmrtNet,
        rna_projection: _ProjectionHead,
        compound_projection: _ProjectionHead,
        tokenizer: MolTranBertTokenizer,
        device: torch.device,
        random_seed: int,
    ) -> None:
        self._backbone = backbone.eval()
        self._rna_projection = rna_projection.eval()
        self._compound_projection = compound_projection.eval()
        self._tokenizer = tokenizer
        self._device = device
        self._random_seed = int(random_seed)
        self._node_featurizer = CanonicalAtomFeaturizer()
        self._edge_featurizer = CanonicalBondFeaturizer(self_loop=True)
        self._freeze_molformer_random_features()

    def _freeze_molformer_random_features(self) -> None:
        """Use device-independent fixed Performer feature maps at inference.

        The bundled fast-transformers implementation redraws its random map on
        every forward even in eval mode.  Generate each map once on CPU, copy
        it to the requested device, and replace the redraw hook with a no-op.
        This is required for repeatability and CPU/CUDA agreement.
        """
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self._random_seed)
            for module in self._backbone.blocks.modules():
                omega = getattr(module, "omega", None)
                if not isinstance(omega, Tensor):
                    continue
                fixed = torch.zeros(
                    tuple(omega.shape), dtype=omega.dtype, device="cpu"
                )
                if bool(getattr(module, "orthogonal", False)):
                    orthogonal_random_matrix_(fixed)
                else:
                    fixed.normal_()
                omega.copy_(fixed.to(omega.device))
                module.new_feature_map = lambda: None

    @staticmethod
    def _validate_string_sequence(values: Sequence[str], name: str) -> List[str]:
        if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
            raise ValueError(f"{name} must be a non-empty sequence of strings")
        result = list(values)
        if not result:
            raise ValueError(f"{name} must not be empty")
        if any(not isinstance(value, str) or not value for value in result):
            raise ValueError(f"Every {name} value must be a non-empty string")
        return result

    @staticmethod
    def _rna_inputs(sequence: str, structure: str) -> Tuple[Tensor, Tensor, Tensor]:
        if len(sequence) != _RNA_LENGTH:
            raise ValueError(
                f"RNA sequence must be exactly {_RNA_LENGTH} nt, got {len(sequence)}"
            )
        invalid_bases = sorted(set(sequence).difference(_RNA_ALPHABET))
        if invalid_bases:
            raise ValueError(f"RNA sequence contains invalid bases: {invalid_bases}")
        if len(structure) != len(sequence):
            raise ValueError("RNA sequence and structure lengths must match")
        invalid_structure = sorted(
            set(structure).difference(_STRUCTURE_ALPHABET)
        )
        if invalid_structure:
            raise ValueError(
                "RNA structure contains invalid characters: "
                f"{invalid_structure}"
            )

        one_hot = np.zeros((4, _RNA_LENGTH), dtype=np.float32)
        for column, base in enumerate(sequence):
            one_hot[_RNA_LOCAL_INDEX[base], column] = 1.0
        structure_ids = np.asarray(
            [_STRUCTURE_IDS[value] for value in structure], dtype=np.float32
        )[None, :]
        local = np.vstack((one_hot, structure_ids)).T[None, None, :, :]

        token_ids = [_RNA_TOKEN_IDS[base] for base in sequence]
        input_ids = torch.tensor(
            [[_RNA_TOKEN_IDS["CLS"], *token_ids]], dtype=torch.long
        )
        attention_mask = torch.ones((1, _RNA_LENGTH + 1), dtype=torch.float32)
        return torch.from_numpy(local), input_ids, attention_mask

    def _encode_rna_one(self, sequence: str, structure: str) -> Tensor:
        local, input_ids, attention_mask = self._rna_inputs(sequence, structure)
        model = self._backbone
        rna_lm_output, _ = model.pretrain_bert(
            input_ids=input_ids.to(self._device),
            attention_mask=attention_mask.to(self._device),
        )
        rna_language = rna_lm_output.last_hidden_state[:, 1:, :]
        rna_language = model.mlp_l1(rna_language)
        rna_language = model.mlp_l2(rna_language)
        rna_language = rna_language.reshape(rna_language.shape[0], -1)
        if rna_language.shape[1] != model.mlp_l3.in_features:
            raise RuntimeError("Unexpected RNA language-model output length")
        rna_language = model.mlp_l3(rna_language)
        rna_language = model.mlp_l4(rna_language)

        rna_structure = model.conv(local.to(self._device))
        channel_weights = model.se(rna_structure)
        rna_structure = model.res2d(channel_weights * rna_structure)
        rna_structure = model.avgpool(rna_structure)
        rna_structure = rna_structure.reshape(
            rna_structure.shape[0],
            rna_structure.shape[1],
            rna_structure.shape[2],
        )
        rna_structure = model.res1d(rna_structure)
        rna_structure = model.gpool(rna_structure)
        rna_structure = rna_structure.reshape(rna_structure.shape[0], -1)
        rna_structure = model.fct(rna_structure)

        features = torch.cat(
            (model.LN1(rna_language), model.LN3(rna_structure)), dim=-1
        )
        return self._rna_projection(features)

    def _compound_inputs(self, smiles: str) -> Tuple[Any, Tensor, Tensor]:
        try:
            graph = smiles_to_bigraph(
                smiles=smiles,
                add_self_loop=True,
                node_featurizer=self._node_featurizer,
                edge_featurizer=self._edge_featurizer,
            )
        except Exception as error:
            raise ValueError(f"Invalid SMILES: {smiles!r}") from error
        if graph is None or graph.num_nodes() == 0 or "h" not in graph.ndata:
            raise ValueError(f"Invalid SMILES: {smiles!r}")
        tokens = self._tokenizer.batch_encode_plus(
            [smiles], padding=True, add_special_tokens=True
        )
        input_ids = torch.as_tensor(tokens["input_ids"], dtype=torch.long)
        attention_mask = torch.as_tensor(tokens["attention_mask"])
        return graph, input_ids, attention_mask

    def _encode_compound_one(self, smiles: str) -> Tensor:
        graph, input_ids, attention_mask = self._compound_inputs(smiles)
        model = self._backbone
        graph = graph.to(self._device)
        node_features = model.gnn(graph, graph.ndata["h"])
        graph_features = model.readout(graph, node_features)
        graph_features = model.transform(graph_features)

        token_embeddings = model.tok_emb(input_ids.to(self._device))
        molformer = model.drop_molformer(token_embeddings)
        molformer = model.blocks(
            molformer,
            length_mask=LM(attention_mask.sum(-1).to(self._device)),
        )
        molformer = model.mlp_d1(molformer)
        molformer = molformer.view(
            molformer.shape[0], molformer.shape[2], molformer.shape[1]
        )
        molformer = F.adaptive_max_pool1d(molformer, 128)
        molformer = molformer.reshape(molformer.shape[0], -1)
        molformer = model.mlp_d2(molformer)

        features = torch.cat(
            (model.LN2(molformer), model.LN4(graph_features)), dim=-1
        )
        return self._compound_projection(features)

    @staticmethod
    def _finalize(chunks: List[Tensor], expected_rows: int) -> np.ndarray:
        values = torch.cat(chunks, dim=0).detach().float().cpu().numpy()
        values = np.asarray(values, dtype=np.float32)
        if values.shape != (expected_rows, _DIMENSION):
            raise RuntimeError(f"Unexpected embedding shape: {values.shape}")
        if not np.isfinite(values).all():
            raise RuntimeError("Embedding contains NaN or Inf")
        if np.any(np.linalg.norm(values, axis=1) <= 1e-12):
            raise RuntimeError("Embedding contains a zero vector")
        return values

    def encode_rna(
        self,
        sequences: Sequence[str],
        structures: Optional[Sequence[Optional[str]]] = None,
    ) -> np.ndarray:
        sequence_values = self._validate_string_sequence(sequences, "sequences")
        if structures is None:
            raise ValueError("RNA secondary structure is required by this model")
        if isinstance(structures, (str, bytes)) or not isinstance(
            structures, Sequence
        ):
            raise ValueError("structures must be a sequence of strings")
        structure_values = list(structures)
        if len(structure_values) != len(sequence_values):
            raise ValueError("sequences and structures must have the same length")
        if any(value is None for value in structure_values):
            raise ValueError("RNA secondary structure is required for every input")

        chunks = []
        with torch.inference_mode():
            for sequence, structure in zip(sequence_values, structure_values):
                if not isinstance(structure, str) or not structure:
                    raise ValueError("Every structure must be a non-empty string")
                chunks.append(self._encode_rna_one(sequence, structure))
        return self._finalize(chunks, len(sequence_values))

    def encode_compound(self, smiles: Sequence[str]) -> np.ndarray:
        smiles_values = self._validate_string_sequence(smiles, "smiles")
        chunks = []
        with torch.inference_mode():
            for value in smiles_values:
                chunks.append(self._encode_compound_one(value))
        return self._finalize(chunks, len(smiles_values))


def load_model(model_dir: PathLike, device: str) -> Model:
    """Load a complete model bundle without network or repository access."""
    root = Path(model_dir).expanduser().resolve()
    if not root.is_dir() or root.is_symlink():
        raise FileNotFoundError(f"Model directory not found: {root}")
    manifest, paths = _load_and_verify_manifest(root)
    torch_device = _resolve_device(device)

    with paths["model_config"].open("r", encoding="utf-8") as handle:
        config_values = json.load(handle)
    config_values.update(
        {
            "cuda": 0 if torch_device.index is None else torch_device.index,
            "mode": "SPU",
            "lm_rna_config": str(paths["rna_config"]),
            "lm_rna_model": str(paths["empty_rna_pretrained"]),
            "lm_mol_model": str(paths["empty_mol_pretrained"]),
        }
    )
    config = SimpleNamespace(**config_values)

    random_seed = 42
    torch.manual_seed(random_seed)
    if torch_device.type == "cuda":
        torch.cuda.manual_seed_all(random_seed)
    backbone = SmrtNet(config)
    state = _torch_load(paths["base_model"], map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    if not isinstance(state, dict):
        raise TypeError("base_model does not contain a state dictionary")
    backbone.load_state_dict(state, strict=True)
    del state
    backbone = backbone.to(torch_device).eval()

    projection = _torch_load(
        paths["retrieval_projection"], map_location="cpu"
    )
    if not isinstance(projection, dict):
        raise TypeError("retrieval_projection must contain a dictionary")
    projection_dim = int(projection.get("projection_dim", -1))
    hidden_dim = int(projection.get("projection_hidden_dim", -1))
    if projection_dim != manifest["dimension"] or hidden_dim <= 0:
        raise ValueError("Projection dimensions do not match manifest")

    rna_projection = _ProjectionHead(256, hidden_dim, projection_dim)
    compound_projection = _ProjectionHead(256, hidden_dim, projection_dim)
    rna_projection.load_state_dict(projection["rna_projection"], strict=True)
    compound_projection.load_state_dict(
        projection["compound_projection"], strict=True
    )
    rna_projection = rna_projection.to(torch_device).eval()
    compound_projection = compound_projection.to(torch_device).eval()
    tokenizer = MolTranBertTokenizer(str(paths["mol_vocab"]))

    return Model(
        backbone=backbone,
        rna_projection=rna_projection,
        compound_projection=compound_projection,
        tokenizer=tokenizer,
        device=torch_device,
        random_seed=random_seed,
    )
