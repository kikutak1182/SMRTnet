"""Independent SMRTnet RNA and compound encoders.

The released SMRTnet ``forward`` mixes the four modalities with cross-attention.
For bi-encoder retrieval we instead expose the four 128-dimensional vectors
immediately before that multimodal fusion:

* ``Er``: RNASwan-seq/RNA-language-model branch (``v_Pe`` in SMRTnet)
* ``Es``: RNA sequence-secondary-structure CNN branch (``v_P``)
* ``Em``: MolFormer/chemical-language-model branch (``v_De``)
* ``Et``: molecular-topology DGL-GAT branch (``v_D``)

This module deliberately does not add projection heads or a contrastive loss.
It only extracts representations learned by a released SMRTnet checkpoint.
"""

from __future__ import annotations

import pickle
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Union

import torch
import torch.nn.functional as F
from torch import Tensor, nn


REPO_ROOT = Path(__file__).resolve().parents[1]

# The released ``smrtnet`` package imports LM_RNA and LM_Mol as top-level
# modules. Make those repository directories importable regardless of cwd.
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from smrtnet.model import LM, SmrtNet  # noqa: E402


PathLike = Union[str, Path]


@dataclass(frozen=True)
class RNAEncoderOutput:
    """The two independent RNA representations before MDF cross-attention."""

    rna_language: Tensor
    rna_structure: Tensor

    @property
    def Er(self) -> Tensor:
        """RNASwan-seq representation (SMRTnet ``v_Pe``)."""
        return self.rna_language

    @property
    def Es(self) -> Tensor:
        """Sequence-secondary-structure CNN representation (``v_P``)."""
        return self.rna_structure

    @property
    def concatenated(self) -> Tensor:
        """Return ``concat(Er, Es)`` without adding a projection head."""
        return torch.cat((self.Er, self.Es), dim=-1)


@dataclass(frozen=True)
class CompoundEncoderOutput:
    """The two independent compound representations before MDF attention."""

    molformer: Tensor
    graph: Tensor

    @property
    def Em(self) -> Tensor:
        """MolFormer representation (SMRTnet ``v_De``)."""
        return self.molformer

    @property
    def Et(self) -> Tensor:
        """Molecular-topology DGL-GAT representation (SMRTnet ``v_D``)."""
        return self.graph

    @property
    def concatenated(self) -> Tensor:
        """Return ``concat(Em, Et)`` without adding a projection head."""
        return torch.cat((self.Em, self.Et), dim=-1)


def _resolve_path(path: PathLike, description: str) -> Path:
    value = Path(path).expanduser()
    if not value.is_absolute():
        value = REPO_ROOT / value
    value = value.resolve()
    if not value.exists():
        raise FileNotFoundError(f"{description} was not found: {value}")
    return value


def _resolve_config_paths(config: Any) -> None:
    """Convert the relative paths saved in config.pkl to absolute paths."""
    for attribute in (
        "lm_rna_config",
        "lm_rna_model",
        "lm_mol_config",
        "lm_mol_model",
    ):
        if not hasattr(config, attribute):
            raise AttributeError(f"SMRTnet config has no attribute {attribute!r}")
        resolved = _resolve_path(
            getattr(config, attribute), f"config.{attribute}"
        )
        setattr(config, attribute, str(resolved))


class SMRTnetEncoders(nn.Module):
    """Expose the four unimodal branches of a checkpointed SMRTnet model.

    ``encode_rna`` has no compound argument, and ``encode_compound`` has no RNA
    argument. Their outputs can therefore be precomputed independently for
    future bi-encoder retrieval.
    """

    def __init__(self, backbone: SmrtNet, checkpoint_path: Path) -> None:
        super().__init__()
        self.backbone = backbone
        self.checkpoint_path = checkpoint_path

    @classmethod
    def from_checkpoint(
        cls,
        config_path: PathLike,
        checkpoint_path: PathLike,
        cuda: int = 0,
    ) -> "SMRTnetEncoders":
        """Build SMRTnet and strictly load a released full-model checkpoint."""
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is required by the released SMRTnet implementation"
            )
        if cuda < 0 or cuda >= torch.cuda.device_count():
            raise ValueError(
                f"CUDA device {cuda} was requested, but "
                f"{torch.cuda.device_count()} logical device(s) are visible"
            )

        config_path = _resolve_path(config_path, "SMRTnet config")
        checkpoint_path = _resolve_path(
            checkpoint_path, "SMRTnet checkpoint"
        )

        # config.pkl is a trusted artifact distributed with SMRTnet.
        with config_path.open("rb") as handle:
            config = pickle.load(handle)
        config.cuda = cuda
        config.mode = "SPU"
        _resolve_config_paths(config)

        torch.cuda.set_device(cuda)
        device = torch.device(f"cuda:{cuda}")

        # SmrtNet first initializes its two base language models. Loading the
        # full CV checkpoint afterwards replaces all four encoder branches with
        # the weights learned by SMRTnet training.
        backbone = SmrtNet(config)
        state_dict = torch.load(checkpoint_path, map_location="cpu")
        if isinstance(state_dict, dict) and "state_dict" in state_dict:
            state_dict = state_dict["state_dict"]
        if not isinstance(state_dict, dict):
            raise TypeError("Checkpoint does not contain a state dictionary")
        backbone.load_state_dict(state_dict, strict=True)
        del state_dict

        backbone = backbone.to(device)
        backbone.eval()
        return cls(backbone, checkpoint_path).to(device).eval()

    @property
    def device(self) -> torch.device:
        return next(self.backbone.parameters()).device

    def encode_rna(
        self,
        rna_local: Tensor,
        input_ids: Tensor,
        attention_mask: Tensor,
    ) -> RNAEncoderOutput:
        """Encode RNA sequence and secondary structure without a compound."""
        model = self.backbone

        rna_lm_output, _ = model.pretrain_bert(
            input_ids=input_ids.long(),
            attention_mask=attention_mask,
        )
        if not hasattr(rna_lm_output, "last_hidden_state"):
            raise RuntimeError(
                "RNASwan-seq output has no last_hidden_state; check the "
                "SMRTnet/Transformers installation"
            )

        # Drop the CLS token, then reproduce the original SMRTnet reductions.
        rna_language = rna_lm_output.last_hidden_state[:, 1:, :]
        rna_language = F.dropout(
            model.mlp_l1(rna_language), 0.3, training=self.training
        )
        rna_language = F.dropout(
            model.mlp_l2(rna_language), 0.1, training=self.training
        )
        rna_language = rna_language.reshape(rna_language.shape[0], -1)
        expected_features = model.mlp_l3.in_features
        if rna_language.shape[1] != expected_features:
            raise ValueError(
                "SMRTnet RNA-LM reduction expects "
                f"{expected_features} flattened features, got "
                f"{rna_language.shape[1]}. The released model expects a "
                "31-nt RNA window."
            )
        rna_language = F.dropout(
            model.mlp_l3(rna_language), 0.3, training=self.training
        )
        rna_language = F.dropout(
            model.mlp_l4(rna_language), 0.1, training=self.training
        )

        rna_structure = model.conv(rna_local)
        rna_structure = F.dropout(
            rna_structure, 0.1, training=self.training
        )
        channel_weights = model.se(rna_structure)
        rna_structure = model.res2d(channel_weights * rna_structure)
        rna_structure = F.dropout(
            rna_structure, 0.5, training=self.training
        )
        rna_structure = model.avgpool(rna_structure)
        rna_structure = rna_structure.reshape(
            rna_structure.shape[0],
            rna_structure.shape[1],
            rna_structure.shape[2],
        )
        rna_structure = model.res1d(rna_structure)
        rna_structure = F.dropout(
            rna_structure, 0.3, training=self.training
        )
        rna_structure = model.gpool(rna_structure)
        rna_structure = rna_structure.reshape(rna_structure.shape[0], -1)
        rna_structure = model.fct(rna_structure)

        # These are exactly the LayerNorm positions immediately preceding MDF.
        return RNAEncoderOutput(
            rna_language=model.LN1(rna_language),
            rna_structure=model.LN3(rna_structure),
        )

    def encode_compound(
        self,
        graph: Any,
        input_ids: Tensor,
        attention_mask: Tensor,
    ) -> CompoundEncoderOutput:
        """Encode compound SMILES and molecular graph without an RNA input."""
        model = self.backbone

        node_features = graph.ndata["h"]
        node_features = model.gnn(graph, node_features)
        graph_features = model.readout(graph, node_features)
        graph_features = model.transform(graph_features)

        token_embeddings = model.tok_emb(input_ids.long())
        molformer = model.drop_molformer(token_embeddings)
        molformer = model.blocks(
            molformer,
            length_mask=LM(attention_mask.sum(-1)),
        )
        molformer = F.dropout(
            model.mlp_d1(molformer), 0.1, training=self.training
        )

        # Keep the original view/pooling order byte-for-byte equivalent to
        # SmrtNet.forward; this is deliberately not a transpose operation.
        molformer = molformer.view(
            molformer.shape[0], molformer.shape[2], molformer.shape[1]
        )
        molformer = F.adaptive_max_pool1d(molformer, 128)
        molformer = molformer.reshape(molformer.shape[0], -1)
        molformer = F.dropout(
            model.mlp_d2(molformer), 0.1, training=self.training
        )

        return CompoundEncoderOutput(
            molformer=model.LN2(molformer),
            graph=model.LN4(graph_features),
        )

    def forward(
        self,
        graph: Any,
        compound_input_ids: Tensor,
        compound_attention_mask: Tensor,
        rna_local: Tensor,
        rna_input_ids: Tensor,
        rna_attention_mask: Tensor,
    ) -> Dict[str, Tensor]:
        """Return all four vectors and the two unprojected concatenations."""
        compound = self.encode_compound(
            graph, compound_input_ids, compound_attention_mask
        )
        rna = self.encode_rna(
            rna_local, rna_input_ids, rna_attention_mask
        )
        return {
            "Er": rna.Er,
            "Es": rna.Es,
            "Em": compound.Em,
            "Et": compound.Et,
            "rna_concatenated": rna.concatenated,
            "compound_concatenated": compound.concatenated,
        }
