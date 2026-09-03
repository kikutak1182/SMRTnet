"""Provisional SMRTnet bi-encoder for compound-to-RNA retrieval.

This module adds only the architecture needed after the four released SMRTnet
representations have been extracted. It intentionally contains no training
loss, sampler, or dataset-splitting policy yet.
"""

from __future__ import annotations

import math
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Union

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from retrieval.encoders import SMRTnetEncoders


PathLike = Union[str, Path]


@dataclass(frozen=True)
class BiEncoderOutput:
    """Embeddings and provisional similarity scores returned by the model.

    ``similarity_matrix[i, j]`` scores compound ``i`` against RNA ``j``.
    ``paired_logits`` and ``paired_probabilities`` are present only when the
    compound and RNA batch sizes match. The probabilities are not calibrated
    binding probabilities until the projection heads have been trained.
    """

    rna_embedding: Tensor
    compound_embedding: Tensor
    similarity_matrix: Tensor
    paired_logits: Optional[Tensor]
    paired_probabilities: Optional[Tensor]


class ProjectionHead(nn.Module):
    """Map a concatenated SMRTnet representation to retrieval space."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if input_dim <= 0 or hidden_dim <= 0 or output_dim <= 0:
            raise ValueError("Projection dimensions must be positive")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

        self.input_dim = input_dim
        self.output_dim = output_dim
        self.layers = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
            nn.LayerNorm(output_dim),
        )

    def forward(self, features: Tensor) -> Tensor:
        if features.ndim != 2 or features.shape[-1] != self.input_dim:
            raise ValueError(
                "Projection input must have shape [batch, "
                f"{self.input_dim}], got {tuple(features.shape)}"
            )
        projected = self.layers(features)
        return F.normalize(projected, p=2, dim=-1, eps=1e-12)


class SMRTnetBiEncoder(nn.Module):
    """Independent RNA/compound encoders with trainable projection heads.

    The default setup freezes all released SMRTnet parameters and trains only
    the two new projection heads and the similarity temperature. Calling
    ``train()`` keeps the frozen encoders in eval mode, which prevents their
    dropout and batch-normalization statistics from changing.
    """

    def __init__(
        self,
        encoders: SMRTnetEncoders,
        projection_dim: int = 128,
        projection_hidden_dim: int = 256,
        projection_dropout: float = 0.1,
        temperature: float = 0.07,
        freeze_encoders: bool = True,
        max_logit_scale: float = 100.0,
    ) -> None:
        super().__init__()
        if temperature <= 0.0:
            raise ValueError("temperature must be positive")
        if max_logit_scale <= 0.0:
            raise ValueError("max_logit_scale must be positive")

        self.encoders = encoders
        backbone = encoders.backbone
        self.rna_input_dim = (
            backbone.input_dim_rna_lm + backbone.input_dim_target
        )
        self.compound_input_dim = (
            backbone.input_dim_mol_lm + backbone.input_dim_drug
        )
        self.embedding_dim = projection_dim
        self.max_logit_scale = max_logit_scale

        self.rna_projection = ProjectionHead(
            self.rna_input_dim,
            projection_hidden_dim,
            projection_dim,
            projection_dropout,
        )
        self.compound_projection = ProjectionHead(
            self.compound_input_dim,
            projection_hidden_dim,
            projection_dim,
            projection_dropout,
        )

        # As in CLIP-style contrastive models, optimize log(1 / temperature)
        # while clamping its exponent during scoring for numerical stability.
        self.logit_scale = nn.Parameter(
            torch.tensor(math.log(1.0 / temperature), dtype=torch.float32)
        )
        self.encoders_frozen = False
        self.set_encoders_frozen(freeze_encoders)

    @classmethod
    def from_smrtnet_checkpoint(
        cls,
        config_path: PathLike,
        checkpoint_path: PathLike,
        cuda: int = 0,
        projection_dim: int = 128,
        projection_hidden_dim: int = 256,
        projection_dropout: float = 0.1,
        temperature: float = 0.07,
        freeze_encoders: bool = True,
    ) -> "SMRTnetBiEncoder":
        """Load the four CV-checkpoint encoders and add new projections."""
        encoders = SMRTnetEncoders.from_checkpoint(
            config_path=config_path,
            checkpoint_path=checkpoint_path,
            cuda=cuda,
        )
        model = cls(
            encoders=encoders,
            projection_dim=projection_dim,
            projection_hidden_dim=projection_hidden_dim,
            projection_dropout=projection_dropout,
            temperature=temperature,
            freeze_encoders=freeze_encoders,
        )
        return model.to(encoders.device)

    def set_encoders_frozen(self, frozen: bool = True) -> None:
        """Freeze/unfreeze all four SMRTnet encoder branches."""
        self.encoders_frozen = frozen
        self.encoders.requires_grad_(not frozen)
        if frozen:
            self.encoders.eval()
        else:
            self.encoders.train(self.training)

    def train(self, mode: bool = True) -> "SMRTnetBiEncoder":
        """Set mode while preserving eval mode for frozen encoders."""
        super().train(mode)
        if self.encoders_frozen:
            self.encoders.eval()
        return self

    @property
    def scale(self) -> Tensor:
        """Current positive similarity scale, capped for stability."""
        return self.logit_scale.exp().clamp(max=self.max_logit_scale)

    def _encoder_context(self):
        if self.encoders_frozen:
            return torch.no_grad()
        return nullcontext()

    def encode_rna(
        self,
        rna_local: Tensor,
        input_ids: Tensor,
        attention_mask: Tensor,
    ) -> Tensor:
        """Return an L2-normalized RNA embedding ``Zr``."""
        with self._encoder_context():
            components = self.encoders.encode_rna(
                rna_local, input_ids, attention_mask
            )
            features = components.concatenated
        return self.rna_projection(features)

    def encode_compound(
        self,
        graph: Any,
        input_ids: Tensor,
        attention_mask: Tensor,
    ) -> Tensor:
        """Return an L2-normalized compound embedding ``Zc``."""
        with self._encoder_context():
            components = self.encoders.encode_compound(
                graph, input_ids, attention_mask
            )
            features = components.concatenated
        return self.compound_projection(features)

    def similarity(
        self,
        compound_embedding: Tensor,
        rna_embedding: Tensor,
    ) -> Tensor:
        """Return scaled cosine scores for every compound-RNA combination."""
        if compound_embedding.ndim != 2 or rna_embedding.ndim != 2:
            raise ValueError("Embeddings must both have shape [batch, dim]")
        if compound_embedding.shape[1] != rna_embedding.shape[1]:
            raise ValueError("Compound and RNA embedding dimensions differ")
        return self.scale * compound_embedding @ rna_embedding.transpose(0, 1)

    def forward(
        self,
        graph: Any,
        compound_input_ids: Tensor,
        compound_attention_mask: Tensor,
        rna_local: Tensor,
        rna_input_ids: Tensor,
        rna_attention_mask: Tensor,
    ) -> BiEncoderOutput:
        """Encode both modalities and return retrieval/binding scores."""
        compound_embedding = self.encode_compound(
            graph, compound_input_ids, compound_attention_mask
        )
        rna_embedding = self.encode_rna(
            rna_local, rna_input_ids, rna_attention_mask
        )
        similarity_matrix = self.similarity(
            compound_embedding, rna_embedding
        )

        paired_logits = None
        paired_probabilities = None
        if compound_embedding.shape[0] == rna_embedding.shape[0]:
            paired_logits = similarity_matrix.diagonal()
            paired_probabilities = torch.sigmoid(paired_logits)

        return BiEncoderOutput(
            rna_embedding=rna_embedding,
            compound_embedding=compound_embedding,
            similarity_matrix=similarity_matrix,
            paired_logits=paired_logits,
            paired_probabilities=paired_probabilities,
        )
