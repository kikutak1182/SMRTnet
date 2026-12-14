"""Released SMRTnet MDF/decoder over cached pre-fusion branch features."""

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


class SMRTnetFusionHead(nn.Module):
    """Inference-only, unchanged pretrained co-attention and classification layers.

    RNA inputs concatenate LN1(language), LN3(structure); compound inputs
    concatenate LN2(MolFormer), LN4(graph). Do not apply LN1--4 again.
    """

    def __init__(self, backbone):
        super().__init__()
        for index in range(1, 8):
            attention = getattr(backbone, f"attentionBlock{index}")
            # The CPU-portable runtime made these unregistered constants CPU
            # tensors. Register nonpersistent buffers so .to(device) moves
            # them too, without adding checkpoint keys or changing the math.
            if "scale" not in attention._buffers:
                scale = attention.scale
                delattr(attention, "scale")
                attention.register_buffer("scale", scale, persistent=False)
            setattr(self, f"attentionBlock{index}", attention)
        for name in (*[f"LN{index}" for index in range(5, 11)], "BN", "dropout", "fc"):
            setattr(self, name, getattr(backbone, name))
        self.requires_grad_(False)
        self.eval()

    def forward(self, rna_features, compound_features):
        if self.training:
            raise RuntimeError("The released fusion head is inference-only")
        if (rna_features.ndim != 2 or rna_features.shape[1] != 256
                or compound_features.shape != rna_features.shape):
            raise ValueError("Aligned RNA and compound features must both have shape [pairs, 256]")
        v_Pe, v_P = rna_features.split(128, dim=1)
        v_De, v_D = compound_features.split(128, dim=1)
        CAB_g1 = v_Pe + self.attentionBlock1(v_Pe, v_De, v_De)
        CAB_l1 = v_P + self.attentionBlock2(v_P, v_D, v_D)
        CAB_g2 = v_De + self.attentionBlock3(v_De, v_Pe, v_Pe)
        CAB_l2 = v_D + self.attentionBlock4(v_D, v_P, v_P)
        CAB_g1, CAB_g2, CAB_l1, CAB_l2 = (
            self.LN5(CAB_g1), self.LN6(CAB_g2), self.LN7(CAB_l1), self.LN8(CAB_l2)
        )
        v_f1 = torch.cat((CAB_g1, CAB_g2), dim=1)
        v_f2 = torch.cat((CAB_l1, CAB_l2), dim=1)
        v_f1 = v_f1 + self.attentionBlock6(v_f1, v_f1, v_f1)
        v_f2 = v_f2 + self.attentionBlock7(v_f2, v_f2, v_f2)
        v_f = self.BN(torch.cat((self.LN9(v_f1), self.LN10(v_f2)), dim=1))
        v_f = v_f + self.attentionBlock5(v_f, v_f, v_f)
        for index, layer in enumerate(self.fc):
            v_f = layer(v_f) if index == len(self.fc) - 1 else F.relu(self.dropout(layer(v_f)))
        return v_f.reshape(-1)


def score_catalog(head, rna_features, compound_features, batch_size=256):
    """Score all validation query/catalog pairs without using relevance labels."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    device = next(head.parameters()).device
    rnas = torch.as_tensor(rna_features, dtype=torch.float32, device=device)
    compounds = torch.as_tensor(compound_features, dtype=torch.float32, device=device)
    scores = np.empty((len(compounds), len(rnas)), dtype=np.float32)
    with torch.inference_mode():
        for query, compound in enumerate(compounds):
            for start in range(0, len(rnas), batch_size):
                chunk = rnas[start:start + batch_size]
                values = head(chunk, compound[None, :].expand(len(chunk), -1))
                scores[query, start:start + len(chunk)] = values.cpu().numpy()
            if query == 0 or (query + 1) % 10 == 0 or query + 1 == len(compounds):
                print(f"SMRTnet classifier: {query + 1}/{len(compounds)} queries x {len(rnas)} RNAs", flush=True)
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite classifier logits")
    return scores


def rerank_candidates(candidate_indices, classifier_scores):
    """Reorder the same candidates; equal logits preserve the first-stage rank."""
    candidates = np.asarray(candidate_indices)
    scores = np.asarray(classifier_scores)
    if candidates.ndim != 2 or scores.ndim != 2 or candidates.shape[0] != scores.shape[0]:
        raise ValueError("Candidate and classifier query dimensions must match")
    if not np.issubdtype(candidates.dtype, np.integer):
        raise TypeError("Candidate indices must be integers")
    if candidates.size == 0 or candidates.min() < 0 or candidates.max() >= scores.shape[1]:
        raise ValueError("Candidate index is outside the classifier catalog")
    if not np.isfinite(scores).all():
        raise ValueError("Classifier scores must be finite")
    result = np.empty_like(candidates)
    for query, indices in enumerate(candidates):
        if len(set(indices.tolist())) != len(indices):
            raise ValueError("Duplicate candidate indices")
        order = np.lexsort((np.arange(len(indices)), -scores[query, indices]))
        result[query] = indices[order]
    return result
