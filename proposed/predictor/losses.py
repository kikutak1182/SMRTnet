"""Ranking losses with explicit masks; unknown pairs never become negatives."""

import torch
from torch import Tensor
import torch.nn.functional as F


def masked_per_positive_info_nce(logits: Tensor, positive_mask: Tensor,
                                 negative_mask: Tensor) -> Tensor:
    """Average each positive's competition with original label-0 examples.

    For compound q, positive p and original label-0 set N(q):
      L(q,p) = log(1 + sum_n exp(score(q,n) - score(q,p))).
    Average positives within q, then average eligible compounds. Other positives
    do not compete in the denominator. These label-0 examples may be synthetic;
    this experiment keeps their original weight of one for the controlled test.
    Logits already include the learned temperature.
    """
    if logits.ndim != 2 or not logits.is_floating_point():
        raise ValueError("logits must be a floating-point two-dimensional matrix")
    if positive_mask.shape != logits.shape or negative_mask.shape != logits.shape:
        raise ValueError("positive/negative masks must match logits shape")
    if positive_mask.dtype != torch.bool or negative_mask.dtype != torch.bool:
        raise TypeError("positive/negative masks must have dtype torch.bool")
    if bool((positive_mask & negative_mask).any().item()):
        raise ValueError("A relationship cannot be both positive and negative")
    eligible = positive_mask.any(dim=1) & negative_mask.any(dim=1)
    if not bool(eligible.any().item()):
        raise ValueError("No compound row has both a positive and an original label-0 example")
    selected = logits[eligible]
    positives = positive_mask[eligible]
    negatives = negative_mask[eligible]
    negative_mass = torch.logsumexp(selected.masked_fill(~negatives, -torch.inf), dim=1)
    # Mask unused scores before arithmetic too, so unknown NaNs/large values
    # cannot affect the loss or gradients for labelled pairs.
    terms = F.softplus(negative_mass[:, None] - selected.masked_fill(~positives, 0))
    per_compound = terms.masked_fill(~positives, 0).sum(dim=1) / positives.sum(dim=1)
    return per_compound.mean()
