"""Differentiable released branch endings over frozen upstream inputs.

The cache is BEFORE mlp_l4/fct/mlp_d2/transform, so their original weights
and LN1--4 can genuinely be fine-tuned, unlike a post-encoder adapter.
Upstream computation follows the singleton, fixed-random-map runtime.
"""

import copy

import numpy as np
import torch
from torch import nn

from retrieval.cv1_baseline import CachedProjectionModel, LOSSES
from retrieval.train import first_unique

BRANCHES = {"rna": (("mlp_l4", "LN1"), ("fct", "LN3")),
            "compound": (("mlp_d2", "LN2"), ("transform", "LN4"))}
CHECKPOINT_FORMAT = "smrtnet_terminal_biencoder_v1"


class TerminalEncoder(nn.Module):
    def __init__(self, modality, layers):
        super().__init__()
        self.modality = modality
        self.layers = nn.ModuleDict(layers)
        self.widths = [self.layers[linear].in_features for linear, _ in BRANCHES[modality]]

    @classmethod
    def from_backbone(cls, backbone, modality):
        return cls(modality, {name: copy.deepcopy(getattr(backbone, name))
                             for pair in BRANCHES[modality] for name in pair})

    def specification(self):
        specs = []
        for linear_name, norm_name in BRANCHES[self.modality]:
            linear, norm = self.layers[linear_name], self.layers[norm_name]
            specs.append(dict(linear=linear_name, norm=norm_name, input_dim=linear.in_features,
                              output_dim=linear.out_features, bias=linear.bias is not None,
                              norm_shape=list(norm.normalized_shape), norm_eps=norm.eps))
        return {"modality": self.modality, "branches": specs}

    @classmethod
    def from_specification(cls, spec):
        modality = spec["modality"]
        if [(branch["linear"], branch["norm"]) for branch in spec["branches"]] != list(BRANCHES[modality]):
            raise ValueError("Terminal branch names/order do not match the released encoder")
        layers = {}
        for branch in spec["branches"]:
            layers[branch["linear"]] = nn.Linear(branch["input_dim"], branch["output_dim"], bias=branch["bias"])
            layers[branch["norm"]] = nn.LayerNorm(branch["norm_shape"], eps=branch["norm_eps"])
        return cls(modality, layers)

    def forward(self, inputs):
        if inputs.ndim != 2 or inputs.shape[1] != sum(self.widths):
            raise ValueError(f"Expected aligned {self.modality} inputs with width {sum(self.widths)}")
        outputs = [self.layers[norm](self.layers[linear](features))
                   for features, (linear, norm) in zip(inputs.split(self.widths, dim=1), BRANCHES[self.modality])]
        return torch.cat(outputs, dim=1)

    def install_on(self, backbone):
        """Apply learned endings to an in-memory runtime, never to files."""
        for name, module in self.layers.items():
            getattr(backbone, name).load_state_dict(module.state_dict(), strict=True)


class TerminalBiEncoder(CachedProjectionModel):
    def __init__(self, rna_terminal, compound_terminal, rna_head, compound_head, temperature):
        super().__init__(rna_head, compound_head, temperature)
        self.rna_terminal = rna_terminal
        self.compound_terminal = compound_terminal

    def rna_pipeline(self):
        return nn.Sequential(self.rna_terminal, self.rna_projection)

    def compound_pipeline(self):
        return nn.Sequential(self.compound_terminal, self.compound_projection)


def capture_terminal_inputs(backbone, modality, encode, items, batch_size=32):
    """Observe actual runtime inputs; remove hooks on success and failure."""
    chunks = [[], []]
    hooks = []
    try:
        for index, (name, _) in enumerate(BRANCHES[modality]):
            def capture(_module, args, branch=index):
                inputs = args[0]
                if inputs.ndim != 2 or inputs.shape[0] != 1:
                    raise ValueError("Upstream feature extraction must use singleton inference")
                chunks[branch].append(inputs.detach().float().cpu().numpy().copy())
            hooks.append(getattr(backbone, name).register_forward_pre_hook(capture))
        for start in range(0, len(items), batch_size):
            encode(items[start:start + batch_size])
            if start == 0 or (start // batch_size + 1) % 16 == 0 or start + batch_size >= len(items):
                print(f"{modality} upstream inputs: {min(start + batch_size, len(items))}/{len(items)}", flush=True)
    finally:
        for hook in hooks:
            hook.remove()
    if any(len(branch) != len(items) for branch in chunks):
        raise ValueError("Upstream inputs do not align with the input catalog")
    features = np.concatenate([np.concatenate(branch, axis=0) for branch in chunks], axis=1)
    if not np.isfinite(features).all():
        raise ValueError("Nonfinite upstream features")
    return features


def terminal_loss_step(model, train, indices, rna_inputs, compound_inputs,
                       compound_positions, interaction_index, loss_name="positive_mass"):
    rows = train.iloc[indices]
    device = rna_inputs.device
    rna_ids = torch.tensor(rows.RNAID.to_numpy(), dtype=torch.long)
    compound_ids = torch.tensor(rows.CompoundID.to_numpy(), dtype=torch.long)
    positions = compound_positions[compound_ids.to(device)]
    if bool((positions < 0).any().item()):
        raise ValueError("Sampled a compound outside the upstream input cache")
    compound_ids, compound = first_unique(compound_ids, model.compound_projection(
        model.compound_terminal(compound_inputs[positions])))
    rna_ids, rna = first_unique(rna_ids, model.rna_projection(
        model.rna_terminal(rna_inputs[rna_ids.to(device)])))
    positives = interaction_index.positive_mask(compound_ids, rna_ids, device=device)
    negatives = interaction_index.negative_mask(compound_ids, rna_ids, device=device)
    return LOSSES[loss_name](model.scores(compound, rna), positives, negatives)


def load_terminal_checkpoint(path, device="cpu"):
    from rna_model_runtime.runtime import _ProjectionHead
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("checkpoint_format") != CHECKPOINT_FORMAT:
        raise ValueError("Not a complete terminal-encoder checkpoint; projection-only weights are insufficient")
    specs = payload["terminal_specifications"]
    model = TerminalBiEncoder(TerminalEncoder.from_specification(specs["rna"]),
        TerminalEncoder.from_specification(specs["compound"]),
        _ProjectionHead(256, payload["projection_hidden_dim"], payload["projection_dim"]),
        _ProjectionHead(256, payload["projection_hidden_dim"], payload["projection_dim"]), .07)
    for name in ("rna_terminal", "compound_terminal", "rna_projection", "compound_projection"):
        getattr(model, name).load_state_dict(payload[name], strict=True)
    with torch.no_grad():
        model.logit_scale.copy_(payload["logit_scale"])
    return model.to(device).eval(), payload
