"""Batch the released, fold-specific SMRTnet pre-fusion features for new inputs."""
from collections import defaultdict
from copy import copy

import numpy as np
import torch

from retrieval.retrieval_validation_audit import LOCAL, read_json, sha


def load(fold, device="cuda:0"):
    """Load the checked backbone with frozen MoLFormer random maps and identity heads."""
    from retrieval.local_inference import LocalRetrievalModel

    if fold not in range(1, 6):
        raise ValueError("Expected public fold 1–5")
    path = LOCAL / f"fold{fold}/C_seed42/best.pt"
    info = read_json(path.with_name("completed.json"))
    if info["identity"]["fold"] != fold or sha(path) != info["checkpoint_sha256"]:
        raise ValueError(f"Unexpected RiboGraph checkpoint for fold {fold}")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return LocalRetrievalModel(path, device=device).backend


def _output(tensor, count):
    x = tensor.float().cpu().numpy()
    if x.shape != (count, 256) or not np.isfinite(x).all():
        raise ValueError("Invalid SMRTnet feature batch")
    return x


@torch.inference_mode()
def rna(backend, pairs, batch_size=128):
    """Return 256 unnormalized features per (31-nt sequence, structure) pair."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")

    # Only adapt input collation. The verified runtime computes both branches
    # and the feature concatenation, using the same weights as for singletons.
    def collate(sequences, structures):
        inputs = (backend._rna_inputs(s, d) for s, d in zip(sequences, structures))
        return tuple(torch.cat(column) for column in zip(*inputs))

    model = copy(backend)
    model._rna_inputs = collate
    result = np.empty((len(pairs), 256), dtype=np.float32)
    for start in range(0, len(pairs), batch_size):
        batch = pairs[start:start + batch_size]
        result[start:start + len(batch)] = _output(model._encode_rna_one(*zip(*batch)), len(batch))
    return result


@torch.inference_mode()
def compound(backend, smiles, batch_size=64):
    """Group by exact token count, then restore the original SMILES row order.

    Padding changes the runtime's reshape and adaptive max pooling even when
    attention is masked. Each DGL component graph retains its own readout.
    """
    import dgl

    if batch_size < 1:
        raise ValueError("batch_size must be positive")

    def collate(batch):
        graphs, tokens, masks = zip(*(inputs for _, inputs in batch))
        return dgl.batch(graphs), torch.cat(tokens), torch.cat(masks)

    model = copy(backend)
    model._compound_inputs = collate
    result = np.empty((len(smiles), 256), dtype=np.float32)

    def flush(batch):
        ids = [i for i, _ in batch]
        result[ids] = _output(model._encode_compound_one(batch), len(ids))
        batch.clear()

    buckets = defaultdict(list)
    for i, smi in enumerate(smiles):
        inputs = backend._compound_inputs(smi)
        batch = buckets[inputs[1].shape[1]]
        batch.append((i, inputs))
        if len(batch) == batch_size:
            flush(batch)
    for batch in buckets.values():
        if batch:
            flush(batch)
    return result
