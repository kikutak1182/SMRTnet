"""Label-independent sparse RNA features for the 31 nt retrieval catalogue."""
from __future__ import annotations

import numpy as np
from scipy import sparse


def _words(symbols, alphabet_size, k, *, positional=False, centered=False):
    """Exact base-N word codes with optional position and central weighting."""
    n, width = symbols.shape
    starts = width - k + 1
    codes = np.zeros((n, starts), dtype=np.int32)
    for i in range(k):
        codes *= alphabet_size
        codes += symbols[:, i:i + starts]

    vocab = alphabet_size ** k
    if positional:
        codes += vocab * np.arange(starts, dtype=np.int32)
        vocab *= starts

    weights = np.ones(starts)
    if centered:
        # Distance of the word midpoint from the window centre, in nt.
        distance = np.arange(starts) - (starts - 1) / 2
        weights = np.exp(-0.5 * (distance / 4.0) ** 2)
    values = np.tile(weights / weights.sum(), n)
    indptr = np.arange(n + 1, dtype=np.int32) * starts
    block = sparse.csr_matrix((values, codes.ravel(), indptr), shape=(n, vocab))
    block.sum_duplicates()
    # Square roots of relative counts have unit L2 norm, including for repeats.
    np.sqrt(block.data, out=block.data)
    return block.astype(np.float32)


def _view(symbols, alphabet_size, sizes, **kwargs):
    blocks = [_words(symbols, alphabet_size, k, **kwargs) for k in sizes]
    result = sparse.hstack(blocks, format="csr")
    result.data *= 1 / np.sqrt(len(blocks))
    return result


def rna_features(rnas) -> dict[str, sparse.csr_matrix]:
    """Return six nonnegative unit-norm views, preserving input row order.

    The fixed vocabularies are independent of the data split. Parentheses are
    directional symbols even if the paired base lies outside the 31 nt window.
    Joint words encode the aligned base and structure at *each* nucleotide.
    """
    rnas = list(rnas)
    if not rnas or any(len(seq) != 31 or len(db) != 31 for seq, db in rnas):
        raise ValueError("Expected non-empty input with 31 nt and 31 structure symbols per row")
    try:
        bases = np.array([list(map("AUCG".index, seq)) for seq, _ in rnas], dtype=np.int32)
        dots = np.array([list(map(".()".index, db)) for _, db in rnas], dtype=np.int32)
    except ValueError as exc:
        raise ValueError("RNA must use only AUCG and dot-bracket symbols .()") from exc
    joint = 3 * bases + dots
    return {
        "seq_pos": _view(bases, 4, (1, 2), positional=True),
        "seq_kmer": _view(bases, 4, (5, 8)),
        "struct_kmer": _view(dots, 3, (5, 9)),
        "joint_kmer": _view(joint, 12, (3, 5)),
        "joint_pos": _view(joint, 12, (1, 2), positional=True),
        "center": _view(joint, 12, (2, 4), centered=True),
    }
