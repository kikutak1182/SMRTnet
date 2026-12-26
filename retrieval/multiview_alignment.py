"""Shift-aware similarity matrices for pairs of cropped 31 nt RNA windows."""
from __future__ import annotations

import numpy as np
from scipy import sparse


def _symmetric_fraction(scores, denominator):
    # Positive and negative offsets are the two possible orders of a pair.
    result = np.maximum(scores, scores.T).astype(np.float32)
    result /= denominator
    return result


def _overlap(strings):
    """Longest exact suffix-to-prefix overlap in either direction, divided by 31."""
    lengths = np.zeros((len(strings), len(strings)), dtype=np.uint8)
    for k in range(1, 32):
        prefixes, suffixes = {}, {}
        for i, row in enumerate(strings):
            prefixes.setdefault(row[:k], []).append(i)
            suffixes.setdefault(row[-k:], []).append(i)
        # Longer overlaps overwrite shorter matches, including repeated words.
        for word in prefixes.keys() & suffixes.keys():
            lengths[np.ix_(suffixes[word], prefixes[word])] = k
    return _symmetric_fraction(lengths, 31)


def _shift_match(bases):
    """Best offset by aligned 5-mer matches, allowing one position of slack.

    Each word scores one for an exact match at the chosen offset or one half
    for a match displaced by one nucleotide. Take the maximum over offsets
    and both orders, always dividing by the full number of words. This is
    a local tolerance to small indels, not a global edit-distance alignment.
    """
    n = len(bases)
    starts, vocab = 27, 4 ** 5
    columns = np.zeros((n, starts), np.int32)
    for j in range(5):
        columns *= 4
        columns += bases[:, j:j + starts]
    columns += np.arange(starts) * vocab
    x = sparse.csr_matrix((np.ones(columns.size, np.uint8), columns.ravel(),
                           np.arange(n + 1) * starts), shape=(n, starts * vocab))
    # Integer half-points. Max pooling prevents double credit for repeats.
    empty = sparse.csr_matrix((n, vocab), dtype=np.uint8)
    left = sparse.hstack((x[:, vocab:], empty), format="csr")
    right = sparse.hstack((empty, x[:, :-vocab]), format="csr")
    pooled = (x * 2).maximum(left).maximum(right)
    best = np.zeros((n, n), dtype=np.uint8)
    for offset in range(starts):
        scores = x[:, offset * vocab:] @ pooled[:, :(starts - offset) * vocab].T
        np.maximum(best, scores.toarray(), out=best)
    return _symmetric_fraction(best, 2 * starts)


def alignment_kernels(rnas) -> dict[str, np.ndarray]:
    """Return symmetric float32 scores in [0, 1] without fitting any labels."""
    rnas = list(rnas)
    if not rnas or any(len(seq) != 31 or len(db) != 31 for seq, db in rnas):
        raise ValueError("Expected non-empty input with 31 nt and 31 structure symbols per row")
    try:
        bases = np.array([list(map("AUCG".index, seq)) for seq, _ in rnas], dtype=np.uint8)
        dots = np.array([list(map(".()".index, db)) for _, db in rnas], dtype=np.uint8)
    except ValueError as exc:
        raise ValueError("RNA must use only AUCG and dot-bracket symbols .()") from exc
    return {
        "seq_overlap": _overlap([seq for seq, _ in rnas]),
        "joint_overlap": _overlap([row.tobytes() for row in 3 * bases + dots]),
        "shift_match": _shift_match(bases),
    }
