"""Cold RNA stress test with no exact 20-mer shared across split boundaries."""
from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components


K = 20
SEED = 20261216


def _components(rnas):
    """Link each occurrence to its word's first window, including shifted matches."""
    first = {}
    sources, targets = [], []
    for i, (seq, _) in enumerate(rnas):
        if len(seq) < K or set(seq) - set("AUCG"):
            raise ValueError(f"Expected at least {K} bases from AUCG per RNA sequence")
        for pos in range(len(seq) - K + 1):
            j = first.setdefault(seq[pos:pos + K], i)
            if i != j:
                sources.append(i)
                targets.append(j)
    edges = csr_matrix((np.ones(len(sources), bool), (sources, targets)),
                       shape=(len(rnas), len(rnas)))
    count, membership = connected_components(edges, directed=False)
    groups = [[] for _ in range(count)]
    for i, group in enumerate(membership):
        groups[group].append(i)
    return groups


def _balanced(groups, n_bins, rng):
    """Place whole components largest first, breaking equal-size ties at random."""
    bins = [[] for _ in range(n_bins)]
    sizes = [0] * n_bins
    order = rng.permutation(len(groups))
    for i in sorted(order, key=lambda i: -len(groups[i])):
        j = min(range(n_bins), key=sizes.__getitem__)
        bins[j].append(groups[i])
        sizes[j] += len(groups[i])
    return bins


def grouped_splits(rnas) -> dict[int, dict[str, list[int]]]:
    """Group by exact shared 20-mers and their transitive closure, ignoring labels.

    Each component belongs to one of five test folds. In each fold, hold out
    one of eight balanced bins of the remaining components for validation.
    """
    groups = _components(list(rnas))
    if len(groups) < 5:
        raise ValueError("Need at least five distinct RNA components for five test folds")
    tests = _balanced(groups, 5, np.random.default_rng(SEED))
    folds = {}
    for fold, test in enumerate(tests, 1):
        rest = [g for i, part in enumerate(tests, 1) if i != fold for g in part]
        rng = np.random.default_rng([SEED, fold])
        bins = _balanced(rest, min(8, len(rest)), rng)
        valid = bins.pop(rng.integers(len(bins)))
        folds[fold] = {
            "train": sorted(i for part in bins for g in part for i in g),
            "validation": sorted(i for g in valid for i in g),
            "test": sorted(i for g in test for i in g),
        }
    return folds
