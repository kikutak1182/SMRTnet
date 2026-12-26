"""One-side-held-out retrieval with cross-fitted neighborhood statistics.

Rows always refer to the held-out modality and columns to the shared catalogue.
Only positives from reference rows enter the features of a query.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse
from sklearn.ensemble import HistGradientBoostingClassifier


def cosine_views(features):
    """Precompute the small, fixed 31 nt catalogue, one view at a time."""
    result = {}
    for name, x in features.items():
        matrix = np.empty((x.shape[0], x.shape[0]), np.float32)
        for start in range(0, len(matrix), 512):
            block = x[start:start+512]
            matrix[start:start+block.shape[0]] = (block @ x.T).toarray()
        result[name] = np.clip(matrix, 0, 1, out=matrix)
    return result


def neighbors(kernel, k=32):
    """Off-diagonal, directed sparse graph. Use stable ties in catalogue order."""
    n = len(kernel)
    if n < 2 or kernel.shape != (n, n) or k < 1:
        raise ValueError("Expected a square kernel with at least two items and k >= 1")
    k = min(k, n-1)
    ids = np.empty((n, k), dtype=int)
    for start in range(0, n, 256):
        block = -kernel[start:start+256]
        block[np.arange(len(block)), start+np.arange(len(block))] = np.inf
        ids[start:start+len(block)] = np.argsort(block, kind="stable")[:, :k]
    values = np.take_along_axis(kernel, ids, axis=1) ** 4
    return sparse.csr_matrix((values.ravel(), ids.ravel(), np.arange(n+1)*k), shape=(n, n))


def inner_splits(groups, seed, parts=5):
    """Hold out all variants together inside the training fold."""
    unique = np.unique(groups)
    if len(unique) < parts:
        raise ValueError("Not enough training groups for cross-fitting")
    for subset in np.array_split(np.random.default_rng(seed).permutation(unique), parts):
        query = np.isin(groups, subset)
        yield np.flatnonzero(~query), np.flatnonzero(query)


def _best(sim, source, target, n):
    """Maximum similarity to a positive reference row per candidate, zero if absent."""
    unique, first = np.unique(target, return_index=True)
    best = np.zeros((len(sim), n), np.float32)
    best[:, unique] = np.maximum.reduceat(sim[:, source], first, axis=1)
    return best


def _ratio(x, total):
    return x / np.maximum(total, 1e-12)


def neighborhood_features(views, graphs, positive):
    """Return pair statistics and direct kernel-voting scores without a fitted model.

    views[name] is query x reference, positive is reference x catalogue.
    graphs[name] connects related catalogue candidates and excludes the diagonal.
    """
    if not positive.any() or any(v.shape[1] != len(positive) for v in views.values()):
        raise ValueError("Missing positives or invalid reference axis")
    target, source = np.nonzero(positive.T)
    n = positive.shape[1]
    positive_counts = positive.sum(0, dtype=np.float32)
    degree = positive.sum(1, dtype=np.float32).clip(min=1)
    edges = sparse.csr_matrix(positive.T, dtype=np.float32)
    columns = {"frequency": positive_counts, "discount": edges @ (1 / degree)}
    scores = {}
    kernels = dict(views, mean=sum(views.values()) / len(views))
    for name, sim in kernels.items():
        best = _best(sim, source, target, n)
        vote = (edges @ (sim ** 4).T).T
        columns.update({
            name+"_max": best, name+"_vote": vote,
            name+"_relative": _ratio(best, sim.max(1, keepdims=True)),
            name+"_share": _ratio(vote, vote.sum(1, keepdims=True)),
        })
        # Direct kernel vote, frequency breaks ties for candidates with zero mass.
        scores[name] = vote + 1e-10 * positive_counts
    sim = kernels["mean"]
    for p in (1, 8):
        weights = sim ** p
        columns[f"weighted{p}"] = (edges @ (weights / degree).T).T
        columns[f"fraction{p}"] = _ratio((edges @ weights.T).T, weights.sum(1, keepdims=True))
    # Relative similarity rank downweights queries with many weak neighbors.
    order = np.argsort(-sim, kind="stable")
    rank = np.empty_like(sim)
    np.put_along_axis(rank, order, 1 / np.arange(1, sim.shape[1]+1), axis=1)
    columns["nearest_rank"] = _best(rank * (sim > 0), source, target, n)
    columns["top_support"] = (edges @ ((rank >= .1) * sim).T).T
    columns["best_neighbor"] = sim.max(1, keepdims=True)
    columns["density"] = sim.mean(1, keepdims=True)
    columns["query_degree"] = _ratio((sim ** 4) @ degree, (sim ** 4).sum(1))[:, None]
    for name, g in graphs.items():
        name = "graph_" + name
        mass = np.asarray(g.sum(1)).ravel()
        columns[name+"_mass"] = mass
        columns[name+"_support"] = g @ positive_counts
        for key in ("mean_max", "mean_vote", "weighted8", "fraction1", "nearest_rank"):
            smooth = (g @ columns[key].T).T
            columns[f"{name}_{key}"] = smooth
            if key == "mean_max":
                columns[name+"_average"] = _ratio(smooth, mass)
    return columns, scores


def _matrix(columns, shape, mask=None):
    def select(x):
        v = np.broadcast_to(x, shape)
        return v.ravel() if mask is None else v[mask]
    return np.column_stack([select(x) for x in columns.values()]).astype(np.float32, copy=False)


def _extra_features(views, graphs, positive, columns, scores):
    """Add alignment, concentration and co-occurrence evidence for a second learner."""
    target, source = np.nonzero(positive.T)
    n = positive.shape[1]
    edges = sparse.csr_matrix(positive.T, dtype=np.float32)
    degree = positive.sum(1, dtype=np.float32).clip(min=1)
    counts = columns["frequency"]
    extra = {}
    for name, sim in views.items():
        mass = (edges @ (sim ** 4).T).T
        best = _best(sim, source, target, n)
        extra[name+"_max"] = best
        extra[name+"_vote"] = mass
        extra[name+"_gap"] = best - sim.max(axis=1, keepdims=True)
        extra[name+"_share"] = _ratio(mass, mass.sum(axis=1, keepdims=True))
        scores[name] = mass + 1e-10 * counts
    for name, graph in graphs.items():
        extra[name+"_density"] = np.asarray(graph.sum(axis=1)).ravel()
        extra[name+"_support"] = graph @ counts
        for key in ("mean_vote", "mean_max", "nearest_rank"):
            extra[name+"_"+key] = (graph @ columns[key].T).T

    # How much of a vote is explained by one neighbor? How much is typical
    # for a candidate of this degree?
    for key in scores:
        vote = extra.get(key+"_vote", columns.get(key+"_vote"))
        best = extra.get(key+"_max", columns.get(key+"_max"))
        extra[key+"_concentration"] = _ratio(best**4, vote)
        extra[key+"_per_edge"] = _ratio(vote, counts)
    # Two more steps through the positive graph, excluding the self loop.
    # Use sparse factors because a dense candidate x candidate matrix can be large.
    transfer = edges.multiply(1/degree).tocsr()
    for key in ("mean_vote", "weighted8"):
        initial = _ratio(columns[key], counts)
        propagated = (transfer @ (edges.T @ initial.T)).T
        extra[key+"_cooccurrence"] = np.maximum(propagated - initial*columns["discount"], 0)
    return {"extra_" + k: v for k, v in extra.items()}


def _check_ids(ids, kernels):
    a = np.asarray(ids)
    if (a.ndim != 1 or a.size == 0 or a.dtype.kind not in "iu" or a.min() < 0
            or np.unique(a).size != a.size or not kernels
            or any(k.ndim != 2 or k.shape[0] != k.shape[1] or k.shape[0] <= a.max()
                   for k in kernels.values())):
        raise ValueError("Expected unique, nonempty, in-range IDs and square kernels")
    return a


def _features(kernels, graphs, query, reference, positive, alignment):
    def lookup(tables):
        return {k: v[np.ix_(query, reference)] for k, v in tables.items()}
    columns, scores = neighborhood_features(lookup(kernels), graphs, positive)
    extra_kernels, extra_graphs = alignment
    columns.update(_extra_features(lookup(extra_kernels), extra_graphs, positive, columns, scores))
    return columns, scores


def _variants(fields):
    # All three models use exactly the same held-out pairs and random contrasts.
    return {
        "one_side": [i for i, k in enumerate(fields) if not k.startswith(("graph_", "extra_"))],
        "boost": [i for i, k in enumerate(fields) if not k.startswith("extra_")],
        "extended": list(range(len(fields))),
    }


def fit_ranker(kernels, graphs, reference, positive, groups, seed, alignment=None):
    """Cross-fit within train. Subsample non-positives uniformly for efficiency."""
    reference = _check_ids(reference, kernels)
    if len(positive) != len(reference) or len(groups) != len(reference) or positive.dtype != bool:
        raise ValueError("Reference IDs, group membership and boolean positive rows must align")
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    for keep, held in inner_splits(groups, seed):
        columns, _ = _features(kernels, graphs, reference[held], reference[keep],
                               positive[keep], alignment or ({}, {}))
        labels = positive[held]
        mask = labels | (rng.random(labels.shape) < .08)
        xs.append(_matrix(columns, labels.shape, mask))
        ys.append(labels[mask])
    x, y = np.concatenate(xs), np.concatenate(ys)
    models = {}
    for variant, ids in _variants(columns).items():
        models[variant] = HistGradientBoostingClassifier(
            max_iter=100, max_leaf_nodes=15, min_samples_leaf=35, learning_rate=.08,
            l2_regularization=2, early_stopping=False, random_state=seed,
        ).fit(x[:, ids], y)
    return models, tuple(columns)


def predict(kernels, graphs, reference, query, positive, fitted, block_size=384, alignment=None):
    """Predict uncalibrated ranking scores without access to any query labels."""
    reference = _check_ids(reference, kernels)
    query = _check_ids(query, kernels)
    if np.intersect1d(reference, query).size:
        raise ValueError("Reference overlaps held-out rows")
    if not fitted or block_size < 1 or len(positive) != len(reference):
        raise ValueError("Missing ranker or invalid block / reference size")
    blocks = []
    for start in range(0, len(query), block_size):
        ids = query[start:start+block_size]
        columns, scores = _features(kernels, graphs, ids, reference, positive,
                                    alignment or ({}, {}))
        shape = (len(ids), positive.shape[1])
        scores["frequency"] = np.broadcast_to(columns["frequency"], shape)
        scores["discounted"] = columns["weighted8"]
        x = _matrix(columns, shape)
        for _, fields in fitted:
            if tuple(columns) != fields:
                raise ValueError("Inconsistent feature order")
        for variant, selected in _variants(columns).items():
            xs = x[:, selected]
            logits = [models[variant].decision_function(xs) for models, _ in fitted]
            scores[variant] = np.mean(logits, axis=0).reshape(shape)
        blocks.append(scores)
    return {name: np.concatenate([s[name] for s in blocks]) for name in blocks[0]}
