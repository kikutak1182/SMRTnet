"""Persist and search an exact inner-product index over independent embeddings.

The scores are raw float32 inner products. Feature scaling, normalization and
ensemble weights belong to the encoders. Only candidate vectors and integer IDs
are needed to build the index. A query is a vector from the opposite encoder.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np

try:
    import faiss
except ImportError:
    faiss = None


def _matrix(x):
    a = np.ascontiguousarray(x, dtype=np.float32)
    if a.ndim != 2 or not all(a.shape) or not np.isfinite(a).all():
        raise ValueError("Expected a finite, nonempty embedding matrix")
    return a


def _ids(ids, size):
    a = np.arange(size) if ids is None else np.asarray(ids)
    if (a.shape != (size,) or a.dtype.kind not in "iu" or a.min() < 0
            or int(a.max()) > np.iinfo(np.int64).max or len(np.unique(a)) != size):
        raise ValueError("Expected one unique, non-negative int64 ID per candidate")
    result = a.astype(np.int64, copy=True)
    result.flags.writeable = False
    return result


def _digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


class IPIndex:
    """Exact search with ascending catalogue IDs as the secondary sort key."""

    def __init__(self, vectors, ids=None, backend="auto"):
        x = _matrix(vectors)
        self.size, self.dimension = x.shape
        self.ids = _ids(ids, self.size)
        if backend == "auto":
            backend = "faiss" if faiss is not None else "numpy"
        self.backend = backend
        if backend == "faiss":
            if faiss is None:
                raise ImportError("FAISS is required for backend='faiss'")
            self._index = faiss.IndexFlatIP(self.dimension)
            self._index.add(x)
        elif backend == "numpy":
            self._index = x.copy()
        else:
            raise ValueError("Expected backend 'faiss', 'numpy' or 'auto'")

    def _vectors(self):
        if self.backend == "faiss":
            return self._index.reconstruct_n(0, self.size)
        return self._index

    def search(self, queries, k):
        """Return (scores, catalogue_ids), both shaped [number of queries, k]."""
        q = _matrix(queries)
        if q.shape[1] != self.dimension:
            raise ValueError("Query dimension differs from the candidate dimension")
        if (not isinstance(k, (int, np.integer)) or isinstance(k, bool)
                or not 1 <= k <= self.size):
            raise ValueError("k must be an integer from 1 to the number of candidates")
        k = int(k)
        if self.backend == "numpy":
            scores = q @ self._index.T
            order = np.lexsort((np.broadcast_to(self.ids, scores.shape), -scores))[:, :k]
            return np.take_along_axis(scores, order, 1), self.ids[order]

        # FAISS breaks ties by internal row order. Fetch one extra candidate
        # to catch ties that would otherwise conceal a smaller external ID.
        scores, rows = self._index.search(q, min(k + 1, self.size))
        if (rows < 0).any() or not np.isfinite(scores).all():
            raise ValueError("Invalid FAISS result. Check embedding magnitudes.")
        ids = self.ids[rows]
        order = np.lexsort((ids, -scores))[:, :k]
        top = np.take_along_axis(scores, order, 1)
        found = np.take_along_axis(ids, order, 1)
        if k < self.size:
            for i in np.flatnonzero(scores[:, k - 1] == scores[:, k]):
                values, positions = self._index.search(q[i:i + 1], self.size)
                labels = self.ids[positions[0]]
                keep = np.lexsort((labels, -values[0]))[:k]
                top[i], found[i] = values[0, keep], labels[keep]
        return top, found

    def save(self, directory):
        """Store the native index, external ID map and checksums together."""
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        np.save(path / "ids.npy", self.ids, allow_pickle=False)
        if self.backend == "faiss":
            file = path / "index.faiss"
            faiss.write_index(self._index, str(file))
        else:
            file = path / "index.npy"
            np.save(file, self._index, allow_pickle=False)
        meta = dict(backend=self.backend, dimension=self.dimension, candidates=self.size,
                    ids_sha256=_digest(path / "ids.npy"), index_sha256=_digest(file))
        (path / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")

    @classmethod
    def load(cls, directory):
        """Reload a trusted local index. Checksums detect accidental changes."""
        path = Path(directory)
        meta = json.loads((path / "meta.json").read_text())
        backend = meta["backend"]
        if backend not in ("numpy", "faiss"):
            raise ValueError("Unknown index backend")
        file = path / ("index.faiss" if backend == "faiss" else "index.npy")
        if (_digest(path / "ids.npy") != meta["ids_sha256"]
                or _digest(file) != meta["index_sha256"]):
            raise ValueError("Index or candidate IDs failed checksum verification")
        ids = np.load(path / "ids.npy", allow_pickle=False)
        if backend == "numpy":
            obj = cls(np.load(file, allow_pickle=False), ids, backend)
        else:
            if faiss is None:
                raise ImportError("FAISS is required to load a native FAISS index")
            obj = cls.__new__(cls)
            obj.backend = backend
            obj._index = faiss.read_index(str(file))
            if (not isinstance(obj._index, faiss.IndexFlat)
                    or obj._index.metric_type != faiss.METRIC_INNER_PRODUCT):
                raise ValueError("Expected a flat FAISS inner-product index")
            obj.size, obj.dimension = obj._index.ntotal, obj._index.d
            obj.ids = _ids(ids, obj.size)
        if obj.size != meta["candidates"] or obj.dimension != meta["dimension"]:
            raise ValueError("Index shape differs from the metadata")
        return obj

    def verify(self, queries, k):
        """Check top-k membership, order and scores against direct NumPy dots."""
        q = _matrix(queries)
        scores, found = self.search(q, k)
        by_id = np.argsort(self.ids)
        reference = (q @ self._vectors().T)[:, by_id]
        order = np.argsort(-reference, kind="stable")
        expected = self.ids[by_id[order[:, :k]]]
        matched = sum(np.intersect1d(a, b, assume_unique=True).size
                      for a, b in zip(expected, found))
        actual = np.take_along_axis(reference, np.searchsorted(self.ids[by_id], found), 1)
        ties = 0
        if k < self.size:
            boundary = np.take_along_axis(reference, order[:, k-1:k+1], 1)
            ties = int((boundary[:, 0] == boundary[:, 1]).sum())
        return dict(backend=self.backend, candidates=self.size, dimension=self.dimension,
                    index_type="IndexFlatIP" if self.backend == "faiss" else "numpy",
                    queries=len(q), k=int(k), overlap_at_k=matched/found.size,
                    identical_topk=matched == found.size, identical_order=np.array_equal(expected, found),
                    max_abs_score_error=float(np.abs(scores-actual).max()), cutoff_ties=ties)

    def benchmark(self, queries, k, repeats=10):
        """Warm index timing, including ID mapping and tie handling, excluding encoding and I/O."""
        if repeats < 1:
            raise ValueError("At least one timing repeat is required")
        q = _matrix(queries)

        def measure(batch):
            start = perf_counter_ns()
            self.search(batch, k)
            return (perf_counter_ns()-start) / 1e6

        self.search(q, k)
        self.search(q[:1], k)
        batch = float(np.median([measure(q) for _ in range(repeats)]))
        single = [measure(q[i:i+1]) for i in (j % len(q) for j in range(repeats))]
        native = self.backend == "faiss"
        return dict(repeats=int(repeats), batch_ms=batch,
                    batch_queries_per_second=1000 * len(q) / batch,
                    single_query_ms=float(np.median(single)), single_p95_ms=float(np.percentile(single, 95)),
                    faiss_version=faiss.__version__ if native else None,
                    faiss_threads=faiss.omp_get_max_threads() if native else None)


def index_report(vectors, queries, k, directory, ids=None, backend="auto", repeats=10):
    """Save a candidate index, verify its round trip, then measure search speed."""
    IPIndex(vectors, ids, backend).save(directory)
    index = IPIndex.load(directory)
    np.testing.assert_array_equal(index.ids, _ids(ids, len(vectors)))
    np.testing.assert_array_equal(index._vectors(), _matrix(vectors))
    return {**index.verify(queries, k), **index.benchmark(queries, k, repeats)}
