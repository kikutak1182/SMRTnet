"""CPU search for frozen, 256-D RiboPrint embeddings. See results/riboprint_prefilter."""
import ctypes as ct
from pathlib import Path

import numpy as np

D = 256
DEFAULT_LIB = Path(__file__).resolve().parents[2] / "runs/riboprint_prefilter/scan.so"


def _matrix(x, copy=False):
    a = np.asarray(x, dtype=np.float32, order="C")
    if a.ndim != 2 or not 0 < len(a) <= 100_000_000 or a.shape[1] != D:
        raise ValueError("Expected N x 256 embeddings")
    # Guard and projection roundoff allowance are for normalized embeddings only.
    for i in range(0, len(a), 8192):
        block = a[i:i+8192]
        if not np.isfinite(block).all() or np.max(norm2(block)) > 1.01**2:
            raise ValueError("Expected finite embeddings with L2 norm <= 1.01")
    return a.copy() if copy else a


def norm2(x):
    return np.einsum("ij,ij->i", x, x, dtype=np.float64)


def moment(x):
    acc = np.zeros((D, D))
    for i in range(0, len(x), 8192):
        block = x[i:i+8192].astype(np.float64)
        acc += block.T @ block
    return acc / len(x)


def basis(x, training_queries, width, projection):
    """Return paired transforms B, A with B @ A.T = I for candidates and queries."""
    if projection not in ("joint", "balanced", "catalogue"):
        raise ValueError("Unknown projection")
    if width == D:
        return None, None
    mx = moment(x)
    if projection == "catalogue":
        mq = np.zeros_like(mx)
    else:
        if training_queries is None:
            raise ValueError("This projection requires training query vectors")
        mq = moment(_matrix(training_queries))
    if projection == "balanced":
        # Diagonalize both regularized moments in dual bases.
        eye = np.eye(D)
        l = np.linalg.cholesky(mx + 1e-5 * eye)
        values, u = np.linalg.eigh(l.T @ (mq + 1e-5 * eye) @ l)
        a = (l @ u[:, ::-1]) * values[::-1]**(-.25)
        b = np.linalg.inv(a).T
    else:
        a = np.linalg.eigh(mx + mq)[1][:, ::-1].copy()
        b = a.copy()
    # Reduce outliers before scalar quantization without changing the subspace.
    rotation = np.linalg.qr(np.random.default_rng(42).normal(size=(width, width)))[0]
    for p in (a, b):
        p[:, :width] = p[:, :width] @ rotation
    if not (np.linalg.norm(b @ a.T - np.eye(D)) <= 1e-10 and
            max(np.linalg.norm(a, 2), np.linalg.norm(b, 2)) <= 4.):
        raise ValueError("Inaccurate or ill-conditioned transform, use width=256")
    return np.ascontiguousarray(b), np.ascontiguousarray(a)


def _pack(x, p, width):
    n = ((len(x)+15)//16)*16
    packed = np.zeros((n//16, width//4, 16, 4), np.int8)
    stats = np.zeros((5, n), np.float32)
    for i in range(0, len(x), 8192):
        a = x[i:i+8192].astype(np.float64)
        projected = a if p is None else a @ p
        z = projected[:, :width]
        scale = np.maximum(np.abs(z).max(axis=1)/127, 1e-20).astype(np.float32)
        code = np.rint(z / scale[:, None]).astype(np.int8)
        z2 = norm2(z)
        st = stats[:, i:i+len(a)]
        st[0] = scale
        st[1] = np.sqrt(z2)
        st[2] = np.sqrt(norm2(projected[:, width:]))
        st[3] = np.sqrt(norm2(z - code * scale.astype(np.float64)[:, None]))
        st[4] = 128 * code.sum(axis=1, dtype=np.int32)
        if len(code) % 16:
            code = np.pad(code, ((0, -len(code) % 16), (0, 0)))
        packed[i//16:(i+len(code))//16] = code.reshape(-1, 16, width//4, 4).transpose(0, 2, 1, 3)
    return packed, stats


def _ptr(x):
    return None if x is None else x.ctypes.data


class Index:
    """Rows are IDs. The exact fallback uses the same FP32 kernel as the full scan."""

    def __init__(self, vectors, training_queries=None, width=256, projection="joint", library=DEFAULT_LIB):
        if type(width) is not int or not 4 <= width <= D or width % 4:
            raise ValueError("width must be a multiple of 4 in [4, 256]")
        lib = ct.CDLL(str(library))
        self.vnni = bool(lib.rp_vnni())
        self._run = lib.rp_search
        self._run.argtypes = [ct.c_int]*4 + [ct.c_void_p]*8
        self._run.restype = ct.c_int
        self._x = _matrix(vectors, copy=True)
        self._n, self._width = len(self._x), width
        b, self._p = basis(self._x, training_queries, width, projection)
        self._codes, self._stats = _pack(self._x, b, width)
        self.extra_bytes = sum(a.nbytes for a in (self._p, self._stats, self._codes) if a is not None)

    def search(self, query, k=100, *, mode="certified", budget=None, audit=False):
        """Return scores, IDs, and full dot count (or audited row IDs with audit=True)."""
        if type(k) is not int or not 1 <= k <= self._n:
            raise ValueError("Invalid k")
        if mode == "approx":
            if type(budget) is not int or not k <= budget <= self._n:
                raise ValueError("Set k <= budget <= number of candidates")
        elif mode in ("certified", "flat") and budget is None:
            budget = 0 if mode == "certified" else -1
        else:
            raise ValueError("Expected certified, flat or approx with budget")
        q = np.asarray(query, dtype=np.float32, order="C")
        if not q.flags.aligned:
            q = q.copy()
        if q.shape != (D,) or not float(q @ q) <= 1.01**2:
            raise ValueError("Expected a finite normalized query of length 256")
        scores, ids = np.empty(k, np.float32), np.empty(k, np.int32)
        rows = np.empty(self._n, np.int32) if audit else None
        count = self._run(self._n, self._width, k, budget, _ptr(self._x), _ptr(q),
                          _ptr(self._p), _ptr(self._codes), _ptr(self._stats), _ptr(scores),
                          _ptr(ids), _ptr(rows))
        if count < k:
            raise RuntimeError("Search failed")
        return scores, ids, rows[:count].copy() if audit else count
