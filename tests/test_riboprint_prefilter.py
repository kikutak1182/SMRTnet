"""No checkpoints, external datasets or accelerators required."""
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from experiments.riboprint_prefilter import index as rp


@pytest.fixture(scope='module', params=['portable', 'native'])
def library(request, tmp_path_factory):
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip('C++17 compiler unavailable')
    output = tmp_path_factory.mktemp('rp') / 'scan.so'
    flags = ['-march=native'] if request.param == 'native' else []
    subprocess.run([compiler, '-std=c++17', '-O3', '-shared', '-fPIC', *flags,
                    str(Path(rp.__file__).with_name('scan.cpp')), '-o', str(output)], check=True)
    return output


def unit(rng, n):
    x = rng.normal(size=(n, 256))
    return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)


def check(idx, q, k):
    score, ids, visited = idx.search(q, k, audit=True)
    full, ref, size = idx.search(q, k, mode='flat')
    assert len(visited) == len(set(visited)) <= size
    assert set(ids) <= set(visited)
    np.testing.assert_array_equal(ids, ref)
    np.testing.assert_array_equal(score, full)
    return visited


@pytest.mark.parametrize('width,projection', [(256, 'joint'), (4, 'catalogue'),
                                              (48, 'balanced'), (100, 'joint')])
def test_exact_search(library, width, projection):
    rng = np.random.default_rng(537)
    x, train, query = (unit(rng, n) for n in (569, 389, 18))
    x[3:14] = x[0]
    idx = rp.Index(x, train, width, projection, library)
    for q in [x[0], *query]:
        for k in [1, 5, 100, len(x)]:
            check(idx, q, k)
        sc, ids, _ = idx.search(q, 100)
        np.testing.assert_allclose(sc, x[ids].astype(float) @ q, atol=2e-6)
    np.testing.assert_array_equal(idx.search(x[0], 5)[1], [0, 3, 4, 5, 6])
    _, _, subset = idx.search(x[0], 20, mode='approx', budget=27, audit=True)
    assert len(set(subset)) == len(subset) == 27
    np.testing.assert_array_equal(idx.search(x[0], 20, mode='approx', budget=len(x))[1],
                                  idx.search(x[0], 20)[1])


def test_padding_cancellation_and_ties(library):
    rng = np.random.default_rng(43)
    q = np.full(256, .0625, dtype=np.float32)
    for n in (1, 15, 16, 17, 8193):
        x = np.tile(-q, (n, 1))
        x[:, 0] += rng.choice([0., 1e-7, 2e-7], n)
        idx = rp.Index(x, library=library)
        k = min(n, 9)
        assert len(check(idx, q, k)) == n
        np.testing.assert_array_equal(idx.search(q*0, k)[1], np.arange(k))
        check(idx, -q, k)
    x = np.zeros((19, 256), dtype=np.float32)
    x[-1] = q
    check(rp.Index(x, library=library), q, 1)


def test_certified_recovers_item_lost_by_fixed_shortlist(library):
    # All codes round to the same value. The query favors a tiny coordinate.
    x = np.zeros((33, 256), dtype=np.float32)
    x[:, 0] = .8
    x[-1, 1] = .001
    q = np.eye(1, 256, k=1, dtype=np.float32)[0]
    idx = rp.Index(x, library=library)
    assert idx.search(q, 1, mode='approx', budget=32)[1][0] == 0
    assert idx.search(q, 1)[1][0] == 32
    check(idx, q, 1)


def test_validation(library):
    x = np.eye(16, 256, dtype=np.float32)
    idx = rp.Index(x, library=library)
    for v in [x*2, x*np.nan, x[:, :3]]:
        with pytest.raises(ValueError):
            rp.Index(v, library=library)
        with pytest.raises(ValueError):
            idx.search(v[0], 1)
    for kwargs in [dict(k=0), dict(k=17), dict(k=2, mode='approx', budget=1),
                   dict(k=2, budget=4), dict(k=3, mode='unknown')]:
        with pytest.raises(ValueError):
            idx.search(x[0], **kwargs)
    with pytest.raises(ValueError):
        rp.Index(x, width=61, library=library)
    with pytest.raises(ValueError):
        rp.Index(x, x*0, width=48, projection='balanced', library=library)


def test_balanced_tail_optimum():
    rng = np.random.default_rng(1)
    x, q = unit(rng, 539), unit(rng, 361)
    w = 48
    b, a = rp.basis(x, q, w, 'balanced')
    mx = rp.moment(x) + 1e-5*np.eye(256)
    mq = rp.moment(q) + 1e-5*np.eye(256)
    lx, lq = np.linalg.cholesky(mx), np.linalg.cholesky(mq)
    s = np.linalg.svd(lx.T @ lq, compute_uv=False)
    np.testing.assert_allclose(b @ a.T, np.eye(256), atol=1e-11)
    np.testing.assert_allclose(np.linalg.norm(lx.T @ b[:, w:]) *
                               np.linalg.norm(lq.T @ a[:, w:]), s[w:].sum(), rtol=1e-10)


def test_unaligned_query(library):
    x = np.eye(16, 256, dtype=np.float32)
    idx = rp.Index(x, library=library)
    q = np.frombuffer(bytearray(1025), dtype=np.float32, offset=1)
    q[7] = 1
    assert not q.flags.aligned
    assert idx.search(q, 1)[1][0] == 7
