"""The loops of refblas, fmincon and lapack_ref in C (_ckernels/reflapack_small.c) against the Python code: the same bytes."""
import numpy as np
import pytest

from pydyn import _ckernel, fmincon, lapack_ref, refblas

pytestmark = pytest.mark.skipif(_ckernel.lib() is None, reason="no compiled kernels")


def both(f):
    c = f()
    kept, _ckernel._lib = _ckernel._lib, None
    try:
        return c, f()
    finally:
        _ckernel._lib = kept


def same(a, b):
    if isinstance(a, tuple):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and a.tobytes() == b.tobytes()


def arrays(rng, m, n):
    A = rng.normal(size=(m, n)) * 10.0 ** rng.integers(-3, 4, (m, n))
    A[rng.random((m, n)) < 0.2] = rng.choice([0.0, -0.0])
    return [A, np.asfortranarray(A), np.repeat(np.repeat(A, 2, 0), 2, 1)[::2, ::2]][rng.integers(3)]


def test_products():
    rng = np.random.default_rng(1)
    for i in range(500):
        m, n, p = (int(v) for v in rng.integers(1, 12, 3))
        A, B, x = arrays(rng, m, n), arrays(rng, n, p), arrays(rng, n, 1).ravel()
        if i % 20 == 0:
            A[0, 0] = np.nan
        for f in (lambda: refblas.gemm(A, B), lambda: refblas.gemv_n(A, x), lambda: refblas.gemv_t(A.T, x)):
            assert same(*both(f))


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_factorisations():
    rng, infos = np.random.default_rng(2), set()
    for i in range(300):
        n = int(rng.integers(1, 40 if i % 10 == 0 else 14))
        X = rng.normal(size=(n, n + 2)) * 10.0 ** rng.uniform(-3, 3, (n, 1))
        H = X @ X.T
        if i % 3 == 0:
            H = H - np.eye(n) * rng.choice([0.0, 1.0, 50.0]) * np.abs(H).max()
        if i % 25 == 0:
            H[n // 2, n // 2] = np.nan
        c, py = both(lambda: fmincon._chol_upper(H))
        assert c[1] == py[1] and same(c[0], py[0])
        infos.add(c[1] > 0)
        R = np.triu(rng.normal(size=(n, n)))
        if i % 30 == 0:
            R[0, 0] = 0.0
        assert same(*both(lambda: fmincon._chol2inv(R)))
        if n > 1:
            for m in {1, n // 2, n - 1} - {0}:
                A = arrays(rng, m, n)
                assert same(*both(lambda: fmincon._null_rows_ref(A)))
    assert infos == {True, False}


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_symmetric_eigenvalues():
    rng = np.random.default_rng(3)
    for i in range(200):
        n = int(rng.integers(1, 30 if i % 10 == 0 else 12))
        A = arrays(rng, n, n)
        A = np.triu(A) + np.triu(A, 1).T
        if i % 5 == 0:
            A *= 10.0 ** rng.choice([-200, -300, 150])                     # rescaled reflectors: the Python code
        assert same(*both(lambda: lapack_ref.eigh_dsyev(A.copy())))
