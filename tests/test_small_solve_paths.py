"""The overhead-free small-system paths of the trust-region solver return exactly what the general code returns."""
import math
import warnings

import numpy as np
import pytest
import scipy.linalg as la

from pydyn import refblas, reflapack, steady


def _scipy_solve(A, b):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return la.solve(A, b, check_finite=False)


def test_octave_solve_equals_scipy_solve():
    rng = np.random.default_rng(1)
    n_checked = 0
    for n in (1, 2, 3, 4, 5, 8, 15, 40):
        for _ in range(60):
            A = rng.standard_normal((n, n))
            kind = rng.integers(0, 6)
            if kind == 1:
                A = np.triu(A)
            elif kind == 2:
                A = np.tril(A)
            elif kind == 3:
                A = A @ A.T + n * np.eye(n)
            elif kind == 4:
                A = np.diag(np.diag(A))
            b = rng.standard_normal(n)
            try:
                want = _scipy_solve(A, b)
            except Exception:                     # singular / ill-conditioned: the unchanged fallback path
                continue
            got = steady._octave_solve(A, b)
            assert got.shape == want.shape and got.tobytes() == want.tobytes()
            n_checked += 1
    assert n_checked > 300
    for a in (3.5, -2.0, 1e-300, 1e300, np.inf, -np.inf, np.nan):
        for b in (1.0, -4.0, 0.0, np.inf, np.nan):
            with np.errstate(all="ignore"):
                want = _scipy_solve(np.array([[a]]), np.array([b]))
            got = steady._octave_solve(np.array([[a]]), np.array([b]))
            assert got.tobytes() == want.tobytes()


def _old_norm2(x):
    scl = 0.0
    s = 0.0
    for v in np.asarray(x, float).ravel():
        t = abs(v)
        if scl == t:
            s += 1.0
        elif scl < t:
            r = scl / t
            s *= r * r
            s += 1.0
            scl = t
        elif t != 0:
            r = t / scl
            s += r * r
    return scl * math.sqrt(s)


def test_norm2_single_element():
    with np.errstate(all="ignore"):
        for v in (0.0, -0.0, 1.0, -3.5, 1e-320, 1e300, np.inf, -np.inf, np.nan, -np.nan):
            for x in (np.array([v]), np.array([[v]]), np.array(v)):
                assert np.float64(refblas.norm2(x)).tobytes() == np.float64(_old_norm2(x)).tobytes()
        rng = np.random.default_rng(0)
        for _ in range(50):
            x = rng.standard_normal(5)
            assert np.float64(refblas.norm2(x)).tobytes() == np.float64(_old_norm2(x)).tobytes()


def test_octave_mode_scalar_kernels():
    prev = reflapack.set_exact(True)
    try:
        if not reflapack.exact():
            pytest.skip("Octave-mode libraries not available")
        solve, norm, mul, colsq = steady._la_dense()
        rng = np.random.default_rng(2)
        with np.errstate(all="ignore"):
            for i in range(500):
                A = rng.standard_normal((1, 1)) * 10.0 ** rng.integers(-300, 300)
                if i % 7 == 0:
                    A[0, 0] = 0.0
                b = rng.standard_normal(1)
                assert mul(A, b, bool(i % 2)).tobytes() == reflapack.mtimes(A, b, ta=bool(i % 2)).reshape(-1).tobytes()
                assert solve(A, b).tobytes() == reflapack.mldivide(A, b).tobytes()
                M = rng.standard_normal((1, 4))
                ref = np.array([float(np.cumsum(M[:, j] * M[:, j])[-1]) for j in range(4)])
                assert colsq(M).tobytes() == ref.tobytes()
    finally:
        reflapack.set_exact(prev)
