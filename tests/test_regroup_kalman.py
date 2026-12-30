"""The kernels of _ckernels/regroup.c (default mode: the same sums in a faster order) against the code they replace and against long double."""
import numpy as np
import pytest

from pydyn import _ckernel as ck
from pydyn import kalman as K
from pydyn import reflapack as rl

pytestmark = pytest.mark.skipif(ck.lib() is None, reason="no compiled kernels")
LD = np.longdouble


@pytest.fixture(params=[2, 1, 0])
def level(request):
    """every version of the products the processor can run"""
    L = ck.lib()
    if L.pydyn_rg_level(request.param) != request.param:
        L.pydyn_rg_level(-2)
        pytest.skip("not available on this processor")
    yield request.param
    L.pydyn_rg_level(-2)


def both(monkeypatch, f):
    out = []
    for g in "01":
        monkeypatch.setenv("PYDYN_REGROUP", g)
        out.append(f())
    return out


def system(rng, n, ns, p, k, smpl, me=False):
    T = np.zeros((n, n))
    st = np.sort(rng.permutation(n)[:ns])
    A = rng.normal(size=(ns, ns))
    A *= rng.uniform(0.3, 0.98) / max(np.max(np.abs(np.linalg.eigvals(A))), 1e-3)
    T[np.ix_(st, st)] = A
    T[np.ix_(np.setdiff1d(np.arange(n), st), st)] = rng.normal(size=(n - ns, ns))
    R = rng.normal(size=(n, k))
    H = np.diag(rng.uniform(0.01, 0.1, p)) if me else np.zeros((p, p))
    z = rng.permutation(n)[:p]
    return T, R @ R.T, H, z, rng.normal(size=(p, smpl)) * 2


def test_products(level):
    rng, L = np.random.default_rng(3), ck.lib()
    for _ in range(400):
        m, n, p = (int(v) for v in rng.integers(1, 22, 3))
        A, B, S = rng.normal(size=(m, n + 2)), rng.normal(size=(n, p + 3)), rng.normal(size=(m, p + 1))
        s, use, up = rng.choice([-1.0, 1.0]), rng.integers(2), int(m == p and rng.integers(2))
        tr = rng.integers(2)
        A0 = np.asfortranarray(A[:, :n]) if tr else A
        am, an = (1, m) if tr else (n + 2, 1)
        C = np.full((m, p + 2), 7.0)
        L.pydyn_rg_matmul(m, n, p, s, A0.ctypes.data, am, an, B.ctypes.data, p + 3, S.ctypes.data if use else None, p + 1,
                          C.ctypes.data, p + 2, up)
        ref = (S[:, :p] if use else 0.0) + s * (A[:, :n] @ B[:, :p])
        w = np.triu(np.ones((m, p), bool)) if up else np.ones((m, p), bool)
        assert np.max(np.abs(C[:, :p] - ref)[w]) < 1e-13
        assert np.all(C[:, p:] == 7.0)


@pytest.mark.parametrize("missing", [False, True])
def test_filter(level, missing, monkeypatch):
    rng = np.random.default_rng(5 + missing)
    for i in range(120):
        n = int(rng.integers(1, 20))
        ns, p = int(rng.integers(1, n + 1)), int(rng.integers(1, min(n, 9) + 1))
        T, QQ, H, z, Y = system(rng, n, ns, p, p if i % 5 else p + 2, 40, me=i % 3 == 0)
        P = K.lyapunov_symm(T, QQ)
        kw = dict(return_lik=True, presample=int(rng.integers(0, 4)), diffuse_periods=int(rng.integers(0, 3)))
        if missing:
            nan = rng.random((40, p)) < 0.15
            nan[7] = True
            nan[30:] = False
            kw.update(data_index=[np.flatnonzero(~r) for r in nan], no_more_missing=int(np.flatnonzero(nan.any(1))[-1]) + 1)
            Y[nan.T] = np.nan
        if i % 7 == 0:
            QQ = QQ[:, :, None] * rng.uniform(0.5, 2, 41)
        a = rng.normal(size=n)
        old, new = both(monkeypatch, lambda: K.kalman_filter(Y, a, P, T, QQ, H, z, **kw))
        assert abs(new[0] - old[0]) <= 1e-9 * (1 + abs(old[0]))          # random models: F can be close to singular
        assert np.allclose(old[1], new[1], rtol=1e-8, atol=1e-9)


def test_same_period_of_the_steady_gain_and_same_decisions(monkeypatch):
    """riccati_tol and kalman_tol decide as in the definition; a singular F gives inf and the same densities before it."""
    rng = np.random.default_rng(11)
    counts, other = {"singular": 0, "steady": 0}, 0
    for i in range(300):
        n = int(rng.integers(3, 12))
        p = int(rng.integers(2, n + 1))
        T, QQ, H, z, Y = system(rng, n, min(n, 4), p, p if i % 3 else p - 1, 60)
        if i % 10 == 0:
            T[0, 0] = np.nan if i % 20 else T[0, 0]
        P = np.eye(n) * 10
        with np.errstate(all="ignore"):
            r0 = ck.kalman_filter(Y, np.zeros(n), P, T, QQ, H, z, 1e-10, 1e-6)
            r1 = ck.kalman_filter(Y, np.zeros(n), P, T, QQ, H, z, 1e-10, 1e-6, regroup=True)
            assert r0[0] == r1[0]
            other += r0[4] != r1[4]
            old, new = both(monkeypatch, lambda: K.kalman_filter(Y, np.zeros(n), P, T, QQ, H, z, return_lik=True))
        if np.isnan(old[0]) or np.isinf(old[0]):
            assert np.array_equal(old[0], new[0], equal_nan=True) and np.allclose(old[1], new[1], rtol=1e-6, equal_nan=True)
            counts["singular"] += 1
        else:
            assert abs(new[0] - old[0]) <= 1e-6 * abs(old[0])       # F with a condition number up to 1e10
            counts["steady"] += r0[4] < 60
    assert min(counts.values()) > 20
    # a badly conditioned F leaves the gain with rounding noise of the size of riccati_tol: the period in which it falls below is then chance
    assert other <= 3


def test_variances_of_very_different_size(monkeypatch):
    """kalman_filter.m's second attempt on the correlation matrix, in the compiled filter"""
    rng, ran = np.random.default_rng(13), []
    real = ck.kalman_filter
    monkeypatch.setattr(ck, "kalman_filter", lambda *a, **k: (ran.append(real(*a, **k)[0]), real(*a, **k))[1])
    for i in range(60):
        n = int(rng.integers(3, 10))
        T, QQ, H, z, Y = system(rng, n, n, 3, 4, 50)
        s = np.ones(n)
        s[z] = 10.0 ** rng.uniform(-4, 4, 3)
        T, QQ, Y = T * s[:, None] / s, QQ * np.outer(s, s), Y * s[z][:, None]
        P = K.lyapunov_symm(T, QQ)
        old, new = both(monkeypatch, lambda: K.kalman_filter(Y, np.zeros(n), P, T, QQ, H, z, return_lik=True))
        if np.isinf(old[0]):
            assert np.isinf(new[0])
            continue
        assert abs(new[0] - old[0]) <= 1e-8 * abs(old[0])
    assert ran.count(3) > 10 and ran[1::2].count(0) > 50


def ld_inverse(F):
    """(det, inverse) in long double by Gauss-Jordan elimination with pivoting"""
    n = len(F)
    A, det = np.hstack([F.astype(LD), np.eye(n, dtype=LD)]), LD(1)
    for j in range(n):
        p = j + int(np.argmax(np.abs(A[j:, j])))
        if p != j:
            A[[j, p]] = A[[p, j]]
            det = -det
        det *= A[j, j]
        A[j] /= A[j, j]
        for i in range(n):
            if i != j:
                A[i] -= A[i, j] * A[j]
    return det, A[:, n:]


def ld_filter(Y, P, T, QQ, H, z):
    P, T, QQ, H, Y = (np.asarray(x).astype(LD) for x in (P, T, QQ, H, Y))
    a, lik = np.zeros(len(T), LD), LD(0)
    for t in range(Y.shape[1]):
        v = Y[:, t] - a[z]
        det, iF = ld_inverse(P[np.ix_(z, z)] + H)
        lik += (np.log(det) + v @ iF @ v + len(z) * np.log(2 * LD(np.pi))) / 2
        Kg = P[:, z] @ iF
        P = T @ (P - Kg @ P[z, :]) @ T.T + QQ
        a = T @ (a + Kg @ v)
    return lik


def test_accuracy_filter(monkeypatch):
    """against long double: errors of the size of the old code's"""
    rng, err = np.random.default_rng(23), []
    for _ in range(12):
        T, QQ, H, z, Y = system(rng, 14, 9, 5, 7, 80)
        P = K.lyapunov_symm(T, QQ)
        ref = ld_filter(Y, P, T, QQ, H, z)
        err.append([abs(float((LD(x) - ref) / ref)) for x in both(monkeypatch, lambda: K.kalman_filter(Y, np.zeros(14), P, T, QQ, H, z, riccati_tol=-1))])
    old, new = np.max(err, axis=0)
    assert new < 1e-12 and new < 5 * old + 1e-15


@pytest.mark.parametrize("missing", [False, True])
def test_univariate_filter(level, missing, monkeypatch):
    rng, seen = np.random.default_rng(17 + missing), {"singular": 0, "nan": 0}
    for i in range(200):
        n = int(rng.integers(1, 14))
        ns, p = int(rng.integers(1, n + 1)), int(rng.integers(1, min(n, 6) + 1))
        few = i % 4 == 0 and p > 1                                    # fewer shocks than observed variables
        T, QQ, H, z, Y = system(rng, n, ns, p, p - 1 if few else p, 40, me=i % 3 == 0 and not few)
        Z = np.eye(n)[z]
        if i % 5 == 0:
            Z = Z + 0.3 * rng.normal(size=Z.shape) * (rng.random(Z.shape) < 0.3)
        P = K.lyapunov_symm(T, QQ)
        kw = dict(return_lik=True, presample=int(rng.integers(0, 4)), lik_matrix=i % 2 == 0)
        if missing:
            nan = rng.random((40, p)) < 0.15
            nan[7] = True
            nan[30:] = False
            kw.update(data_index=[np.flatnonzero(~r) for r in nan], no_more_missing=int(np.flatnonzero(nan.any(1))[-1]) + 1)
        if i % 7 == 0:
            QQ = QQ[:, :, None] * rng.uniform(0.5, 2, 41)
        a = rng.normal(size=n)
        old, new = both(monkeypatch, lambda: K.univariate_kalman_filter(Y, a, P, T, QQ, np.diag(H).copy(), Z, **kw))
        if few:                                                       # variances that are zero but for rounding: the definition decides
            seen["nan" if np.isnan(old[0]) else "singular"] += 1
            assert np.isnan(old[0]) == np.isnan(new[0])
            continue
        assert abs(new[0] - old[0]) <= 1e-7 * (1 + abs(old[0]))
        assert np.allclose(old[1], new[1], rtol=1e-6, atol=1e-7)
    assert min(seen.values()) > 3


def ld_lyapunov(A, b):
    A, X = A.astype(LD), b.astype(LD)
    for _ in range(40):
        X = X + A @ X @ A.T
        A = A @ A
    return X


def test_lyapunov(level, monkeypatch):
    monkeypatch.setattr(ck, "REGROUP_MIN", 1)
    rng, err = np.random.default_rng(29), []
    for i in range(150):
        n = int(rng.integers(2, 25))
        A = rng.normal(size=(n, n))
        A *= rng.uniform(0.2, 0.99) / np.max(np.abs(np.linalg.eigvals(A)))
        G = rng.normal(size=(n, int(rng.integers(1, n + 1))))
        b = G @ G.T
        old, new = both(monkeypatch, lambda: K.lyapunov_symm(A, b, 1 + 1e-6))
        ref = ld_lyapunov(A, b)
        s = float(np.max(np.abs(ref)))
        err.append([float(np.max(np.abs(x - ref))) / s for x in (old, new)])
        assert np.array_equal(new, new.T)
    old, new = np.median(err, axis=0)
    assert new < 2 * old + 1e-16
    assert np.max(err, axis=0)[1] < 5 * np.max(err, axis=0)[0]


def test_lyapunov_unit_roots_and_unusual(monkeypatch):
    monkeypatch.setattr(ck, "REGROUP_MIN", 1)
    rng = np.random.default_rng(31)
    for i in range(60):
        n = int(rng.integers(3, 14))
        A = np.triu(rng.normal(size=(n, n)), 1) * 0.3 + np.diag(rng.uniform(-0.9, 0.9, n))
        A[0, 0] = 1.0
        S = rng.normal(size=(n, n))
        A = np.linalg.solve(S, A @ S)
        b = S @ S.T
        old, new = both(monkeypatch, lambda: K.lyapunov_symm(A, b, 1 + 1e-6))
        assert np.max(np.abs(old - new)) <= 1e-9 * np.max(np.abs(old))
        U, T, k = K._schur_kept(A, 1 - 1e-6)
        assert k == 1
        B = U.T @ b @ U
        for ez in (False, True):
            old, new = both(monkeypatch, lambda: K._lyap_backsub(T, B, k, exact_zero=ez))
            assert np.max(np.abs(old - new)) <= 1e-9 * np.max(np.abs(old))
    # a right-hand side that is not symmetric, a NaN, a singular equation: the old code
    A, b = 0.5 * np.eye(4) + np.triu(np.ones((4, 4)), 1), rng.normal(size=(4, 4))
    assert np.array_equal(*both(monkeypatch, lambda: K.lyapunov_symm(A, b)))
    b[1, 2] = np.nan
    assert np.array_equal(*both(monkeypatch, lambda: K.lyapunov_symm(A, b)), equal_nan=True)
    for g in "01":
        monkeypatch.setenv("PYDYN_REGROUP", g)
        with pytest.raises(np.linalg.LinAlgError):
            K.lyapunov_symm(np.diag([0.5, 1.0]), np.eye(2))


def test_never_in_octave_mode(monkeypatch):
    monkeypatch.setenv("PYDYN_REGROUP", "1")
    if rl.available():
        with rl.octave_exact():
            assert not rl.regroup()
    monkeypatch.setenv("PYDYN_REGROUP", "0")
    assert not rl.regroup()


def test_chandrasekhar(monkeypatch):
    """kalman_filter_fast: the compiled recursions against the Python code, and against the ordinary filter."""
    rng = np.random.default_rng(8)
    for i in range(60):
        n = int(rng.integers(1, 16))
        ns, p = int(rng.integers(1, n + 1)), int(rng.integers(1, min(n, 5) + 1))
        T, QQ, H, z, Y = system(rng, n, ns, p, p, 40, me=i % 2 == 0)
        P = K.lyapunov_symm(T, QQ)
        out = []
        for g in "01":
            monkeypatch.setenv("PYDYN_REGROUP", g)
            out.append(K.kalman_filter_fast(Y, np.zeros(n), P, T, H, z, presample=i % 3))
        (a, la), (b, lb) = out
        assert np.isfinite(a) == np.isfinite(b)
        if np.isfinite(a):
            np.testing.assert_allclose(lb, la, rtol=1e-8, atol=1e-8)
            assert b == pytest.approx(a, rel=1e-9, abs=1e-8)
    assert K.kalman_filter_fast(Y, np.zeros(n), P * 0, T, H * 0, z)[0] == np.inf          # nothing varies
