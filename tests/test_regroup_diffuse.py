"""The diffuse initialisation and the diffuse stage in C (_ckernels/regroup.c) against kalman.py: the same rank decisions, the same likelihood."""
from collections import Counter

import numpy as np
import pytest

from pydyn import _ckernel as ck
from pydyn import kalman as K

pytestmark = pytest.mark.skipif(not ck.quick_ready() or ck.lib().pydyn_rg_level(-1) == 0, reason="no compiled kernels")


def system(rng):
    """a rule with unit roots (random walks, cointegrated variables, a price level) and variables that are no states"""
    n, nu = int(rng.integers(2, 11)), int(rng.integers(0, 4))
    nu = min(nu, n)
    A = np.triu(rng.normal(size=(n, n)), 1) * 0.4 * (rng.random((n, n)) < 0.6) + np.diag(rng.uniform(-0.95, 0.95, n))
    A[:nu, :nu] = np.eye(nu)
    S = np.eye(n) + (rng.normal(size=(n, n)) * 0.4 if rng.random() < 0.5 else 0)
    if rng.random() < 0.5:
        S = S[rng.permutation(n)]
    A = np.linalg.solve(S, A @ S)
    n0 = int(rng.integers(0, 5))
    perm = rng.permutation(n + n0)
    col = np.sort(perm[:n])
    non = np.sort(perm[n:])
    T = np.zeros((n + n0, n + n0))
    T[np.ix_(col, col)] = A
    T[np.ix_(non, col)] = rng.normal(size=(n0, n)) * (rng.random((n0, n)) < 0.7)
    k = int(rng.integers(1, 5))
    R = rng.normal(size=(n + n0, k))
    return T, R, np.diag(rng.uniform(0.2, 2, k)), col, rng.permutation(n + n0)[:int(rng.integers(1, min(k, n + n0) + 1))], nu


def both(monkeypatch, f):
    out = []
    for g in "01":
        monkeypatch.setenv("PYDYN_REGROUP", g)
        out.append(f())
    return out


def test_initial_covariances(monkeypatch):
    rng, seen, used = np.random.default_rng(1), Counter(), 0
    for i in range(1500):
        T, R, Q, col, mf, nu = system(rng)
        a = (mf, T, R, Q, 1 + 1e-6, col if i % 2 else None)
        (Ps, Pi), (Qs, Qi) = both(monkeypatch, lambda: K.compute_Pinf_Pstar(*a))
        used += ck.pinf_pstar(mf, T, R, Q, col, 1 - 1e-6) is not None
        r0, r1 = (int(np.sum(np.linalg.svd(x, compute_uv=False) > 1e-6)) for x in (Pi, Qi))
        assert r0 == r1
        seen[r0] += 1
        assert np.max(np.abs(Pi - Qi)) <= 1e-8 * max(1, np.max(np.abs(Pi)))
        assert np.max(np.abs(Ps - Qs)) <= 1e-7 * max(1, np.max(np.abs(Ps)))
    assert used > 1400 and all(seen[r] > 50 for r in range(4))


def test_diffuse_stage(monkeypatch):
    rng, seen = np.random.default_rng(2), Counter()
    for i in range(1500):
        T, R, Q, col, z, nu = system(rng)
        pp, smpl, n = len(z), 25, len(T)
        monkeypatch.setenv("PYDYN_REGROUP", "0")
        Ps, Pi = K.compute_Pinf_Pstar(z, T, R, Q, 1 + 1e-6, col)
        QQ, H = R @ Q @ R.T, np.diag(rng.uniform(0, 0.2, pp)) * (i % 3 == 0)
        Y, a0, di = rng.normal(size=(pp, smpl)), rng.normal(size=n), None
        if i % 4 == 0:
            nan = rng.random((smpl, pp)) < 0.3
            di = [np.flatnonzero(~r) for r in nan]
            Y[nan.T] = np.nan
        for uni in (0, 1):
            with np.errstate(all="ignore"):
                if uni:
                    old = K.univariate_kalman_filter_d(Y, a0, Pi, Ps, T, QQ, np.diag(H).copy(), np.eye(n)[z], data_index=di)
                else:
                    old = K.kalman_filter_d(Y, a0, Pi, Ps, T, QQ, H, z, data_index=di)
            new = ck.diffuse_stage(uni, Y, a0, Pi, Ps, T, QQ, H, z, di, 1e-10, 1e-6, K.LOG2PI)
            if isinstance(new, int):
                seen[uni, new] += 1
                assert new in (2, 3) or np.isinf(old[0])                                   # 2, 3: the Python code decides
                continue
            seen[uni, 0] += 1
            assert np.isfinite(old[0]) and len(old[1]) == len(new[0])                       # the same number of diffuse periods
            scale = max(1.0, np.max(np.abs(old[3])))
            assert np.allclose(old[1], new[0], rtol=1e-7, atol=1e-7)
            assert np.allclose(old[2], new[1], rtol=1e-6, atol=1e-6) and np.max(np.abs(old[3] - new[2])) <= 1e-6 * scale
    assert seen[0, 0] > 300 and seen[0, 1] > 100 and seen[1, 0] > 500
