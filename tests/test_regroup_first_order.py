"""First-order solution with the ordering step of _ckernels/regroup.c against dgges's own: the same decisions, errors of the same size."""
from collections import Counter

import numpy as np
import pytest

from pydyn import _ckernel as ck
from pydyn import perturbation as pt

pytestmark = pytest.mark.skipif(ck.lib() is None or not ck._scipy_lapack(ck.lib()), reason="no compiled kernels")


def models(rng, count):
    for t in range(count):
        n = int(rng.integers(8, 45))
        lag, lead = (rng.random(n) < rng.uniform(0.2, 1) for _ in range(2))
        f0 = rng.normal(size=(n, n)) + (3 + n ** .5) * np.eye(n) * rng.integers(0, 2)
        fm = rng.normal(size=(n, n)) * lag * rng.choice([.1, .4, 1., 3.])
        fp = rng.normal(size=(n, n)) * lead * rng.choice([.1, .4, 1., 3.])
        if t % 4 == 0:
            m = rng.random((n, n)) < .6
            fm, fp, f0 = fm * m, fp * m, f0 * (m | np.eye(n, dtype=bool))
        if t % 41 == 0:
            f0[0, 0] = np.nan
        yield fm, f0, fp, rng.normal(size=(n, 3))


def test_solutions_and_failures(monkeypatch):
    seen, res = Counter(), []
    for fm, f0, fp, fu in models(np.random.default_rng(5), 1500):
        out = []
        for g in "01":
            monkeypatch.setenv("PYDYN_REGROUP", g)
            r = ck.first_order(fm, f0, fp, fu, None, None, 1.000001, 1e-6)
            out.append(r)
        old, new = out
        assert (old is None) == (new is None)
        if old is None:
            seen["python"] += 1
            continue
        assert old[0] == new[0] and old[5] == new[5]                                        # status, counts and sdim
        seen[old[0]] += 1
        with np.errstate(all="ignore"):
            a, b = (np.sort(np.abs(r[3])) for r in (old, new))
        ok = np.isfinite(a) & (a < 1e6)
        assert np.allclose(a[ok], b[ok], rtol=1e-6)
        if old[0] == 0:
            e = []
            for r in (old, new):
                G, H = r[1], r[2]
                e.append(max(np.max(np.abs(fp @ G @ G + f0 @ G + fm)) / (1 + np.max(np.abs(G)) ** 2), np.max(np.abs((fp @ G + f0) @ H + fu))
                             / (1 + np.max(np.abs(G)) * np.max(np.abs(H)))))
            res.append(e)
    assert seen[0] > 100 and seen[3] > 100
    old, new = np.array(res).T
    assert np.median(new) < 2 * np.median(old)
    assert new.max() < 5 * old.max()


@pytest.mark.parametrize("n", [2, 3, 5, 9, 24])
def test_ordering_step(n):
    """S = Q' A Z and T = Q' B Z ordered; Z orthogonal; every kind of swap (real and complex pairs) occurs."""
    from scipy.linalg import lapack
    L, rng, c2 = ck.lib(), np.random.default_rng(n), 1.000001 ** 2

    def sel(a, b, c):
        return a * a + b * b < c2 * c * c
    done = 0
    for _ in range(300):
        A, B = np.asfortranarray(rng.normal(size=(n, n))), np.asfortranarray(rng.normal(size=(n, n)))
        r1 = lapack.dgges(sel, A.copy("F"), B.copy("F"), jobvsl=0, sort_t=1)
        S, T, _, ar, ai, be, _, Z, _, info = lapack.dgges(sel, A.copy("F"), B.copy("F"), jobvsl=0, sort_t=0)
        assert info == 0
        sdim = np.zeros(1, np.int32)
        ok = L.pydyn_rg_reorder(n, S.ctypes.data, T.ctypes.data, Z.ctypes.data, c2, ar.ctypes.data, ai.ctypes.data, be.ctypes.data, sdim.ctypes.data)
        if not ok:
            continue
        done += 1
        k = int(sdim[0])
        assert k == r1[2]
        assert np.all(sel(ar, ai, be)[:k]) and not np.any(sel(ar, ai, be)[k:])
        assert np.max(np.abs(Z.T @ Z - np.eye(n))) < 1e-13
        assert np.max(np.abs(np.tril(T, -1))) == 0 and np.max(np.abs(np.tril(S, -2)), initial=0) == 0
        M1 = np.linalg.qr(np.hstack([A @ Z[:, :k], B @ Z[:, :k]]))[0][:, :k] if k else np.zeros((n, 0))  # a deflating subspace
        for M in (A, B):
            X = M @ Z[:, :k]
            assert np.max(np.abs(X - M1 @ (M1.T @ X)), initial=0) < 1e-10
        assert np.allclose(np.linalg.norm(S), np.linalg.norm(A), rtol=1e-12) and np.allclose(np.linalg.norm(T), np.linalg.norm(B), rtol=1e-12)
        # the same eigenvalues as dgges's ordering
        with np.errstate(all="ignore"):
            e0, e1 = np.sort(np.hypot(r1[3], r1[4]) / r1[5]), np.sort(np.hypot(ar, ai) / be)
        assert np.allclose(e0[:-1], e1[:-1], rtol=1e-5)
        # the diagonal blocks of T that belong to pairs are diagonal, its elements that belong to real eigenvalues positive (as dtgsen leaves them)
        sub = np.concatenate(([0.0], np.diag(S, -1), [0.0]))
        assert np.all(np.diag(T)[(sub[1:] == 0) & (sub[:-1] == 0)] >= 0)
        for j in range(n - 1):
            if S[j + 1, j] != 0:
                assert T[j, j + 1] == 0
    assert done > 280
