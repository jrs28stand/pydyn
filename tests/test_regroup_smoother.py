"""The smoother's stationary phase in the order of _ckernels/regroup.c against the definition and against long double."""
import numpy as np
import pytest

from pydyn import _ckernel as ck
from pydyn import kalman as K
from pydyn import smoother as S
from test_regroup_kalman import LD, ld_inverse, level, system  # noqa: F401

pytestmark = pytest.mark.skipif(ck.lib() is None, reason="no compiled kernels")


def case(rng, i, smpl=30):
    n = int(rng.integers(1, 16))
    ns, p = int(rng.integers(1, n + 1)), int(rng.integers(1, min(n, 5) + 1))
    T, _, H, z, Y = system(rng, n, ns, p, p, smpl, me=i % 2 == 0)
    ne = p + int(rng.integers(0, 3))
    R, Q = rng.normal(size=(n, ne)), np.diag(rng.uniform(0.2, 2, ne))
    P = K.lyapunov_symm(T, R @ Q @ R.T)
    nan = rng.random((smpl, p)) < (0.2 if i % 3 == 0 else 0.0)
    if i % 3 == 0:
        nan[5] = True
    Y[nan.T] = np.nan
    return T, np.eye(n)[z], R, Q, H, P, Y, [np.flatnonzero(~r) for r in nan], z


def run(monkeypatch, *a, **k):
    out = []
    for g in "01":
        monkeypatch.setenv("PYDYN_REGROUP", g)
        out.append(S._smoother_multivariate(*a, **k))
    return out


@pytest.mark.parametrize("want_V", [False, True])
def test_against_definition(level, want_V, monkeypatch):  # noqa: F811
    rng = np.random.default_rng(41 + want_V)
    for i in range(120):
        T, Z, R, Q, H, P, Y, di, z = case(rng, i)
        nk = 1 + i % 4
        ap = rng.normal(size=len(T)) if i % 5 == 0 else None
        old, new = run(monkeypatch, T, Z, R, Q, H, None, P, Y, di, nk, 1e-10, 1e-6, want_V, i % 2 == 1, False, a_pred=ap,
                       want_decomp=i % 7 == 0)
        assert set(old) == set(new)
        for key, x in old.items():
            if x is None or np.ndim(x) == 0:
                assert new[key] is None if x is None else new[key] == x
                continue
            assert np.max(np.abs(new[key] - x)) <= 1e-8 * max(1.0, np.max(np.abs(x))), key


def test_singular_and_diffuse(monkeypatch):
    rng = np.random.default_rng(43)
    codes = []
    for i in range(80):
        T, Z, R, Q, H, P, Y, di, z = case(rng, 1)
        if i % 2:                                                       # fewer shocks than observed variables
            Q = Q * 0
            Q[0, 0] = 1.0
            P = K.lyapunov_symm(T, R @ Q @ R.T)
        old, new = run(monkeypatch, T, Z, R, Q, H * 0, None, P, Y, di, 1, 1e-10, 1e-6, False, False, False)
        assert (old if isinstance(old, int) else 0) == (new if isinstance(new, int) else 0)
        codes.append(old if isinstance(old, int) else 0)
        # a diffuse phase first
        Pinf = np.zeros_like(P)
        Pinf[0, 0] = 1.0
        old, new = run(monkeypatch, T, Z, R, Q * 0 + np.eye(len(Q)), H, Pinf, P, Y, di, 2, 1e-10, 1e-6, False, False, False)
        assert isinstance(old, int) == isinstance(new, int)
        if not isinstance(old, int):
            assert np.max(np.abs(old["alphahat"] - new["alphahat"])) <= 1e-7 * max(1, np.max(np.abs(old["alphahat"])))
    assert codes.count(422) > 10 and codes.count(0) > 10


def ld_smoother(T, R, Q, H, P, Y, z):
    T, R, Q, H, P, Y = (np.asarray(x).astype(LD) for x in (T, R, Q, H, P, Y))
    n, smpl = len(T), Y.shape[1]
    QQ, a, Z = R @ Q @ R.T, np.zeros(n, LD), np.eye(n, dtype=LD)[z]
    s = []
    for t in range(smpl):
        v = Y[:, t] - a[z]
        iF = ld_inverse(P[np.ix_(z, z)] + H)[1]
        Kg = P[:, z] @ iF
        s.append((a, P, v, iF, T - T @ Kg @ Z))
        a, P = T @ (a + Kg @ v), T @ (P - Kg @ P[z, :]) @ T.T + QQ
    r, out = np.zeros(n, LD), np.zeros((smpl, n), LD)
    for t in range(smpl - 1, -1, -1):
        a, P, v, iF, L = s[t]
        r = Z.T @ (iF @ v) + L.T @ r
        out[t] = a + P @ r
    return out


def test_accuracy(monkeypatch):
    rng, err = np.random.default_rng(47), []
    for i in range(40):
        T, Z, R, Q, H, P, Y, di, z = case(rng, i % 2 + 1)
        ref = ld_smoother(T, R, Q, H, P, Y, z)
        err.append([float(np.max(np.abs(x["alphahat"] - ref)) / np.max(np.abs(ref))) for x in
                    run(monkeypatch, T, Z, R, Q, H, None, P, Y, di, 1, 1e-10, 1e-6, False, False, False)])
    old, new = np.array(err).T
    assert np.median(new) < 2 * np.median(old) + 1e-16 and new.max() < 3 * old.max()


@pytest.mark.parametrize("want_V", [False, True])
def test_variance_path_against_definition(level, want_V, monkeypatch):  # noqa: F811
    """heteroskedastic_filter: the covariance matrix of the shocks changes from period to period."""
    rng = np.random.default_rng(51 + want_V)
    for i in range(40):
        T, Z, R, Q, H, P, Y, di, z = case(rng, i)
        Qv = Q[:, :, None] * rng.uniform(0.3, 3, Y.shape[1] + 1)
        old, new = run(monkeypatch, T, Z, R, Qv, H, None, P, Y, di, 1 + i % 3, 1e-10, 1e-6, want_V, True, False, want_decomp=i % 7 == 0)
        for key, x in old.items():
            if x is not None and np.ndim(x):
                assert np.max(np.abs(new[key] - x)) <= 1e-8 * max(1.0, np.max(np.abs(x))), key
