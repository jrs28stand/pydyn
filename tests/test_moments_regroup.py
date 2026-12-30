"""Theoretical moments in another order of the same sums (default mode) against PYDYN_REGROUP=0."""
import importlib
import itertools

import numpy as np
import pytest

from pydyn import reflapack

M = importlib.import_module("pydyn.moments")


@pytest.mark.parametrize("nx,m", [(1, 3), (3, 0), (4, 20)])
def test_kronecker_doubling(nx, m):
    """_disclyap_kron3 against disclyap_fast and a long double doubling."""
    rs = np.random.RandomState(nx + m)
    H = rs.standard_normal((nx, nx))
    H *= 0.9 / np.abs(np.linalg.eigvals(H)).max()
    n = m + nx ** 3
    A = np.zeros((n, n))
    A[:m, :m] = np.triu(rs.standard_normal((m, m)), 1) * 0.1 + np.diag(rs.uniform(-.8, .8, m))
    A[:m, m:] = 0.05 * rs.standard_normal((m, n - m))
    A[m:, m:] = np.kron(H, np.kron(H, H))
    Q = rs.standard_normal((n, n))
    V = Q @ Q.T / n
    with reflapack.octave_exact(False):
        old, e0 = M.disclyap_fast(A, V)
        new, e1 = M._disclyap_kron3(A, H, V)
    assert not e0 and not e1
    L = np.longdouble
    P, G = V.astype(L), A.astype(L)
    for _ in range(12):
        P, G = P + G @ P @ G.T, G @ G
    ref = (P + P.T) / 2
    scale = np.abs(ref).max()
    assert np.abs(new - ref).max() <= max(2 * np.abs(old - ref).max(), 1e-13 * scale)


def test_conditional_variance_decomposition(monkeypatch):
    rs = np.random.RandomState(2)
    n, nx, ne = 9, 4, 3
    hx = rs.standard_normal((nx, nx))
    hx *= 0.95 / np.abs(np.linalg.eigvals(hx)).max()
    ov, sv = rs.permutation(n), rs.permutation(n)[:nx]
    ghx = rs.standard_normal((n, nx))
    ghx[np.argsort(ov)[sv]] = hx
    dr = dict(order_var=ov, inv_order_var=np.argsort(ov), state_var=sv, ghx=ghx, ghu=rs.standard_normal((n, ne)), ys=np.zeros(n))

    class R:
        pass
    r = R()
    r.n, r.nexo, r.ghx, r.ghu, r.order_var, r.index_states = n, ne, ghx, dr["ghu"], ov, np.argsort(ov)[sv]
    monkeypatch.setattr(M, "_Rules", R)

    class Model:
        Sigma_e = np.diag([1.0, 0.25, 0.0])
    res = []
    for flag in "01":
        monkeypatch.setenv("PYDYN_REGROUP", flag)
        with reflapack.octave_exact(False), np.errstate(all="ignore"):
            res.append(M.conditional_variance_decomposition(Model(), r, [1, 2, 8, 40], np.arange(n), H=np.zeros((0, 0)),
                                                            varobs_id=np.array([], int))[0])
    np.testing.assert_allclose(res[1], res[0], rtol=0, atol=1e-13)


@pytest.mark.parametrize("nx,nu", [(3, 2), (4, 1)])
def test_pruned_order3(monkeypatch, nx, nu):
    rs = np.random.RandomState(7 + nx)
    n = nx + 3
    ov, sv = np.arange(n), np.arange(nx)
    s = lambda m, sc: sc * rs.standard_normal((n, m))       # noqa: E731
    ghx = s(nx, 1.0)
    ghx[:nx] *= 0.9 / np.abs(np.linalg.eigvals(ghx[:nx])).max()
    dr = dict(ghxx=s(nx * nx, .05), ghuu=s(nu * nu, .05), ghxu=s(nx * nu, .05), ghs2=s(1, .01), ghxxx=s(nx ** 3, .01),
              ghxxu=s(nx * nx * nu, .01), ghxuu=s(nx * nu * nu, .01), ghuuu=s(nu ** 3, .01), ghxss=s(nx, .01), ghuss=s(nu, .01))
    for k, shape in (("ghxx", (nx, nx)), ("ghuu", (nu, nu)), ("ghxxx", (nx,) * 3), ("ghuuu", (nu,) * 3)):      # second derivatives commute
        t = dr[k].reshape((n,) + shape)
        axes = list(itertools.permutations(range(1, len(shape) + 1)))
        dr[k] = (sum(t.transpose((0,) + a) for a in axes) / len(axes)).reshape(n, -1)

    class R:
        pass
    r = R()
    r.dr, r.nspred, r.nexo, r.ghx, r.ghu, r.ys = dr, nx, nu, ghx, s(nu, 1.0), np.zeros(n)
    r.index_states, r.inv_order_var, r.order_var = sv, ov, ov
    Sigma = np.diag(rs.uniform(0.5, 1.0, nu))
    o = dict(ar=3, qz_criterium=1 + 1e-6, lyapunov_complex_threshold=1e-15, lyapunov_doubling_tol=1e-16)
    res = []
    for flag in "01":
        monkeypatch.setenv("PYDYN_REGROUP", flag)
        with reflapack.octave_exact(False):
            E, V, C, Ci = M._pruned_order3(r, Sigma, np.arange(n), o)
        res.append([E, V, C] + Ci)
    for a, b in zip(*res):
        np.testing.assert_allclose(b, a, rtol=0, atol=1e-12 * max(1.0, np.abs(a).max()))


def test_conditional_forecast_shock_paths(monkeypatch):
    from pydyn import forecast as F
    rs = np.random.RandomState(5)
    n, nx, ne, H, cL, nd = 9, 3, 3, 12, 5, 400
    T = np.zeros((n, n))
    T[:, [1, 4, 6]] = 0.4 * rs.standard_normal((n, nx))
    R = rs.standard_normal((n, ne))
    mv = np.zeros((2, n))
    mv[0, 2] = mv[1, 5] = 1
    mu = np.zeros((ne, 2))
    mu[0, 0] = mu[2, 1] = 1
    mc = rs.standard_normal((2, cL))
    mc[1, 3] = np.nan
    shocks, f0 = rs.standard_normal((nd, ne, H)), rs.standard_normal(n)
    res = []
    for flag in "01":
        monkeypatch.setenv("PYDYN_REGROUP", flag)
        with reflapack.octave_exact(False):
            res.append(F._get_shock_paths(cL, H, mc, shocks.copy(), f0, T, R, mv, mu))
    for a, b in zip(*res):
        assert a.shape == b.shape
        np.testing.assert_allclose(b, a, rtol=0, atol=1e-12 * np.abs(a).max())
