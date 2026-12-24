"""pydyn/_simfold.py (another order of the same sums, default mode) against the loops of simulate.py (PYDYN_REGROUP=0)."""
import numpy as np
import pytest

from pydyn import _ckernel, reflapack
from pydyn.simulate import irf, simulate_batch

pytestmark = pytest.mark.skipif(_ckernel.lib() is None, reason="no compiled kernels")


def rule(rs, n, nx, ne, order=3):
    sv, ov = rs.permutation(n)[:nx], rs.permutation(n)
    s = lambda m, sc: sc * rs.standard_normal((n, m))       # noqa: E731
    ghx = s(nx, 1.0)
    if nx:
        ghx *= 0.9 / max(np.abs(np.linalg.eigvals(ghx[np.argsort(ov)[sv]])).max(), 1e-9)
    return dict(ys=rs.standard_normal(n), order_var=ov, state_var=sv, ghx=ghx, ghu=s(ne, 1), ghxx=s(nx * nx, .02),
                ghuu=s(ne * ne, .02), ghxu=s(nx * ne, .02), ghs2=s(1, .01).ravel(), ghxxx=s(nx ** 3, .001),
                ghxxu=s(nx * nx * ne, .001), ghxuu=s(nx * ne * ne, .001), ghuuu=s(ne ** 3, .001), ghxss=s(nx, .01),
                ghuss=s(ne, .01), order=order)


def both(monkeypatch, *args, **kw):
    res = []
    for flag in "01":
        monkeypatch.setenv("PYDYN_REGROUP", flag)
        with reflapack.octave_exact(False):
            res.append(simulate_batch(*args, **kw))
    return res


@pytest.mark.parametrize("n,nx,ne,T,R", [(8, 3, 2, 600, 3), (5, 1, 1, 600, 1), (20, 9, 4, 140, 100), (6, 0, 2, 600, 2), (30, 5, 3, 2, 4)])
@pytest.mark.parametrize("order,pruning", [(2, False), (2, True), (3, False), (3, True)])
def test_against_loops(monkeypatch, n, nx, ne, T, R, order, pruning):
    rs = np.random.RandomState(n + T)
    dr = rule(rs, n, nx, ne)
    sh = 0.1 * rs.standard_normal((R, T, ne))
    y0 = dr["ys"] + 0.05 * rs.standard_normal(n)
    old, new = both(monkeypatch, dr, sh, order=order, pruning=pruning, y0=y0)
    assert np.max(np.abs(new - old)) <= 1e-13 * max(1.0, np.abs(old).max())


@pytest.mark.parametrize("order,pruning", [(2, False), (2, True), (3, False), (3, True)])
def test_non_finite_paths_are_the_loops(monkeypatch, order, pruning):
    rs = np.random.RandomState(3)
    dr = rule(rs, 6, 3, 2)
    sh = 0.1 * rs.standard_normal((2, 600, 2))
    sh[1, 5, 0] = np.nan
    sh[0, 7, 1] = 1e200
    with np.errstate(all="ignore"):
        old, new = both(monkeypatch, dr, sh, order=order, pruning=pruning)
    np.testing.assert_array_equal(old, new)


def test_irf_many_replications(monkeypatch):
    rs = np.random.RandomState(4)
    dr = rule(rs, 14, 8, 2, order=2)
    draws = rs.standard_normal((140, 2, 60))
    res = []
    for flag in "01":
        monkeypatch.setenv("PYDYN_REGROUP", flag)
        with reflapack.octave_exact(False):
            res.append(irf(dr, np.array([0.1, 0.0]), Sigma_e=0.01 * np.eye(2), order=2, pruning=True, draws=draws))
    assert np.max(np.abs(res[0] - res[1])) <= 1e-13
