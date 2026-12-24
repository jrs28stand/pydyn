"""The univariate filter with analytic derivatives in C (_ckernels/regroup.c) against the Python code."""
import numpy as np
import pytest

from pydyn import _ckernel as ck
from pydyn import analytic_derivation as ad
from pydyn import analytic_hessian as ah

pytestmark = pytest.mark.skipif(ck.lib() is None or ck.lib().pydyn_rg_level(-1) == 0, reason="no compiled kernels")


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("full", [True, False])
def test_univariate_filter_with_derivatives(full, monkeypatch):
    rng, used, steady = np.random.default_rng(3), 0, 0
    for i in range(120):
        n, k, smpl = int(rng.integers(1, 9)), int(rng.integers(1, 6)), int(rng.integers(1, 50))
        pp = int(rng.integers(1, min(4, n) + 1))
        nc, nv = k * (k + 1) // 2, n * (n + 1) // 2
        A = rng.normal(size=(n, n))
        T = A * 0.8 / np.max(np.abs(np.linalg.eigvals(A)))
        R = rng.normal(size=(n, pp + 1))
        g = lambda *s: 0.1 * rng.normal(size=s)                  # noqa: E731

        def sy(m, *r):
            x = g(m, m, *r)
            return x + np.swapaxes(x, 0, 1)
        z, first = rng.choice(n, pp, replace=False), lambda x: np.moveaxis(x, -1, 0)
        D = dict(k=k, DT=g(n, n, k), DYss=g(n, k), DOm=sy(n, k), DH=g(pp, k), DP=sy(n, k))
        if full:
            y2, h2 = g(n, k, k), g(pp, k, k)
            D.update(D2T=g(n * n, nc), D2Yss=y2 + y2.transpose(0, 2, 1), D2Om=g(nv, nc), D2H=h2 + h2.transpose(0, 2, 1), D2P=g(nv, nc))
        else:
            D = {key: x if key == "k" else x.T.copy() if x.ndim == 2 else first(x) for key, x in D.items()}
        H1 = rng.uniform(0.1, 1, pp) * (i % 2)
        args = (rng.normal(size=(pp, smpl)), rng.normal(size=n), 2 * np.eye(n), T, R @ R.T, H1, z, False, D, 1e-10, [1e-6, 1e-1][i % 2],
                int(rng.integers(0, 6)), bool(i % 3))
        f, out = ah.univariate_filter_full if full else ad.univariate_filter, []
        for r in "01":
            monkeypatch.setenv("PYDYN_REGROUP", r)
            out.append(f(*args))
        used += ck.ad_univariate(*args[:7], D, *args[9:12], lambda: args[12], full) is not None
        for a, b in zip(*out):
            assert np.allclose(a, b, rtol=1e-8, atol=1e-8 * (1 + np.max(np.abs(a)))), i
    assert used > 100
