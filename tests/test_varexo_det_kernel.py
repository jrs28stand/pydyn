# This file is part of pydyn, distributed under the GNU General Public License, version 3 or later (see LICENSE).
"""The compiled forecast paths with varexo_det (orders 1 and 2) are those of the Python recursion, bit for bit."""
from types import SimpleNamespace

import numpy as np
import pytest

from pydyn import _ckernel, varexo_det


@pytest.mark.skipif(_ckernel.lib() is None, reason="no compiled kernels")
@pytest.mark.parametrize("order", [1, 2])
def test_same_bits(order):
    rng = np.random.default_rng(5)
    for trial in range(60):
        nstatic, npred, nboth, nfwrd = rng.integers(0, 4, 4)
        n = nstatic + npred + nboth + nfwrd
        if n == 0:
            continue
        ns, nu, nd, L, T = npred + nboth, rng.integers(0, 4), rng.integers(1, 4), rng.integers(0, 6), None
        T = max(1, L) + rng.integers(0, 4)

        def m(k, lay=None):
            A = rng.normal(size=(n, k)) * 0.2
            return np.asfortranarray(A) if (trial % 2 if lay is None else lay) else A
        lli = np.ones((n, 3))
        lli[:nstatic, [0, 2]] = 0
        lli[nstatic:nstatic + npred, 2] = 0
        lli[n - nfwrd:, 0] = 0
        ov = np.arange(n)
        dr = dict(order_var=ov, ys=rng.normal(size=n), exo_det_length=L, ghx=m(ns), ghu=m(nu), ghs2=rng.normal(size=n), ghxx=m(ns * ns),
                  ghuu=m(nu * nu), ghxu=m(ns * nu), ghud=[m(nd) for _ in range(L)], ghxud=[m(ns * nd) for _ in range(L)],
                  ghuud=[m(nu * nd) for _ in range(L)], ghudud={(k, j): m(nd * nd) for j in range(L) for k in range(j + 1)})
        model = SimpleNamespace(lead_lag_incidence=lli, n_endo=n, exo_det_steady=lambda nd=nd: np.full(nd, 0.1))
        ex, exd = rng.normal(size=(3, T, nu)), rng.normal(size=(T + 1, nd))
        y0 = rng.normal(size=n)
        a = varexo_det.simulate_paths(model, dr, ex, exd, y0=y0, order=order)
        b = [varexo_det._simulate_py(dr, e, exd - 0.1, slice(nstatic, nstatic + ns), y0, order) for e in ex]
        assert a.tobytes() == np.array(b).tobytes(), trial
