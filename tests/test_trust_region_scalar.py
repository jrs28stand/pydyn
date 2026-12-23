# This file is part of pydyn, distributed under the GNU General Public License, version 3 or later (see LICENSE).
"""The float version of trust_region.m for blocks of one equation gives the bits of the general code."""
import numpy as np
import pytest
from scipy import sparse

from pydyn import reflapack, steady

F = [lambda x, c: (x ** 3 - c, 3 * x ** 2), lambda x, c: (np.exp(x) - c, np.exp(x)), lambda x, c: (np.log(x) - c, 1 / x),
     lambda x, c: (np.arctan(x) - 0.01 * c, 1 / (1 + x * x)), lambda x, c: (x * x + 1 + c * c, 2 * x), lambda x, c: (c * x - 1, c),
     lambda x, c: (np.sin(x) - 0.2 * c, np.cos(x)), lambda x, c: (np.sqrt(x) - c, 0.5 / np.sqrt(x)), lambda x, c: (x ** 2, 2 * x)]


@pytest.mark.parametrize("octave", [False, True])
@pytest.mark.parametrize("sp", [False, True])
def test_same_bits(octave, sp, monkeypatch):
    if octave and not reflapack.available():
        pytest.skip("no reference LAPACK")
    rng = np.random.default_rng(1)
    real, used = steady._trust_region_1, [0, 0]

    def general(*a, **k):
        raise steady._General

    def counted(*a, **k):
        used[1] += 1
        r = real(*a, **k)
        used[0] += 1
        return r
    was = reflapack.exact()
    reflapack.set_exact(octave)
    try:
        _compare(rng, counted, general, sp, monkeypatch)
    finally:
        reflapack.set_exact(was)
    assert used[0] > 500


def _compare(rng, counted, general, sp, monkeypatch):
    with np.errstate(all="ignore"):
        for t in range(600):
            f, c = F[t % len(F)], float(rng.normal() * 3)
            x0 = rng.normal(size=3) * 10.0 ** rng.integers(-3, 4)
            if t % 37 == 0:
                x0[1] = 0.0

            def fun(x):
                r, d = f(x[1], c)
                J = np.array([[1.0, 0.0, 2.0], [0.0, 3.0, 0.0], [0.5, d, 1.0]])
                return np.array([x[0], x[1], r]), (sparse.csc_matrix(J) if sp else J)
            out = []
            for g in (counted, general):
                monkeypatch.setattr(steady, "_trust_region_1", g)
                out.append(steady._trust_region(fun, x0, np.array([2]), np.array([1]), 1e-10, 1e-12, 40, 1.0))
            (xa, ea, ia), (xb, eb, ib) = out
            assert (ea, ia) == (eb, ib) and xa.tobytes() == xb.tobytes(), (t, c, x0)
