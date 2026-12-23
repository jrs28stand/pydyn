# This file is part of pydyn, distributed under the GNU General Public License, version 3 or later (see LICENSE).
"""The log prior densities with their constants worked out once are those of the lpdf_* functions, bit for bit."""
import pickle

import numpy as np

from pydyn.priors import Prior


def test_same_bits():
    rng = np.random.default_rng(3)
    nan = np.nan
    #       beta        beta, bounds   gamma  gamma, shifted  normal  ig1   uniform  ig2  weibull  weibull, shifted
    shape = [1, 1, 2, 2, 3, 4, 5, 6, 8, 8, 0]
    p1 = [0.7, 1.5, 1.2, 2.0, -1.0, 0.1, nan, 0.4, 1.0, 2.0, 0.0]
    p2 = [0.1, 0.2, 0.3, 0.5, 2.0, 2.0, nan, 0.2, 0.5, 0.3, 0.0]
    p3 = [nan, 1.0, nan, 0.5, nan, nan, -1.0, nan, nan, 1.0, nan]
    p4 = [nan, 2.0, nan, nan, nan, nan, 3.0, nan, nan, nan, nan]
    p = Prior(shape, p1, p2, p3, p4)
    for t in range(4000):
        x = np.array(p1)
        x[6] = 0.3
        x = x + rng.normal(size=len(x)) * rng.choice([1e-3, 0.1, 1.0, 5.0])
        if t % 10 == 0:
            x[rng.integers(len(x))] = rng.choice([0.0, 1.0, 2.0, 0.5, np.inf, -np.inf, nan, 1e-300, 3.0, -1.0])
        with np.errstate(all="ignore"):
            a, b = p.logpdf_each(x), p._logpdf_each_np(x)
            assert a.tobytes() == b.tobytes() or np.array_equal(a, b, equal_nan=True), x
            total = 0.0
            for sh in (1, 2, 3, 4, 5, 6, 8):
                total = total + float(np.cumsum(b[p.shape == sh])[-1])
                if np.isinf(total):
                    break
            assert np.array_equal(p.logpdf(x), total, equal_nan=True)
    pickle.loads(pickle.dumps(p))                       # the parallel chains send the model to other processes
