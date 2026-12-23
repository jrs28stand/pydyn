# This file is part of pydyn, distributed under the GNU General Public License, version 3 or later (see LICENSE).
"""The compiled second-order path of the state variables (start of the nonlinear filters) is the Python recursion, bit for bit."""
import numpy as np
import pytest

from pydyn import _ckernel
from pydyn.nonlinear_estimation import _state_path


@pytest.mark.skipif(_ckernel.lib() is None, reason="no compiled kernels")
@pytest.mark.parametrize("pruning", [False, True])
def test_same_bits(pruning):
    rng = np.random.default_rng(2)
    for trial in range(40):
        ns, q = rng.integers(1, 7), rng.integers(1, 5)

        def m(k):
            A = rng.normal(size=(ns, k)) * 0.15
            return np.asfortranarray(A) if trial % 2 else A
        a = (m(ns), m(q), m(ns * ns), m(q * q), m(ns * q), rng.normal(size=ns), rng.normal(size=ns), rng.normal(size=ns),
             rng.normal(size=(60, q)), pruning)
        with np.errstate(all="ignore"):
            x, y = _state_path(*a), _state_path(*a, compiled=False)
        assert x.flags.c_contiguous and np.array_equal(x, y, equal_nan=True), trial
