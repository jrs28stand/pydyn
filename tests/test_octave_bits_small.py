"""Two places where Octave's arithmetic differs from the obvious Python in the last bit (found with particle/dsge_base_Liu_West)."""
import math

import numpy as np

from pydyn import expr, reflapack
from pydyn.perfect_foresight import _get_power_deriv_vec


def test_get_power_deriv_lowers_the_exponent_one_step_at_a_time():
    x, p = 1.7, 0.00411                      # (p - 1) - 1 and p - 2 differ in the last bit here
    assert (p - 1) - 1 != p - 2
    want = x ** (p - 3) * p * (p - 1) * ((p - 1) - 1)
    assert expr._get_power_deriv(x, p, 3) == want
    assert _get_power_deriv_vec(np.array([x]), p, 3)[0] == want


def test_lgamma_is_the_c_library_s():
    cst = math.exp(reflapack.lgamma(2.0) - reflapack.lgamma(1.5))
    assert cst == 1.1283791670955126      # Octave 8.4 (glibc): exp(gammaln(2) - gammaln(1.5))
