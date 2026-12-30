"""The blocked LU factorisation of large matrices in Octave mode (``_ckernels/octave_la.c``) has the bits of the reference dgetrf."""
import ctypes

import numpy as np
import pytest

from pydyn import _ckernel as ck
from pydyn import reflapack as rl

pytestmark = pytest.mark.skipif(ck.lib() is None or not rl.available(), reason="compiled kernels or the reference LAPACK unavailable")


def factor(A, blocked):
    L = ck.lib()
    if not ck._lyap_ready[0]:
        ck._set_lapack(L, rl._LIBS[1])
    F, ip = np.array(A, order="F"), np.zeros(len(A), np.int32)
    vp = ctypes.c_void_p
    return F, ip, L.pydyn_oct_getrf(len(A), vp(F.ctypes.data), vp(ip.ctypes.data), blocked)


def test_same_bits():
    rng = np.random.default_rng(0)
    for k, n in enumerate([1, 5, 63, 64, 65, 80, 127, 128, 129, 143, 145, 192, 200, 257, 300, 401, 130, 131, 132, 133]):
        for kind in range(6):
            A = rng.normal(size=(n, n))
            if kind == 1:
                A[rng.random((n, n)) < 0.9] = 0.0                              # many zeros, exact ties of the pivot
                A += np.diag(rng.choice([1.0, -1.0, 0.5], n))
            elif kind == 2:                                                    # stacked system: a band, zeros of both signs
                A = np.where(np.abs(np.subtract.outer(np.arange(n), np.arange(n))) < 9, A, -0.0)
            elif kind == 3:
                A = np.round(2 * A)
            elif kind == 4 and n > 3:
                A[:, n // 2] = 0.0                                             # singular
            elif kind == 5:
                A = A * 10.0 ** rng.integers(-150, 150, (n, 1))
                A[rng.integers(n), rng.integers(n)] = [np.nan, np.inf][k % 2]
            (F, p, i), (G, q, j) = factor(A, 0), factor(A, 1)
            assert i == j and np.array_equal(p, q), (n, kind)
            nan = np.isnan(F)
            assert np.array_equal(nan, np.isnan(G)) and np.where(nan, 0, F).tobytes() == np.where(nan, 0, G).tobytes(), (n, kind)
