"""The symmetric matrix chol_upper factorises: the same bits as from two calls of numpy.triu."""
import numpy as np

from pydyn.semistructural import numerics


def test_symmetric_from_upper():
    rng = np.random.default_rng(0)
    for case in range(300):
        n = int(rng.integers(1, 9))
        A = rng.normal(size=(n, n))
        A[rng.random((n, n)) < 0.2] = -0.0
        A[rng.random((n, n)) < 0.05] = np.nan
        if case % 2:
            A = np.asfortranarray(A)
        old = np.triu(A) + np.triu(A, 1).T
        new = numerics._symmetric_from_upper(A)
        assert old.tobytes() == new.tobytes() and old.flags.c_contiguous == new.flags.c_contiguous
