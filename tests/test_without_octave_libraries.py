"""Machines without the reference BLAS/LAPACK, FFTW or a ``libm.so.6`` (macOS, Windows, a bare Linux)."""
import ctypes

import numpy as np
import pytest

from pydyn import reflapack as rl
from pydyn.semistructural import kde


@pytest.mark.parametrize("p", [0, 1, 2, 3])
def test_chol_without_the_libraries(monkeypatch, p):
    A = np.array([[4.0, 1.0, 0.5], [1.0, 3.0, 0.2], [0.5, 0.2, 2.0]])
    if p:
        A[p - 1, p - 1] = -1.0
    want = rl.chol(A) if rl.available() else None
    monkeypatch.setattr(rl, "_LIBS", False)
    R, q = rl.chol(A)
    assert q == p
    k = p - 1 if p else 3
    np.testing.assert_allclose(R.T @ R, A[:k, :k], atol=1e-14)
    if want is not None:
        assert want[1] == p
        np.testing.assert_allclose(R, want[0], atol=1e-14)


def test_no_fftw(monkeypatch):
    def none(name, *a, **k):
        assert name is not None                       # CDLL(None) is the running program, without FFTW's functions
        raise OSError(name)
    monkeypatch.setattr(kde, "_lib", None)
    monkeypatch.setattr(ctypes.util, "find_library", lambda n: None)
    monkeypatch.setattr(ctypes, "CDLL", none)
    assert kde.fftw() is None
    assert kde.kernel_density_estimate(np.arange(5.0), 0.3) is None
