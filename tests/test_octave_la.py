"""rcond/det/inv as Octave 8.4 computes them (pydyn.octave_la, pydyn/_ckernels/octave_la.c): bit for bit with Octave."""
import ctypes
import json
from pathlib import Path

import numpy as np
import pytest

from pydyn import _ckernel, kalman
from pydyn import octave_la as ola

CASES = json.loads((Path(__file__).parent / "data" / "octave_la_fixtures.json").read_text())["cases"]


def _f(h):
    return float.fromhex(h)


def _arr(c, key, n):
    return np.array([_f(h) for h in key], float).reshape(n, n)


@pytest.mark.parametrize("shared", [True, False])
def test_matches_octave_bits(shared):
    for c in CASES:
        n = c["n"]
        F = _arr(c, c["F"], n)
        ref = c["shared" if shared else "indep"]
        rc, det, iF = ola.inv_det_rcond(F, True, shared)
        assert rc == _f(ref["rcond"])
        assert det == _f(ref["det"])
        X = _arr(c, ref["inv"], n)
        if rc == 0.0:
            assert iF is None and np.isinf(X).all()
        else:
            assert np.array_equal(iF, X)


@pytest.mark.skipif(_ckernel.lib() is None, reason="no C compiler")
@pytest.mark.parametrize("shared", [1, 0])
def test_c_equals_python(shared):
    L = _ckernel.lib()
    f = L.pydyn_ola_inv_det_rcond
    f.restype = ctypes.c_int
    f.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    rng = np.random.default_rng(3)
    mats = [np.array(_arr(c, c["F"], c["n"])) for c in CASES]
    for n in (2, 3, 5, 8):                                  # more matrices: symmetric PD, ill conditioned, general, triangular
        for _ in range(60):
            A = rng.normal(size=(n, n)) * 10.0 ** rng.uniform(-3, 3)
            S = A @ A.T
            S = np.tril(S) + np.tril(S, -1).T
            u = rng.normal(size=(n, 1))
            mats += [A, S, S + 1e-13 * np.abs(S).max() * (u @ u.T), np.diag(np.abs(np.diag(A)) + 1e-3), np.triu(A) + np.eye(n)]
    for M in mats:
        n = M.shape[0]
        Fc = np.asfortranarray(M)
        X = np.zeros((n, n), order="F")
        rc, dt = ctypes.c_double(), ctypes.c_double()
        r = f(n, Fc.ctypes.data, 1, shared, ctypes.byref(rc), ctypes.byref(dt), X.ctypes.data)
        prc, pdt, pX = ola.inv_det_rcond(M, True, bool(shared))
        assert rc.value == prc and dt.value == pdt
        assert (r == 0 and pX is None) or (r == 1 and np.array_equal(X, pX))


def test_forecast_error_inverse_follows_octave():
    S = np.array([[2.0, 0.5], [0.5, 1.0]])
    logdet, iS = kalman._forecast_error_inverse(S, 1e-10, False)
    rc, det, X = ola.inv_det_rcond(S, True, True)
    assert logdet == np.log(det) and np.array_equal(iS, X)
    # a nearly singular, asymmetric 2 x 2 (the shape of fs2000_10's evaluation 677): the LU determinant, not a*d - b*c
