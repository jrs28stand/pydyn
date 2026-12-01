"""Ports of Octave's fminunc, Dynare's cmaes and the reference-LAPACK eigensolver."""
import numpy as np
import pytest

from pydyn.cmaes import cmaes_minimize, octave_mod
from pydyn.fminunc import cholupdate, fminunc
from pydyn.lapack_ref import eigh_dsyev
from pydyn.octave_rng import OctaveRandom
from pydyn.refblas import gemm, gemv_n, norm2


def test_dsyev_decomposes():
    rng = np.random.default_rng(1)
    for n in (2, 5, 9):
        A = rng.standard_normal((n, n))
        A = A + A.T
        w, V = eigh_dsyev(A)
        assert np.all(np.diff(w) >= 0)
        assert np.allclose(V @ np.diag(w) @ V.T, A, atol=1e-12)
        assert np.allclose(V.T @ V, np.eye(n), atol=1e-12)


def test_refblas_kernels():
    rng = np.random.default_rng(2)
    A, B, x = rng.standard_normal((6, 4)), rng.standard_normal((4, 3)), rng.standard_normal(4)
    assert np.allclose(gemv_n(A, x), A @ x)
    assert np.allclose(gemm(A, B), A @ B)
    assert abs(norm2(x) - np.linalg.norm(x)) < 1e-14


def test_fminunc_rosenbrock():
    f = lambda x: 100 * (x[1] - x[0] ** 2) ** 2 + (1 - x[0]) ** 2
    x, fval, info, out = fminunc(f, np.array([-1.2, 1.0]), tol_fun=1e-12, tol_x=1e-10)
    assert np.allclose(x, [1, 1], atol=1e-4)
    assert out["funcCount"] > 0


def test_cholupdate():
    rng = np.random.default_rng(3)
    M = rng.standard_normal((4, 4))
    A = M @ M.T + 4 * np.eye(4)
    R = np.linalg.cholesky(A).T
    x = rng.standard_normal(4)
    R1 = cholupdate(R.copy(), x, "+")[0]
    assert np.allclose(R1.T @ R1, A + np.outer(x, x), atol=1e-10)


def test_octave_mod():
    assert octave_mod(7.0, 3.0) == 1.0
    assert octave_mod(-1.0, 3.0) == 2.0


def test_cmaes_reproducible_and_converges():
    f = lambda x: float(np.sum((x - np.array([1.0, -2.0, 0.5])) ** 2))
    b = np.array([[-5.0, 5.0]] * 3)
    r1 = cmaes_minimize(f, np.zeros(3), b, {}, OctaveRandom(7))
    r2 = cmaes_minimize(f, np.zeros(3), b, {}, OctaveRandom(7))
    assert np.array_equal(r1[0], r2[0])
    assert np.allclose(r1[0], [1, -2, 0.5], atol=1e-3)


def test_cholupdate_matches_qrupdate_arithmetic():
    """pydyn.fminunc.cholupdate equals libqrupdate's dch1up / dch1dn bit for bit (the arithmetic Octave's cholupdate runs):
    the downdate takes rho = sqrt(1 - rho*rho) and applies the rotations column by column."""
    import ctypes
    import ctypes.util
    import numpy as np
    from pydyn.fminunc import cholupdate
    name = ctypes.util.find_library("qrupdate")
    if name is None:
        pytest.skip("libqrupdate not installed")
    lib = ctypes.CDLL(name)
    P = lambda a: a.ctypes.data_as(ctypes.c_void_p)

    def ref(R, x, sign):
        n = R.shape[0]
        R = np.asfortranarray(R.copy()); u = x.copy(); w = np.zeros(n)
        nn = ctypes.c_int(n)
        if sign == "+":
            lib.dch1up_(ctypes.byref(nn), P(R), ctypes.byref(nn), P(u), P(w))
            return R, 0
        info = ctypes.c_int(0)
        lib.dch1dn_(ctypes.byref(nn), P(R), ctypes.byref(nn), P(u), P(w), ctypes.byref(info))
        return R, info.value

    rng = np.random.default_rng(1)
    for t in range(150):
        A = rng.standard_normal((4, 4))
        R = np.triu(np.linalg.cholesky(A @ A.T + 4 * np.eye(4)).T)
        x = rng.standard_normal(4) * (0.3 if t % 2 else 1.0)
        for sign in "+-":
            a, ea = cholupdate(R, x, sign)
            b, eb = ref(np.triu(R), x, sign)
            assert ea == eb
            if ea == 0:
                assert np.array_equal(a, np.triu(b))
