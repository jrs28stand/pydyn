"""The compiled loop of discretionary_policy_engine (default mode) against the Python loop, bit for bit."""
import numpy as np
import pytest

from pydyn import _ckernel, optimal_policy as OP, reflapack

pytestmark = pytest.mark.skipif(_ckernel.lib() is None, reason="no compiled kernels")


def _problem(rng):
    n, m, k = int(rng.integers(2, 25)), int(rng.integers(1, 4)), int(rng.integers(1, 4))
    ny, endo = n, n + m
    AAlag = np.where(rng.random((ny, endo)) < 0.2, rng.normal(0, 0.4, (ny, endo)), 0.0)
    AA0 = rng.normal(0, 0.1, (ny, endo))
    AA0[:, :ny] += np.eye(ny)
    AAlead = np.where(rng.random((ny, endo)) < 0.2, rng.normal(0, 0.4, (ny, endo)), 0.0)
    if rng.random() < 0.5:
        AAlag[:, ny:] = 0.0                     # no lagged instrument: no auxiliary variable
    aux = int(np.any(AAlag[:, ny:] != 0, axis=0).sum())
    BB = rng.normal(0, 1, (ny, k))
    L = rng.normal(0, 1, (endo, endo))
    W = L @ L.T / endo
    instr = np.arange(ny, endo)
    return (AAlag, AA0, AAlead, BB, W, instr, 0.99), aux


def test_compiled_equals_python(monkeypatch):
    if reflapack.exact():
        pytest.skip("Octave mode has its own loop")
    rng = np.random.default_rng(3)
    codes, used = {}, 0
    real = _ckernel.discretion
    for case in range(150):
        args, _ = _problem(rng)
        maxit = 8 if case % 10 == 0 else 60
        try:
            monkeypatch.setattr(_ckernel, "discretion", lambda *a: None)
            python = OP.discretionary_policy_engine(*args, maxit=maxit)
        except np.linalg.LinAlgError:
            continue
        def compiled_call(*a):
            nonlocal used
            out = real(*a)
            used += out is not None
            return out
        monkeypatch.setattr(_ckernel, "discretion", compiled_call)
        compiled = OP.discretionary_policy_engine(*args, maxit=maxit)
        assert python[2:] == compiled[2:], case
        codes[python[2]] = codes.get(python[2], 0) + 1
        if python[2] == 0:
            np.testing.assert_array_equal(python[0], compiled[0])
            np.testing.assert_array_equal(python[1], compiled[1])
    assert used > 90 and codes.get(0, 0) > 60 and len(codes) > 1, (used, codes)


@pytest.mark.parametrize("n", [21, 30])
def test_large_sylvester_fallback(n):
    """v = d + g v h with an explosive h (where doubling fails): Schur bases instead of an (n^2 x n^2) system."""
    from pydyn.optimal_policy import _sylvester_hessenberg_schur
    rng = np.random.default_rng(n)
    d, h = rng.normal(size=(n, n)), rng.normal(size=(n, n)) / 3
    g = 0.99 * h.T
    v = _sylvester_hessenberg_schur(d, g, h)
    np.testing.assert_allclose(v, d + g @ v @ h, atol=1e-9 * np.abs(v).max())
    K = np.eye(n * n) - np.kron(h.T, g)
    np.testing.assert_allclose(v.ravel(order="F"), np.linalg.solve(K, d.ravel(order="F")), rtol=1e-6, atol=1e-8 * np.abs(v).max())
