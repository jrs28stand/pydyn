"""Identification solves its Lyapunov equations as Dynare does (lyapunov_symm.m), not with scipy's solve_discrete_lyapunov."""
import numpy as np
import pytest

from pydyn import identification as ide
from pydyn import kalman


def _stable(n=6, seed=1):
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((n, n))
    return 0.9 * a / max(abs(np.linalg.eigvals(a)))


def test_lyap_is_lyapunov_symm_and_solves_the_equation():
    A = _stable()
    Q = np.eye(6) + 0.1
    X = ide._lyap(A, Q)
    np.testing.assert_array_equal(X, kalman.lyapunov_symm(A, Q, 1 + 1e-6, 1e-15))
    np.testing.assert_allclose(X, A @ X @ A.T + Q, rtol=1e-12, atol=1e-12)


def test_unit_root_is_projected_out_not_an_error():
    """lyapunov_symm.m drops the roots above 2 - qz_criterium; scipy's solver returns garbage or raises for them."""
    A = np.diag([1.0, 0.5, 0.3])
    A[0, 1] = 0.2
    Q = np.eye(3)
    X = ide._lyap(A, Q)
    assert np.all(np.isfinite(X)) and np.allclose(X, X.T)
    np.testing.assert_array_equal(X, kalman.lyapunov_symm(A, Q, 1 + 1e-6, 1e-15))


def test_schur_factor_is_reused_with_the_same_result(monkeypatch):
    A = _stable(8, 3)
    calls = []
    real = kalman._schur_unit_first
    monkeypatch.setattr(kalman, "_schur_unit_first", lambda *a, **k: (calls.append(1), real(*a, **k))[1])
    solve = ide._lyap_solver(A)
    out = [solve(np.eye(8) * (i + 1)) for i in range(5)]
    assert len(calls) == 1                                     # one Schur decomposition for five right-hand sides
    for i, X in enumerate(out):
        np.testing.assert_allclose(X, ide._lyap(A, np.eye(8) * (i + 1)), rtol=1e-13, atol=1e-13)
