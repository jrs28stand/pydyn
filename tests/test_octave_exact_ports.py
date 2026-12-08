"""Ports whose arithmetic must follow Dynare's MATLAB code step by step (checked bit for bit against Octave in the acceptance
runs): csolve.m, dprior density, residual functions from the preprocessor's m-files, the trust-region solver."""
import numpy as np
import pytest

from pydyn import csolve as cs
from pydyn import resid_m


def test_csolve_scalar_newton_converges():
    f = lambda c: np.array([c[0] ** 2 - 2.0])
    x, rc = cs.csolve(f, np.array([1.0]), None, 1e-12, 100)
    assert rc == 0 and abs(x[0] - 2 ** 0.5) < 1e-10


def test_csolve_reports_iteration_limit():
    f = lambda c: np.array([np.exp(c[0]) + 1.0])
    x, rc = cs.csolve(f, np.array([1.0]), None, 1e-12, 3, randn=lambda k: np.ones(k))
    assert rc != 0


def test_csolve_numerical_jacobian_uses_forward_difference_1e6():
    calls = []

    def f(c):
        calls.append(float(c[0]))
        return np.array([c[0] - 3.0])
    cs.csolve(f, np.array([1.0]), None, 1e-8, 5)
    assert any(abs(c - (1.0 + 1e-6)) < 1e-15 for c in calls)


def test_resid_m_keeps_the_association_of_the_temporary_terms():
    # T(2) = A*(B*C) must stay a product of the previous temporary term, not be flattened to (A*B)*C as the JSON text prints it
    tt = "T(1) = y(1)*y(2);\nT(2) = params(1)*T(1);\n"
    resid = "residual(1) = T(2)/params(2)-y(3)^2;\n"
    lines, values = resid_m.translate(tt, resid, 1)
    assert lines == ["    _rt1 = y[0]*y[1]", "    _rt2 = params[0]*_rt1"]
    assert values == ["(_rt2/params[1]-y[2]**2.0)"]


def test_resid_m_rejects_unknown_functions():
    assert resid_m.translate("", "residual = zeros(1, 1);\nresidual(1) = foo(y(1));\n", 1) is None


def test_prior_density_is_the_same_density_as_logpdf_in_other_arithmetic():
    from pydyn.priors import Prior
    p = Prior([5, 3, 2, 1, 4], [np.nan, 0.5, 2.0, 0.4, 0.3], [np.nan, 0.1, 1.0, 0.2, 2.0], [0.0, 0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0, 1.0])
    x = np.array([0.4, 0.5, 1.7, 0.5, 0.6])
    assert abs(p.density(x) - p.logpdf(x)) < 1e-12
    assert p.density(np.array([2.0, 0.5, 1.7, 0.5, 0.6])) == -np.inf


def test_posterior_moments_octave_mode_sums_sequentially():
    from pydyn import reflapack as rl
    from pydyn.posterior import posterior_moments
    x = np.random.default_rng(3).normal(size=1000) * 1e3 + 1e8
    old = rl.exact()
    rl.set_exact(True)
    try:
        m = posterior_moments(x)
    finally:
        rl.set_exact(old)
    xs = np.sort(x)
    acc = 0.0
    for v in xs:
        acc += v
    assert m["mean"] == acc / x.size


def test_mldivide_singular_spd_matrix_falls_back_to_lu_like_octave():
    """mr_hessian.m of fs2000_ML (check_variable_dimensions), 6th call: ``ihh = A' * (hh_mat \\ A)`` with a symmetric positive definite
    ``hh_mat`` of rcond 8e-17.  Octave 8.4 warns twice and returns the LU solution (the Cholesky factor is dropped once its condition
    estimate says singular); ``ihh`` below is Octave's, bit for bit."""
    import os
    import warnings
    from pydyn import reflapack as rl
    if not rl.available():
        pytest.skip("reference LAPACK not available")
    d = np.load(os.path.join(os.path.dirname(__file__), "data", "octave_singular_spd_solve.npz"))
    old = rl.exact()
    rl.set_exact(True)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ihh = rl.mtimes(d["A"], rl.mldivide(d["hh"], d["A"]), ta=True)
    finally:
        rl.set_exact(old)
    assert np.array_equal(ihh, d["ihh"])


def test_resid_m_leaves_comparisons_to_the_json_translator():
    """A chained comparison is evaluated left to right in MATLAB, not as Python's conjunction: the translation is refused (None)."""
    from pydyn import resid_m
    tt = "function [T_order, T] = static_resid_tt(T_order, T, y, x, params)\nend\n"
    res = "function residual = static_resid(T, y, x, params, T_flag)\nresidual = NaN(1, 1);\nresidual(1) = y(1)-((params(2) < params(1)) < 2);\nend\n"
    assert resid_m.translate(tt, res, 1) is None
