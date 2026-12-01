# This file is part of pydyn. GPL-3.0-or-later (see LICENSE).
"""Cycle and logarithmic reduction (``dr=cycle_reduction`` / ``dr=logarithmic_reduction``): the numbers below are from Dynare 7.2's
mex files under Octave 8.4 (``cycle_reduction.mex``, ``logarithmic_reduction.mex``) and from ``stoch_simul`` runs of the RBC model
of tests/test_option_policy.py."""
import numpy as np
import pytest

import pydyn
from pydyn import ResultsError, option_policy as P
from pydyn.reduction import cycle_reduction, logarithmic_reduction
from test_option_policy import MOD

A0 = np.array([[0.3, -0.1, 0], [0.05, 0.2, 0.1], [0, 0.1, 0.25]])
A1 = -np.array([[2, 0.2, 0], [0.1, 2.2, 0.3], [0, 0.1, 1.9]])
A2 = np.array([[0.4, 0.1, 0], [0, 0.35, 0.05], [0.1, 0, 0.3]])


def _tridiagonal(n):
    """The problem of Dynare's tests/cyclereduction.m and logarithmicreduction.m."""
    A = np.eye(n)
    B = np.diag(30 * np.ones(n)); B[0, 0] = 20; B[-1, -1] = 20
    B = B - np.diag(10 * np.ones(n - 1), -1) - np.diag(10 * np.ones(n - 1), 1)
    C = np.diag(15 * np.ones(n)) - np.diag(5 * np.ones(n - 1), -1) - np.diag(5 * np.ones(n - 1), 1)
    return A, B, C


def test_unit_test_problem_of_dynare_n500():
    """tests/cyclereduction.m / logarithmicreduction.m (n = 500): same iteration counts as the m-files, solutions as the mex files."""
    A, B, C = _tridiagonal(500)
    st1, st2 = {}, {}
    X1, i1 = cycle_reduction(C, B, A, 1e-7, 100, stats=st1)
    X2, i2 = logarithmic_reduction(A, B, C, 1e-12, 300, stats=st2)
    assert i1 == 0 and i2 == 0
    assert st1["iterations"] == 8 and st2["iterations"] == 4         # missing/mex/cycle_reduction.m: it = 8; logarithmic_reduction.m: kk = 4
    assert np.abs(X1 - X2).max() < 1e-12                              # the check of tests/logarithmicreduction.m and quadratic_matrix_equation_solver.m
    for X, s in ((X1, -265.0947523647589), (X2, -265.09475236475913)):    # Octave's mex results
        assert abs(X.sum() - s) < 1e-11 and abs(X[0, 0] + 0.860514469090112) < 1e-13 and abs(X[3, 5] + 0.001918139583733744) < 1e-14
        assert np.linalg.norm(C + B @ X + A @ X @ X, 1) < 1e-12


def test_small_problem_against_the_mex_files():
    X, info = cycle_reduction(A0, A1, A2, 1e-12, 100)
    assert info == 0 and abs(X.sum() - 0.40464100054129143) < 1e-14
    G, info = logarithmic_reduction(A2, A1, A0, 1e-12, 100)
    assert info == 0 and abs(G.sum() - 0.4046410005412914) < 1e-14
    # the mex returns the iterate before the last one: at a loose tolerance it is visibly less accurate than the m-file's
    G, info = logarithmic_reduction(A2, A1, A0, 1e-1, 100)
    assert info == 0 and abs(G.sum() - 0.39518276446381023) < 1e-14


def test_info_codes_as_the_mex_files():
    # iteration limit: Dynare's mex reports 403 (it goes on and its residual check, always on for the call of
    # dyn_first_order_solver.m, overrides 401); the m-file flow reports 401
    assert cycle_reduction(A0, A1, A2, 1e-12, 1, check=True)[1] == pytest.approx((403, -14.6799173), abs=1e-7)
    assert cycle_reduction(A0, A1, A2, 1e-12, 1)[1][0] == 401
    An = A0.copy(); An[0, 0] = np.nan
    info = cycle_reduction(An, A1, A2, 1e-12, 100, check=True)[1]
    assert info[0] == 402 and np.isnan(info[1])
    assert cycle_reduction(An, A1, A2, 1e-12, 100)[1][0] == 402
    info = cycle_reduction(A0, np.zeros((3, 3)), A2, 1e-12, 100, check=True)[1]          # singular A1
    assert info == pytest.approx((403, 1.95239955), abs=1e-7)
    assert cycle_reduction(A0, np.zeros((3, 3)), A2, 1e-12, 100)[1][0] == 402
    G, info = logarithmic_reduction(A2, A1, A0, 1e-12, 1)
    assert info == pytest.approx((411, -11.8401181), abs=1e-7) and abs(G.sum() - 0.40463798588490607) < 1e-14
    assert logarithmic_reduction(A2, A1, An, 1e-12, 100)[1] == (412, 1.0)
    assert logarithmic_reduction(A2, np.zeros((3, 3)), A0, 1e-12, 100)[1] == 0                 # as the mex: no error code
    # the residual check of the 6th argument of the m-file
    s = 1e11
    X, info = cycle_reduction(s * A0, s * A1, s * A2, 1e-7, 100)
    assert info == 0
    X, info = cycle_reduction(s * A0, s * A1, s * A2, 1e-7, 100, check=True)
    assert info == pytest.approx((403, -12.24340068), abs=1.0)    # Octave's mex: 403, log(residual) = -12.2434 (rounding noise level)


STMT = "stoch_simul(irf=0,nomoments,noprint,{});\n"


def _stmt(opts):
    return STMT.format(opts if "order=" in opts else opts + ",order=1")


def _drs(tmp_path, *stmts, **kw):
    (tmp_path / "m.mod").write_text(MOD + "".join(_stmt(s) for s in stmts) + "dr_end = oo_.dr;\n")
    return pydyn.dynare(tmp_path / "m.mod", nosave=True, **kw)


# Octave 8.4 / Dynare 7.2 (dr_cr200, dr_lr200 and dr_qz of the same file)
GHX_QZ = np.array([0.03510113, 3.33364655, 0.96527621, 2.80592476, 0.0, 0.9, 0.04482492, 0.5277218])
GHX_CR200 = np.array([3.51011295e-02, 3.33364655e+00, 1.00684036e+00, 3.39534793e+00, 0.0, 9.00000000e-01, 3.26077310e-03, -6.17013809e-02])
GHX_LR200 = np.array([3.51011295e-02, 3.33364655e+00, 1.00847499e+00, 3.32827978e+00, 0.0, 9.00000000e-01, 1.62614266e-03, 5.36677439e-03])


def test_stoch_simul_with_the_reductions(tmp_path):
    r = _drs(tmp_path, "dr=default")
    qz = r.vars["dr_end"]
    assert set(qz.keys()) >= {"eigval", "sdim", "edim"}
    ghx_qz = np.asarray(qz["ghx"], float)
    np.testing.assert_allclose(ghx_qz.ravel(), GHX_QZ, atol=1e-8)
    for stmts in (["dr=cycle_reduction"], ["dr=logarithmic_reduction"], ["dr=cycle_reduction,dr_cycle_reduction_tol=1e-1"]):
        r = _drs(tmp_path, *stmts)
        dr = r.vars["dr_end"]
        # resol.m starts from a fresh dr and the reductions compute no eigenvalues: as Octave's oo_.dr
        assert list(dr.keys()) == ["inv_order_var", "order_var", "ys", "ghx", "ghu", "state_var", "gx", "Gy"]
        np.testing.assert_allclose(np.asarray(dr["ghx"], float), ghx_qz, atol=1e-13)
        np.testing.assert_allclose(np.asarray(dr["ghu"], float), np.asarray(qz["ghu"], float), atol=1e-13)


def test_loose_tolerance_gives_dynares_coarse_solution(tmp_path):
    """tol = 200 stops after the first recursion step: the rules differ from QZ's, and equal Dynare's (decision_rules/first_order/walsh)."""
    r = _drs(tmp_path, "dr=cycle_reduction,dr_cycle_reduction_tol=200")
    np.testing.assert_allclose(np.asarray(r.vars["dr_end"]["ghx"], float).ravel(), GHX_CR200, atol=1e-8)
    r = _drs(tmp_path, "dr=default", "dr=logarithmic_reduction,dr_logarithmic_reduction_tol=200")
    np.testing.assert_allclose(np.asarray(r.vars["dr_end"]["ghx"], float).ravel(), GHX_LR200, atol=1e-8)


def test_options_persist_and_cycle_reduction_wins(tmp_path):
    """options_ keeps dr_cycle_reduction from one stoch_simul to the next (dr=logarithmic_reduction does not reset it), and
    dyn_first_order_solver.m tests the cycle reduction first; dr=default resets both."""
    r = _drs(tmp_path, "dr=cycle_reduction,dr_cycle_reduction_tol=200", "dr=logarithmic_reduction")
    np.testing.assert_allclose(np.asarray(r.vars["dr_end"]["ghx"], float).ravel(), GHX_CR200, atol=1e-8)
    r = _drs(tmp_path, "dr=cycle_reduction,dr_cycle_reduction_tol=200", "dr=default")
    np.testing.assert_allclose(np.asarray(r.vars["dr_end"]["ghx"], float).ravel(), GHX_QZ, atol=1e-8)


def test_reduction_refusals_and_errors(tmp_path):
    # order 2 runs on Dynare's MATLAB path (dyn_first_order_solver.m with the reduction, then dyn_second_order_solver.m):
    # tests/test_second_order.py checks the numbers against Octave
    for kind in ("cycle", "logarithmic"):
        dr = _drs(tmp_path, f"dr={kind}_reduction,order=2").vars["dr_end"]
        assert {"ghxx", "ghxu", "ghuu", "ghs2", "fuu"} <= set(dr.keys()) and "eigval" not in dr
        np.testing.assert_allclose(np.asarray(dr["ghx"], float), np.asarray(_drs(tmp_path, "dr=default,order=2").vars["dr_end"]["ghx"], float), atol=1e-8)
    with pytest.raises(ResultsError, match="not compatible with k_order_solver"):
        _drs(tmp_path, "dr=cycle_reduction,order=3")
    with pytest.raises(ResultsError, match="not compatible with k_order_solver"):
        _drs(tmp_path, "dr=logarithmic_reduction,k_order_solver")


def test_option_policy_for_the_reductions():
    for k in ("dr_cycle_reduction", "dr_cycle_reduction_tol", "dr_cycle_reduction_maxiter", "dr_logarithmic_reduction",
              "dr_logarithmic_reduction_tol", "dr_logarithmic_reduction_maxiter"):
        assert P.classify("stoch_simul", k) == "honoured"
    assert not P.refused_options("stoch_simul", {"dr_cycle_reduction_tol": "200", "dr_logarithmic_reduction_maxiter": 3})
    # the other solving statements still use QZ: only at Dynare's default or tighter
    assert P.refused_options("estimation", {"dr_cycle_reduction_tol": "200"})
    assert not P.refused_options("estimation", {"dr_cycle_reduction_tol": "1e-9"})


def test_a_persisted_loose_tolerance_refuses_the_next_estimation(tmp_path):
    get = {"dr_cycle_reduction": 1.0, "dr_cycle_reduction_tol": 200.0, "dr_cycle_reduction_maxiter": 100.0}.get
    assert "dr_cycle_reduction_tol" in P.persisted_reduction_refusal("estimation", get)
    assert P.persisted_reduction_refusal("stoch_simul", get) is None
    assert P.persisted_reduction_refusal("estimation", {"dr_cycle_reduction": 0.0, "dr_cycle_reduction_tol": 200.0}.get) is None
    assert P.persisted_reduction_refusal("estimation", {"dr_cycle_reduction": 1.0, "dr_cycle_reduction_tol": 1e-7}.get) is None


def test_dynare_bug_residual_check_of_the_mex(tmp_path):
    """Dynare 7.2's cycle_reduction.mex checks the residual whenever it is given max_it; pydyn does not, unless replicate_dynare_bugs."""
    from pydyn.perturbation import BlanchardKahnError, solve_linear_re
    n = 3
    fm, f0, fp = 1e11 * A0, 1e11 * A1, 1e11 * A2          # a badly scaled Jacobian: the residual 1-norm exceeds the tolerance
    fu = np.ones((n, 1))
    lli = np.ones((n, 3))
    red = dict(kind="cycle", tol=1e-7, maxiter=100)
    G, H, eig = solve_linear_re(fm, f0, fp, fu, lead_lag_incidence=lli, reduction=dict(red, check=False))
    assert eig is None and np.all(np.isfinite(G))
    with pytest.raises(BlanchardKahnError, match="does not solve the matrix equation") as e:
        solve_linear_re(fm, f0, fp, fu, lead_lag_incidence=lli, reduction=dict(red, check=True))
    assert e.value.info[0] == 403
