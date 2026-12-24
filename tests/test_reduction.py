# This file is part of pydyn. GPL-3.0-or-later (see LICENSE).
"""Cycle and logarithmic reduction (``dr=cycle_reduction`` / ``dr=logarithmic_reduction``): the numbers below are from Dynare 7.2's
mex files under Octave 8.4 (``cycle_reduction.mex``, ``logarithmic_reduction.mex``) and from ``stoch_simul`` runs of the RBC model
of tests/test_option_policy.py."""
from pathlib import Path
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
    # estimation, osr and ramsey_policy solve with them too (a statement that goes through dyn_first_order_solver.m); discretionary_policy_1.m
    # replaces the solver, so Dynare ignores them there; the other solving statements still use QZ: only at Dynare's default or tighter
    for st in ("estimation", "osr", "ramsey_policy"):
        assert P.classify(st, "dr_cycle_reduction_tol") == "honoured" and not P.refused_options(st, {"dr_cycle_reduction_tol": "200"})
    assert P.classify("discretionary_policy", "dr_cycle_reduction") == "harmless"
    assert P.refused_options("calib_smoother", {"dr_cycle_reduction_tol": "200"})
    assert not P.refused_options("calib_smoother", {"dr_cycle_reduction_tol": "1e-9"})


def test_a_persisted_loose_tolerance_no_longer_refuses_the_next_estimation(tmp_path):
    """The statements that solve the model honour options_.dr_*_reduction* (left by an earlier stoch_simul too): nothing to refuse."""
    get = {"dr_cycle_reduction": 1.0, "dr_cycle_reduction_tol": 200.0, "dr_cycle_reduction_maxiter": 100.0}.get
    for st in ("estimation", "osr", "ramsey_policy", "discretionary_policy", "stoch_simul"):
        assert P.persisted_reduction_refusal(st, get) is None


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


# ------------------------------------------------------------------------------------------ estimation, osr, ramsey_policy, discretionary_policy
DRT = Path(__file__).resolve().parent / "data" / "dr_reduction"


def _spy_reductions(monkeypatch):
    import pydyn.reduction as red
    calls = []
    for name in ("cycle_reduction", "logarithmic_reduction"):
        real = getattr(red, name)
        monkeypatch.setattr(red, name, lambda *a, _r=real, _n=name, **k: (calls.append(_n), _r(*a, **k))[1])
    return calls


@pytest.mark.parametrize("kind,fn", [("cycle_reduction", "cycle_reduction"), ("logarithmic_reduction", "logarithmic_reduction")])
def test_estimation_solves_with_the_reduction(tmp_path, monkeypatch, kind, fn):
    """estimation(dr=cycle_reduction | logarithmic_reduction): dyn_first_order_solver.m runs the reduction at every parameter vector
    (it was QZ). fs2000, three csminwel iterations: the log posterior agrees with the QZ run to 2e-9 (the solutions agree to
    4e-15 at the default tolerances)."""
    import shutil
    d = DRT
    for f in ("fsdat_simul.m", "est_qz.mod", "est_cr.mod", "est_lr.mod"):
        shutil.copy(d / f, tmp_path / f)
    calls = _spy_reductions(monkeypatch)
    qz = pydyn.dynare(str(tmp_path / "est_qz.mod"))
    assert not calls
    r = pydyn.dynare(str(tmp_path / ("est_cr.mod" if kind == "cycle_reduction" else "est_lr.mod")))
    assert len(calls) > 50 and set(calls) == {fn}
    a, b = (float(np.ravel(x.oo_["posterior"]["optimization"]["log_density"])[0]) for x in (qz, r))
    assert abs(a - b) < 1e-9 * max(1.0, abs(a))


def test_osr_solves_with_the_reduction(tmp_path, monkeypatch):
    import shutil
    shutil.copy(DRT / "osr_cr.mod", tmp_path / "osr_cr.mod")
    shutil.copy(DRT / "osr_example.mod", tmp_path / "osr_example.mod")
    calls = _spy_reductions(monkeypatch)
    q = pydyn.dynare(str(tmp_path / "osr_example.mod"))
    assert not calls
    r = pydyn.dynare(str(tmp_path / "osr_cr.mod"))
    assert calls and set(calls) == {"cycle_reduction"}
    # Octave's Dynare stops on this model with dr=cycle_reduction (the mex's NaN info reaches `if info` in
    # dyn_first_order_solver.m, line 165), so there is no reference optimum; pydyn treats it as a failed solve (penalty) and
    # carries on.  What is checked is that the reduction ran and the optimiser finished below the starting value.
    obj = float(np.ravel(r.oo_["osr"]["objective_function"])[0])
    assert np.isfinite(obj) and obj < 1.00844


def test_ramsey_policy_runs_the_reduction_and_discretionary_policy_ignores_dr(tmp_path, monkeypatch):
    """ramsey_policy goes through stoch_simul's solver (the reduction runs); discretionary_policy_1.m replaces
    dyn_first_order_solver.m, so Dynare never reaches the reduction there (compute_decision_rules.m): neither does pydyn."""
    import shutil
    for f in ("rp.mod", "gd.mod"):
        shutil.copy(DRT / f, tmp_path / f)
    calls = _spy_reductions(monkeypatch)
    pydyn.dynare(str(tmp_path / "rp.mod"))
    assert calls and set(calls) == {"cycle_reduction"}
    calls.clear()
    pydyn.dynare(str(tmp_path / "gd.mod"))
    assert not calls


def test_estimation_with_a_reduction_at_order_2_is_refused(tmp_path):
    import shutil
    shutil.copy(DRT / "fsdat_simul.m", tmp_path / "fsdat_simul.m")
    text = (DRT / "est_cr.mod").read_text().replace("order=1", "order=2")
    (tmp_path / "e2.mod").write_text(text)
    with pytest.raises(ResultsError, match="order >= 2"):
        pydyn.dynare(str(tmp_path / "e2.mod"))


# ------------------------------------------------------------------------------------------ the iterations without zero columns (default mode)
def _random_problem(rng, n):
    """A quadratic matrix equation with a stable solution, lags in the first and leads in the last columns, some rows without them."""
    s, f = int(rng.integers(0, n + 1)), int(rng.integers(0, n + 1))
    A0, A2 = np.zeros((n, n)), np.zeros((n, n))
    A0[:, :s] = rng.standard_normal((n, s)) * (rng.random((n, 1)) < 0.7)
    A2[:, n - f:] = rng.standard_normal((n, f)) * (rng.random((n, 1)) < 0.6)
    A1 = rng.standard_normal((n, n)) + np.diag(rng.choice([-1, 1], n) * (2.0 + 2 * np.sqrt(n)))
    return A0, A1, A2


@pytest.mark.parametrize("compiled", [True, False])
def test_zero_columns_left_out(monkeypatch, compiled):
    """The same iterates to rounding, the same number of iterations and the same info codes as the full matrices give."""
    from pydyn import _ckernel
    if not compiled:
        monkeypatch.setattr(_ckernel, "reduction", lambda *a: False)
    elif _ckernel.lib() is None:
        pytest.skip("compiled kernels not available")
    rng = np.random.default_rng(12)
    solved = 0
    for trial in range(400):
        A0, A1, A2 = _random_problem(rng, int(rng.integers(1, 16)))
        if trial % 10 == 0:
            A1 = A1 / 8                                                   # no solution, or slow convergence
        if trial % 57 == 0:
            A0[0, 0] = np.nan
        if trial % 58 == 0:
            A1[:, 0] = 0.0
        tol, maxit, check = [1e-12, 1e-7, 1e-2][trial % 3], [100, 3][trial % 7 == 0], bool(trial % 2)
        out = {}
        for on in "01":
            monkeypatch.setenv("PYDYN_REGROUP", on)
            for kind, args in ((cycle_reduction, (A0, A1, A2)), (logarithmic_reduction, (A2, A1, A0))):
                st = {}
                X, info = kind(*args, tol, maxit, check, st)
                out[on, kind] = X, info, st.get("iterations")
        for kind in (cycle_reduction, logarithmic_reduction):
            (X, i, k), (Y, j, m) = out["0", kind], out["1", kind]
            assert (i == 0) == (j == 0) and (i == 0 or i[0] == j[0]) and k == m
            if i == 0:
                solved += 1
                assert np.abs(X - Y).max() <= 1e-12 * max(1.0, np.abs(X).max())
    assert solved > 500
