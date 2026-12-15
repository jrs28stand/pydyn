"""``steady``/``check`` with ``solve_algo`` 0, 1, 3 and 12 run Dynare's dynare_solve branch (Octave's fsolve port, solve1.m, csolve.m),
not pydyn's own search; ``fsolve_options`` reaches Octave's fsolve (``solve_algo=0``) as dynare_solve.m passes it.

Reference: Octave 8.4's own fsolve on the static model of Dynare's tests/steady_state/ramst_solve_algo_0.mod, started at its initval,
with ``MaxFunEvals 50000, MaxIter 50, TolFun 1e-6, TolX eps^(2/3), Jacobian on, AutoScaling on``:
x = (1.5306122246872162, 12.755101368290518), info 1, 10 iterations, 19 function evaluations."""
import numpy as np
import pytest

import pydyn
from pydyn import fsolve as F
from pydyn import steady as S

MOD = """var c k;
varexo x;
parameters alph gam delt bet aa;
alph=0.5; gam=0.5; delt=0.02; bet=0.05; aa=0.5;
model;
c + k - aa*x*k(-1)^alph - (1-delt)*k(-1);
c^(-gam) - (1+bet)^(-1)*(aa*alph*x(+1)*k^(alph-1) + 1 - delt)*c(+1)^(-gam);
end;
initval; x = 1; k = 1; c = 0.1; end;
steady(solve_algo=%d%s);
"""
OCTAVE_SS = np.array([1.5306122246872162, 12.755101368290518])


@pytest.fixture
def spy(monkeypatch):
    calls = {"own": 0, "algos": [], "fsolve": []}
    own = S._solve_from
    ds = S.dynare_solve
    fs = F.fsolve

    def own_(*a, **k):
        calls["own"] += 1
        return own(*a, **k)

    def ds_(*a, **k):
        calls["algos"].append(a[5] if len(a) > 5 else k.get("solve_algo"))
        return ds(*a, **k)

    def fs_(fcn, x0, **k):
        out = fs(fcn, x0, **k)
        calls["fsolve"].append((dict(k), out[2], out[4]))
        return out
    monkeypatch.setattr(S, "_solve_from", own_)
    monkeypatch.setattr(S, "dynare_solve", ds_)
    monkeypatch.setattr(F, "fsolve", fs_)
    return calls


def _run(tmp_path, algo, opts=""):
    f = tmp_path / f"m{algo}.mod"
    f.write_text(MOD % (algo, opts))
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pydyn.dynare(str(f))


@pytest.mark.parametrize("algo,opts", [(0, ", fsolve_options=('AutoScaling','on')"), (1, ""), (3, ""), (12, "")])
def test_steady_runs_dynare_solve_for_the_value(tmp_path, spy, algo, opts):
    r = _run(tmp_path, algo, opts)
    assert spy["own"] == 0 and set(spy["algos"]) == {algo}
    ss = np.asarray(r.oo_["steady_state"]).ravel()[:2]
    np.testing.assert_allclose(ss, OCTAVE_SS, rtol=1e-6)


def test_solve_algo_0_is_octaves_fsolve_with_the_user_options(tmp_path, spy):
    r = _run(tmp_path, 0, ", fsolve_options=('AutoScaling','on')")
    kw, info, out = spy["fsolve"][-1]
    assert kw["auto_scaling"] is True and kw["jacobian"] is True and kw["max_fun_evals"] == 50000 and kw["max_iter"] == 50
    assert info == 1 and (out["iterations"], out["funcCount"]) == (10, 19)             # Octave 8.4's own run
    np.testing.assert_allclose(np.asarray(r.oo_["steady_state"]).ravel()[:2], OCTAVE_SS, rtol=1e-14)


def test_fsolve_options_override_dynares(tmp_path, spy):
    with pytest.raises(pydyn.results.ResultsError, match="Impossible to find the steady state"):     # Dynare's message (info 20)
        _run(tmp_path, 0, ", fsolve_options=('AutoScaling','on','MaxIter',3)")        # Octave's fsolve stops at 3 iterations
    kw = spy["fsolve"][-1][0]
    assert kw["max_iter"] == 3 and kw["auto_scaling"] is True
    r = _run(tmp_path, 0, ", fsolve_options=('AutoScaling','on','Jacobian','off','FinDiffType','central')")
    kw, info, out = spy["fsolve"][-1]
    assert kw["jacobian"] is False and kw["fin_diff_type"] == "central" and info == 1
    assert out["funcCount"] > 19                                                         # the finite-difference Jacobian costs evaluations
    np.testing.assert_allclose(np.asarray(r.oo_["steady_state"]).ravel()[:2], OCTAVE_SS, rtol=1e-6)


def test_fsolve_options_without_algo_0_change_nothing_as_in_dynare(tmp_path, spy):
    _run(tmp_path, 1, ", fsolve_options=('MaxIter',3)")          # dynare_solve.m reads options_.fsolve_options only for solve_algo=0
    assert spy["fsolve"] == []


def test_unsupported_fsolve_options_are_refused(tmp_path, spy):
    with pytest.raises(pydyn.results.ResultsError, match="Updating"):
        _run(tmp_path, 0, ", fsolve_options=('Updating','on')")
    with pytest.raises(pydyn.results.ResultsError, match="'foo' is not supported"):
        _run(tmp_path, 0, ", fsolve_options=('foo',1)")


# ---------------------------------------------------------------------------------------------------- 5, 6, 7, 8, 10, 11
def test_solve_algo_5_is_dynares_error(tmp_path, spy):
    with pytest.raises(pydyn.results.ResultsError, match=r"DYNARE_SOLVE: option solve_algo must be one of \[0:4,6:14\]"):
        _run(tmp_path, 5)
    assert spy["own"] == 0


@pytest.mark.parametrize("algo", [11])
def test_unavailable_solve_algos_are_refused_not_replaced(tmp_path, spy, algo):
    with pytest.raises(pydyn.results.ResultsError, match=f"solve_algo={algo}"):
        _run(tmp_path, algo)
    assert spy["own"] == 0


def test_solve_algo_6_is_newton_solve(tmp_path, spy):
    """newton_solve.m: Newton steps with fjac\\fvec; from c=0.1, k=1 it takes the full steps."""
    r = _run(tmp_path, 6)
    assert spy["own"] == 0 and spy["algos"] == [6]
    np.testing.assert_allclose(np.asarray(r.oo_["steady_state"]).ravel()[:2], OCTAVE_SS, rtol=1e-8)
    # the algorithm itself, step for step (Octave 8.4 run of newton_solve.m's loop on the same system: x_1 = x_0 - J\\f)
    fun = lambda y: (np.array([y[0] + y[1] - 0.5 * y[1] ** 0.5 - 0.98 * y[1], y[0] - 2.0]),
                     np.array([[1.0, 1 - 0.25 * y[1] ** -0.5 - 0.98], [1.0, 0.0]]))
    x, err, code = S._newton_solve(fun, np.array([1.0, 4.0]), 1e-10, 50)
    assert not err and code == 1 and abs(x[0] - 2.0) < 1e-9
    assert S._newton_solve(fun, x, 1e-6, 5)[2] == -1                  # the guess is a solution
    assert S._newton_solve(lambda y: (np.array([y[0] ** 2 + 1.0]), np.array([[2 * y[0]]])), np.array([0.5]), 1e-8, 4)[1:] == (True, 2)


def test_solve_algo_10_runs_lmmcp_with_infinite_bounds_without_complementarity_tags(tmp_path, spy, monkeypatch):
    import importlib
    PF = importlib.import_module("pydyn.perfect_foresight")
    seen = []
    orig = PF.lmmcp
    monkeypatch.setattr(PF, "lmmcp", lambda fun, y0, lb, ub, **k: (seen.append((lb.copy(), ub.copy())), orig(fun, y0, lb, ub, **k))[1])
    r = _run(tmp_path, 10)
    assert spy["own"] == 0 and np.all(np.isinf(seen[0][0])) and np.all(np.isinf(seen[0][1]))
    np.testing.assert_allclose(np.asarray(r.oo_["steady_state"]).ravel()[:2], OCTAVE_SS, rtol=1e-6)


# ---------------------------------------------------------------------------------------------------- 7 and 8 (batch 2)
def _ramsey_fun(y):
    """the static model of MOD at x = 1, as newton_solve.m receives it from Octave (/var/tmp: ramf.m): residuals and a sparse Jacobian."""
    from scipy import sparse
    a, g, d, b, aa = 0.5, 0.5, 0.02, 0.05, 0.5
    c, k = y
    f = np.array([c + k - aa * k ** a - (1 - d) * k,
                  c ** -g - (1 + b) ** -1 * (aa * a * k ** (a - 1) + 1 - d) * c ** -g])
    J = np.array([[1, 1 - aa * a * k ** (a - 1) - (1 - d)],
                  [-g * c ** (-g - 1) * (1 - (1 + b) ** -1 * (aa * a * k ** (a - 1) + 1 - d)), -(1 + b) ** -1 * aa * a * (a - 1) * k ** (a - 2) * c ** -g]])
    return f, sparse.csc_matrix(J)


@pytest.mark.parametrize("algo", [7, 8])
def test_newton_solve_with_gmres_and_bicgstab(algo, tmp_path, spy):
    """solve_algo 7 / 8: newton_solve.m with ilu-preconditioned GMRES / BiCGStab (scipy's, noticed once per run). Octave 8.4 running
    Dynare's newton_solve.m on this system from (0.1, 1) (tolf 1e-8): x = (1.53061224489796, 12.7551020408163) after the same Newton
    steps, errorcode 1; pydyn's differ in the last digits only."""
    import warnings
    x, err, code = S._newton_solve(_ramsey_fun, np.array([0.1, 1.0]), 1e-8, 50, algo)
    assert not err and code == 1
    np.testing.assert_allclose(x, [1.53061224489796, 12.7551020408163], rtol=1e-9)
    # through steady: dispatched to dynare_solve, noticed once
    f = tmp_path / f"m{algo}.mod"
    f.write_text(MOD % (algo, ""))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        r = pydyn.dynare(str(f))
    assert spy["own"] == 0 and spy["algos"] == [algo]
    np.testing.assert_allclose(np.asarray(r.oo_["steady_state"]).ravel()[:2], OCTAVE_SS, rtol=1e-6)
    name = "GMRES" if algo == 7 else "BiCGStab"
    assert sum(name in str(x.message) and "not Octave's" in str(x.message) for x in w) == 1


def test_newton_solve_7_8_use_the_stack_solver_code(monkeypatch):
    """One implementation of the preconditioned Krylov solvers: newton_solve.m (7/8) and lin_solve.m (stack_solve_algo 2/3) call
    pydyn.iter_solve.krylov."""
    from pydyn import iter_solve as it
    seen = []
    real = it.krylov
    monkeypatch.setattr(it, "krylov", lambda algo, *a, **k: (seen.append(algo), real(algo, *a, **k))[1])
    S._newton_solve(_ramsey_fun, np.array([0.1, 1.0]), 1e-8, 50, 7)
    S._newton_solve(_ramsey_fun, np.array([0.1, 1.0]), 1e-8, 50, 8)
    assert set(seen) == {2, 3}
