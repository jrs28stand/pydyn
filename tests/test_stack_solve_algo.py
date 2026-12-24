"""``stack_solve_algo`` of perfect foresight without the bytecode option (8 Dec 2026).

* 7 (``solve_stacked_problem.m``, ``solve_stacked_linear_problem.m``): every call of ``perfect_foresight_problem`` (or of
  ``linear_perfect_foresight_problem``) that Dynare 7.2 makes under Octave 8.4 was logged by a shadow of the function (``data/stack_solve_algo/octave``:
  argument, residuals, Jacobian).  Replaying Octave's residuals and Jacobians, pydyn's solver makes the same sequence of calls with the same
  arguments bit for bit and ends at the same endogenous variables bit for bit: ``solve_algo`` 0 (``fsolve``), 1 and 12 (``solve1``), 2
  and 4 (Dulmage-Mendelsohn blocks with ``solve1`` and ``trust_region``), 3 (``csolve``), 9 (``trust_region``), the controlled paths wrapper,
  and ``stack_solve_algo=0``.  Without the replay the Jacobian entries of pydyn's model functions differ from Dynare's in the last bit
  (a few hundred of 4595 entries of the first Jacobian of the rbc model), so the iterates agree to about 1e-13 relative.
* 2 and 3: the ports of Octave's gmres.m and bicgstab.m (pydyn.krylov) with Dynare's preconditioners (factors: SuperLU, spilu): the solution agrees with ``stack_solve_algo=0`` to the iteration's tolerance.
* 8, 9, 10 and the values Dynare rejects: errors.
"""
import importlib
import warnings
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

import pydyn
from pydyn import reflapack
from pydyn.options import UnsupportedOptionWarning

PF = importlib.import_module("pydyn.perfect_foresight")
SS = importlib.import_module("pydyn.stacked_solve")
DATA = Path(__file__).parent / "data" / "stack_solve_algo"
FX = np.load(DATA / "fixtures.npz")


@pytest.fixture(autouse=True)
def octave_mode():
    old = reflapack.exact()
    reflapack.set_exact(True)
    yield
    reflapack.set_exact(old)


def model(name, tmp_path):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        d = tmp_path / name
        d.mkdir(exist_ok=True)
        for f in DATA.glob("*.inc"):
            (d / f.name).write_text(f.read_text())
        (d / f"{name}.mod").write_text((DATA / f"{name}.mod").read_text())
        return pydyn.Model(pydyn.run_preprocessor(d / f"{name}.mod"))


def octave_calls(case):
    x, r, has, P = FX[case + "__x"], FX[case + "__r"], FX[case + "__hasA"], FX[case + "__P"]
    N = int(FX[case + "__N"])
    I, J, V = FX[case + "__I"], FX[case + "__J"], FX[case + "__V"]
    out = []
    for k in range(len(x)):
        A = sparse.csc_matrix((V[P[k]:P[k + 1]], (I[P[k]:P[k + 1]], J[P[k]:P[k + 1]])), shape=(N, N)) if has[k] else None
        out.append((x[k], r[k], A))
    return out


class Replay:
    """_Stacked.__call__ answering with Octave's residuals and Jacobians while checking that the arguments are Octave's."""

    def __init__(self, calls, substituted=None):
        self.calls, self.k, self.first = calls, 0, None
        self.sub, self.ks = substituted, 0

    def install(self, mp):
        rp = self

        def call(self, Y, y0, yT, X, jac=True):
            x = np.asarray(Y, float).ravel()
            if rp.k >= len(rp.calls):
                rp.first = rp.first or (rp.k, "more calls than Octave")
                raise AssertionError(rp.first)
            ox, r, A = rp.calls[rp.k]
            if rp.first is None and not np.array_equal(ox, x):
                rp.first = (rp.k, f"argument differs by {np.abs(ox - x).max():.3e}")
            rp.k += 1
            if not jac:
                return r.copy(), None
            return r.copy(), (A.copy() if A is not None else sparse.csc_matrix((len(r), len(r))))   # Octave called with one output
        mp.setattr(PF._Stacked, "__call__", call)
        if self.sub is not None:
            def subst(model, problem, A, Y, y0, yT, X, cp):
                B = rp.sub[rp.ks]
                rp.ks += 1
                return B.copy()
            mp.setattr(PF, "_controlled_substitute", subst)


def octave_substituted():
    I, J, V, P, N = FX["ramst_cp__I"], FX["ramst_cp__J"], FX["ramst_cp__V"], FX["ramst_cp__P"], int(FX["ramst_cp__N"])
    return [sparse.csc_matrix((V[P[k]:P[k + 1]], (I[P[k]:P[k + 1]], J[P[k]:P[k + 1]])), shape=(N, N)) for k in range(len(P) - 1)]


@pytest.fixture(autouse=True)
def every_evaluation(monkeypatch):
    """The replays compare every evaluation with Octave's: none is left out as a repeat of the last one."""
    monkeypatch.setattr("pydyn.steady.REMEMBER", False)


def solve(m, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UnsupportedOptionWarning)
        return pydyn.perfect_foresight(m, **kw)


@pytest.mark.parametrize("algo", [0, 1, 2, 3, 4, 9, 12])
def test_stack_solve_algo_7_replays_octave_bit_for_bit(tmp_path, monkeypatch, algo):
    """rbc_det_stack_solve_algo_7 (40 periods), solve_algo=algo, dynatol.f = 1e-5."""
    m = model("rbc", tmp_path)
    calls = octave_calls(f"rbc_a{algo}")
    rp = Replay(calls)
    rp.install(monkeypatch)
    r = solve(m, periods=40, tolf=1e-5, stack_solve_algo=7, solve_algo=algo)
    assert rp.first is None and rp.k == len(calls), (algo, rp.first, rp.k, len(calls))
    assert r.status
    assert np.array_equal(r.endo.T, FX[f"rbc_a{algo}__E"])
    assert r.solver.startswith("stacked dynare_solve")


def test_stack_solve_algo_0_replays_octave_bit_for_bit(tmp_path, monkeypatch):
    m = model("rbc", tmp_path)
    calls = octave_calls("rbc_ssa0")
    rp = Replay(calls)
    rp.install(monkeypatch)
    r = solve(m, periods=40, tolf=1e-5)
    assert rp.first is None and rp.k == len(calls)
    assert np.array_equal(r.endo.T, FX["rbc_ssa0__E"])


def test_controlled_paths_with_stack_solve_algo_7_replays_octave(tmp_path, monkeypatch):
    m = model("ramst", tmp_path)
    calls = octave_calls("ramst")
    rp = Replay(calls, octave_substituted())
    rp.install(monkeypatch)
    r = solve(m, tolf=1e-5, stack_solve_algo=7)
    assert rp.first is None and rp.k == len(calls) and rp.ks == len(rp.sub)
    assert np.array_equal(r.endo.T, FX["ramst__E"])
    assert np.array_equal(r.exo, FX["ramst__X"].reshape(r.exo.shape))
    assert r.endo[2, 0] == 1.6 and np.all(r.endo[4:6, 0] == 1.7)             # the controlled values are exact (the checks of the .mod file)


def test_linear_approximation_with_stack_solve_algo_7_is_octaves(tmp_path):
    """sw (Smets-Wouters, 8 periods): not a replay, the model's Jacobian at the steady state is the same bits: every argument of
    linear_perfect_foresight_problem and the result are Octave's."""
    m = model("swsmall", tmp_path)
    SS.TRACE = []
    try:
        r = solve(m, tolf=1e-5, linear_approximation=True, stack_solve_algo=7)
        trace = SS.TRACE
    finally:
        SS.TRACE = None
    x = FX["sw__x"]
    assert len(trace) == len(x)
    assert all(np.array_equal(a, b) for a, b in zip(trace, x))
    assert np.array_equal(r.endo.T, FX["sw__E"])
    assert r.solver.startswith("stacked linear")


def test_repeated_evaluations_left_out_change_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr("pydyn.steady.REMEMBER", True)
    r = solve(model("swsmall", tmp_path), tolf=1e-5, linear_approximation=True, stack_solve_algo=7)
    assert np.array_equal(r.endo.T, FX["sw__E"])


@pytest.mark.parametrize("algo", [1, 3, 4, 9])
def test_stack_solve_algo_7_without_replay_agrees_with_octave(tmp_path, algo):
    m = model("rbc", tmp_path)
    r = solve(m, periods=40, tolf=1e-5, stack_solve_algo=7, solve_algo=algo)
    np.testing.assert_allclose(r.endo.T, FX[f"rbc_a{algo}__E"], rtol=1e-11, atol=1e-11)
    assert r.status


# ------------------------------------------------------------------------------------------------ 2 and 3
@pytest.mark.parametrize("algo", [2, 3])
@pytest.mark.parametrize("opts", [dict(), dict(preconditioner="incomplete_lu"),
                                  dict(preconditioner="block_diagonal_lu", block_diagonal_lu_nperiods=10), dict(gmres_restart=7)])
def test_iterative_solvers_agree_with_direct_solver(tmp_path, algo, opts):
    m = model("rbc", tmp_path)
    ref = solve(m, periods=40, tolf=1e-10)
    with pytest.warns(UnsupportedOptionWarning, match="preconditioner factors"):
        r = pydyn.perfect_foresight(m, periods=40, tolf=1e-10, stack_solve_algo=algo, **opts)
    assert r.status and "ported" in r.solver
    np.testing.assert_allclose(r.endo, ref.endo, rtol=1e-9, atol=1e-10)


def test_iterative_solver_warns_once(tmp_path):
    m = model("rbc", tmp_path)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        pydyn.perfect_foresight(m, periods=40, tolf=1e-9, stack_solve_algo=2)
        pydyn.perfect_foresight(m, periods=40, tolf=1e-9, stack_solve_algo=2)
    assert sum("Octave's GMRES (ported)" in str(x.message) for x in w) == 1


def test_iterative_solver_errors_are_dynares(tmp_path):
    from pydyn.iter_solve import IterativeSolverError
    m = model("rbc", tmp_path)
    m._replicate_dynare_bugs = True            # lin-solve-zero-step: without it this tight dynatol.f is met before the solver fails
    with pytest.raises(IterativeSolverError, match="Maximum number of iterations exceeded in GMRES/BiCGStab"):
        solve(m, periods=40, tolf=1e-10, stack_solve_algo=3, preconditioner="incomplete_lu", iter_maxit=1, iter_tol=1e-30)
    with pytest.raises(ValueError, match="too small problem"):
        solve(m, periods=40, tolf=1e-10, stack_solve_algo=2, preconditioner="block_diagonal_lu")
    with pytest.raises(ValueError, match="block_diagonal_lu_nperiods option is greater than the periods"):
        solve(m, periods=40, tolf=1e-10, stack_solve_algo=2, preconditioner="block_diagonal_lu", block_diagonal_lu_nperiods=50)


# ------------------------------------------------------------------------------------------------ refusals
@pytest.mark.parametrize("algo,lib", [(8, "ParU"), (9, "PARDISO"), (10, "PARDISO")])
def test_stack_solve_algo_8_to_10_are_refused(tmp_path, algo, lib):
    m = model("rbc", tmp_path)
    with pytest.raises(NotImplementedError, match=rf"{lib}.*stack_solve_algo=0"):
        solve(m, periods=40, stack_solve_algo=algo)


@pytest.mark.parametrize("algo", [4, 5])
def test_stack_solve_algo_4_and_5_need_bytecode_or_block(tmp_path, algo):
    m = model("rbc", tmp_path)
    with pytest.raises(ValueError, match="Invalid value of stack_solve_algo option!"):
        solve(m, periods=40, stack_solve_algo=algo)


def test_core_restrictions_per_value(tmp_path):
    m = model("rbc", tmp_path)
    with pytest.raises(ValueError, match="linear_approximation is only available with stack_solve_algo option equal to 0 or 7"):
        solve(m, periods=40, linear_approximation=True, stack_solve_algo=2)
    with pytest.raises(ValueError, match="endogenous_terminal_period is only available with stack_solve_algo option equal to 0"):
        solve(m, periods=40, endogenous_terminal_period=True, stack_solve_algo=7)
    with pytest.raises(ValueError, match="stack_solve_algo must be between 0 and 10"):
        solve(m, periods=40, stack_solve_algo=11)
    with pytest.raises(NotImplementedError, match="solve_algo=2.*|solve_algo=11"):
        solve(m, periods=40, stack_solve_algo=7, solve_algo=11)


def test_check_jacobian_singularity_warnings_per_value(tmp_path, capsys):
    m = model("rbc", tmp_path)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        pydyn.perfect_foresight(m, periods=40, stack_solve_algo=7, check_jacobian_singularity=True)
    assert any("only compatible with stack_solve_algo=[0,2,3,8,9,10]" in str(x.message) for x in w)
    assert "full rank" not in capsys.readouterr().out                    # sim1.m is not run by stack_solve_algo=7
    capsys.readouterr()
    solve(m, periods=40, check_jacobian_singularity=True)
    assert "The Jacobian of the dynamic model has full rank." in capsys.readouterr().out

