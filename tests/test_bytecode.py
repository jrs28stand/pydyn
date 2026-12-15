"""Dynare's bytecode MEX file run in pydyn (``model(bytecode)``): ``pydyn/bytecode.py``, ``korder/build.sh``, ``korder/mex_capi.cc``.

The reference numbers are from Dynare 7.2 under Octave 8.4 (``tests/deterministic_simulations/rbc_det5.mod``, whose stacked Newton and
block Newton stop at different iterates: pydyn's own solver was 5.3e-5 away)."""
import re
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest

import pydyn
from pydyn import bytecode as bc
from pydyn import korder
from pydyn import reflapack
from pydyn.matlab import farr

DATA = Path(__file__).resolve().parent / "data"
pytestmark = pytest.mark.skipif(not bc.available(), reason="the bytecode MEX file is not built into libpydyn_korder.so")

#: Octave's oo_.endo_simul of rbc_det5 at columns 2, 3, 151 and 301 (1-based), rows Capital, Consumption, ExpectedTerm
REF = {1: (19.235488605065807, 1.2870065694695856, 0.903304321220718), 2: (19.18875030753912, 1.2864486126387589, 0.903715110364285),
       150: (20.87216984689493, 1.3685609775396632, 0.8381285255517344), 300: (20.893052431877887, 1.3693073408658327, 0.8374436472769089)}


@pytest.fixture
def spy(monkeypatch):
    calls = []
    orig = korder.mex_call

    def wrapped(name, nlhs, *a, **k):
        calls.append((tuple(x for x in a if isinstance(x, str)), [x for x in a if isinstance(x, dict) and "markowitz" in x]))
        return orig(name, nlhs, *a, **k)
    monkeypatch.setattr(korder, "mex_call", wrapped)
    return calls


def simulate_options(spy):
    """options_ of the call that simulates (not the evaluate calls)."""
    return next(os_[0] for names, os_ in spy if names[:1] == ("dynamic",) and "evaluate" not in names)


def run(tmp_path, text=None, name="bytecode_rbc_det5", replicate=True):
    d = tmp_path / name
    d.mkdir(exist_ok=True)
    if text is None:
        shutil.copy(DATA / "bytecode_rbc_det5.mod", d / f"{name}.mod")
    else:
        (d / f"{name}.mod").write_text(text)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pydyn.dynare(d / f"{name}.mod", replicate_dynare_bugs=replicate)


def solver_text(opts):
    t = (DATA / "bytecode_rbc_det5.mod").read_text()
    return t.replace("perfect_foresight_solver;", f"perfect_foresight_solver({opts});")


def test_rbc_det5_is_dynares_path(tmp_path, spy):
    r = run(tmp_path)
    e = np.asarray(farr(r.oo_["endo_simul"]), float)
    for c, (k, cons, et) in REF.items():
        assert e[0, c] == pytest.approx(k, rel=1e-11) and e[3, c] == pytest.approx(cons, rel=1e-11)
        assert e[6, c] == pytest.approx(et, rel=1e-11)
    names = [n for n, _ in spy]
    assert ("dynamic", "block_decomposed") in names and ("dynamic", "evaluate") in names


@pytest.mark.parametrize("algo", [2, 3])
def test_stack_solve_algos_that_need_matlab_are_refused(tmp_path, algo):
    t = solver_text(f"stack_solve_algo={algo}").replace("model(block,bytecode,cutoff=0)", "model(bytecode)")
    with pytest.raises(Exception, match="bytecode option"):
        run(tmp_path, t)


@pytest.mark.parametrize("block,name", [(True, "rb6"), (False, "rn1")])
def test_lbj_runs_with_the_bytecode_option_and_equals_octave(tmp_path, block, name):
    """stack_solve_algo 1 and 6 with the bytecode option are Dynare's MATLAB code (sim1_lbj.m, or solve_block_decomposed_problem.m with
    ``block``) calling the MEX file's ``evaluate``: ported (``pydyn/lbj.py``, ``pydyn/block_decomposed.py``)."""
    ref = np.load(DATA / "lbj_block_octave.npz")
    t = solver_text("stack_solve_algo=%d" % (6 if block else 1))
    t = t if block else t.replace("model(block,bytecode,cutoff=0)", "model(bytecode)")
    prev = reflapack.set_exact(True)
    try:
        r = run(tmp_path, t)
    finally:
        reflapack.set_exact(prev)
    assert np.abs(np.asarray(farr(r.oo_["endo_simul"]), float) - ref[name + "_y"]).max() <= (0 if reflapack.available() else 1e-9)


@pytest.mark.parametrize("algo", [8, 9, 10])
def test_stack_solve_algo_8_to_10_stop_as_in_dynare(tmp_path, algo):
    with pytest.raises(Exception, match="not compatible with stack_solve_algo"):
        run(tmp_path, solver_text(f"stack_solve_algo={algo}"))


def test_markowitz_and_minimal_solving_periods_reach_the_mex_file(tmp_path, spy):
    run(tmp_path, solver_text("markowitz=0.3, minimal_solving_periods=4"))
    o = simulate_options(spy)
    assert o["markowitz"] == 0.3 and o["minimal_solving_periods"] == 4


def test_defaults_are_dynares(tmp_path, spy):
    run(tmp_path)
    o = simulate_options(spy)
    assert o["markowitz"] == 0.5 and o["minimal_solving_periods"] == 1 and o["dynatol"]["f"] == 1e-5 and o["stack_solve_algo"] == 0


def test_linear_approximation_and_endogenous_terminal_period_are_dynares_errors(tmp_path):
    for opt in ("linear_approximation", "endogenous_terminal_period"):
        with pytest.raises(Exception, match="not available with the bytecode option"):
            run(tmp_path, solver_text(opt))


def test_stack_solve_algo_7_fails_inside_the_mex_file(tmp_path):
    t = solver_text("stack_solve_algo=7").replace("error('Perfect foresight simulation failed')", "disp('failed as in Dynare')")
    r = run(tmp_path, t)
    assert not bool(np.asarray(farr(r.oo_["deterministic_simulation"]["status"])).ravel()[0])


STATIC = """
var y c k;
varexo e;
parameters alpha beta delta;
alpha = 0.36; beta = 0.99; delta = 0.025;
model(bytecode);
1/c = beta/c(+1)*(alpha*k^(alpha-1)+1-delta);
k = y - c + (1-delta)*k(-1);
y = k(-1)^alpha + e;
end;
initval;
y = 2; c = 1.5; k = 20; e = 0;
end;
steady(%s);
"""


def steady_of(tmp_path, opts):
    r = run(tmp_path, STATIC % opts, name="byte_static")
    return np.asarray(farr(r.oo_["steady_state"]), float).ravel()


@pytest.mark.parametrize("algo", [5, 6, 2, 4, 0, 1, 3, 9, 12])
def test_static_steady_state_through_the_mex_file(tmp_path, spy, algo):
    ys = steady_of(tmp_path, f"solve_algo={algo}" + (", tolf=1e-10" if algo == 0 else ""))   # fsolve's own relative test stops early
    k = ((1 / 0.99 - 1 + 0.025) / 0.36) ** (1 / (0.36 - 1))
    assert ys[2] == pytest.approx(k, rel=1e-4)          # dynare_solve and the MEX solvers stop at solve_tolf
    names = [n for n, _ in spy]
    # solve_algo 5 and 6 are the MEX file's own solvers; the others run dynare_solve on the MEX file's residual and Jacobian
    assert (("static",) in names) == (algo in (5, 6))
    assert ("evaluate", "static") in names


@pytest.mark.parametrize("algo", [7, 8])
def test_static_gmres_and_bicgstab_are_refused(tmp_path, algo):
    with pytest.raises(Exception, match="GMRES/BiCGStab"):
        steady_of(tmp_path, f"solve_algo={algo}")


def test_missing_library_is_a_refusal_not_a_fallback(tmp_path, monkeypatch):
    monkeypatch.setattr(bc, "available", lambda: False)
    with pytest.raises(Exception, match="bytecode"):
        run(tmp_path)


def test_mex_api_strings_cells_and_struct_arrays():
    from pydyn.korder import mex_call
    with pytest.raises(korder.MexError, match="bytecode|argument"):
        mex_call("bytecode", 1, "dynamic", {"fname": "nowhere", "endo_names": ["a"]}, {})


def test_steady_markowitz_is_used_for_the_terminal_steady_state(tmp_path, spy):
    t = (STATIC % "solve_algo=5").replace("y = k(-1)^alpha + e;", "y = k(-1)^alpha + e;") + """
endval;
e = 0.01;
end;
perfect_foresight_setup(periods=10, endval_steady);
perfect_foresight_solver(steady_markowitz=0.2, markowitz=0.7, steady_solve_algo=5);
"""
    run(tmp_path, t, name="byte_endval")
    static_solves = [os_[0] for names, os_ in spy if names == ("static",)]
    assert static_solves and static_solves[-1]["markowitz"] == 0.2          # the terminal steady state: steady_markowitz
    assert simulate_options(spy)["markowitz"] == 0.7                       # the simulation: markowitz
