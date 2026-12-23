"""Options written in the .mod file are either acted on or reported: nothing that changes results is
dropped silently. Expected values marked "Dynare" were checked against Dynare 7.2 in the audit."""
import os
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest

import pydyn
from pydyn import smoother
from pydyn.estimation import Estimation
from pydyn.options import UnsupportedOptionWarning

EXAMPLES = Path(os.environ.get("PYDYN_EXAMPLES", "/home/claude/dl/src72/examples"))
REF = Path(__file__).resolve().parent.parent / "reference"


def build(tmp_path, text, name="m"):
    f = tmp_path / f"{name}.mod"
    f.write_text(text)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pydyn.Model(pydyn.run_preprocessor(f))


RBC = """var c k a; varexo e; parameters beta alpha delta rho;
beta=0.99; alpha=0.33; delta=0.025; rho=0.9;
model;
1/c = beta/c(+1)*(alpha*exp(a(+1))*k^(alpha-1) + 1 - delta);
c + k = exp(a)*k(-1)^alpha + (1-delta)*k(-1);
a = rho*a(-1) + e;
end;
steady_state_model;
a = 0; k = ((1/beta - 1 + delta)/alpha)^(1/(alpha-1)) %s; c = k^alpha - delta*k;
end;
shocks; var e; stderr 0.01; end;
%s
"""


def test_qz_criterium_from_the_mod_file(tmp_path):
    text = "var x; varexo e; model; x = 1.02*x(-1) + e; end;\nshocks; var e; stderr 1; end;\n%s"
    m = build(tmp_path, text % "stoch_simul(order=1, qz_criterium=1.05, irf=0);", "a")
    np.testing.assert_allclose(pydyn.first_order(m).ghx, [[1.02]])                      # Dynare
    m = build(tmp_path, text % "stoch_simul(order=1, irf=0);", "b")
    with pytest.raises(pydyn.perturbation.BlanchardKahnError):
        pydyn.first_order(m)
    np.testing.assert_allclose(pydyn.first_order(m, qz_criterium=1.05).ghx, [[1.02]])


def test_order_and_pruning_default_to_the_mod_file(tmp_path):
    try:
        pydyn.korder.load_library()
    except FileNotFoundError:
        pytest.skip("libpydyn_korder.so not built")
    m = build(tmp_path, RBC % ("", "stoch_simul(order=2, pruning, irf=0);"))
    dr = pydyn.k_order(m)
    assert dr["order"] == 2 and dr["pruning"] is True
    shocks = np.random.default_rng(0).standard_normal((200, 1)) * 0.05
    pruned, unpruned = pydyn.simulate(dr, shocks, pruning=True), pydyn.simulate(dr, shocks, pruning=False)
    assert np.max(np.abs(pruned - unpruned)) > 1e-6
    np.testing.assert_array_equal(pydyn.simulate(dr, shocks), pruned)                  # follows the solved rule
    assert pydyn.k_order(m, pruning=False)["pruning"] is False


def test_loglinear_is_honoured_from_the_mod_file(tmp_path):
    """Validated against Dynare in tests/test_loglinear.py; here only that the option is picked up.
    This model has a = 0 in the steady state, which Dynare also refuses to loglinearise."""
    m = build(tmp_path, RBC % ("", "stoch_simul(order=1, loglinear, irf=0);"))
    with pytest.raises(pydyn.perturbation.LoglinearError, match="not strictly positive: a"):
        pydyn.first_order(m)
    assert not pydyn.first_order(m, loglinear=False).loglinear


def test_steady_state_tolerance_follows_dynare(tmp_path):
    exact = build(tmp_path, RBC % ("", "steady;"), "exact")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ys, _ = pydyn.steady_state(exact)
    rough = build(tmp_path, RBC % ("+ 1e-4", "steady;"), "rough")          # residual between 1e-8 and Dynare's 6e-6
    with pytest.warns(UnsupportedOptionWarning, match="accepted with max"):
        pydyn.steady_state(rough)
    with pytest.raises(pydyn.SteadyStateError):
        pydyn.steady_state(rough, tol=1e-12)
    wrong = build(tmp_path, RBC % ("+ 0.5", "steady;"), "wrong")
    with pytest.raises(pydyn.SteadyStateError):
        pydyn.steady_state(wrong)
    tight = build(tmp_path, RBC % ("+ 1e-6", "steady(tolf=1e-13);"), "tight")
    with pytest.raises(pydyn.SteadyStateError):
        pydyn.steady_state(tight)
    nocheck = build(tmp_path, RBC % ("+ 0.5", "steady(nocheck);"), "nocheck")
    pydyn.steady_state(nocheck)


def test_linear_estimation_and_smoother_refuse_occbin_models(tmp_path):
    shutil.copy(EXAMPLES / "occbin" / "rbc_occbin.mod", tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = pydyn.Model(pydyn.run_preprocessor(tmp_path / "rbc_occbin.mod"))
    with pytest.raises(NotImplementedError, match="occbin_constraints"):
        smoother.smooth(m, data=np.zeros((10, 1)), varobs=["log_C"])
    with pytest.raises(NotImplementedError, match="occbin_constraints"):
        Estimation(m)


def test_perfect_foresight_options(tmp_path):
    base = (EXAMPLES / "perfect_foresight" / "perfect_foresight_rbc.mod").read_text()
    i = base.index("perfect_foresight_solver")
    j = base.index(";", i)
    m = build(tmp_path, base[:i] + "perfect_foresight_solver(tolf=1e-4, maxit=1, stack_solve_algo=0)" + base[j:], "a")
    with pytest.raises(pydyn.PerfectForesightError):           # maxit=1 from the file is honoured; stack_solve_algo=0 is acted upon
        pydyn.perfect_foresight(m)
    assert pydyn.perfect_foresight(m, maxit=50).max_residual < 1e-4


def test_estimation_reports_options_it_does_not_act_on(tmp_path):
    for f in REF.glob("est_nk*"):
        if f.suffix in (".mod", ".m", ".csv"):
            shutil.copy(f, tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = pydyn.Model(pydyn.run_preprocessor(tmp_path / "est_nk.mod"))
    with pytest.warns(UnsupportedOptionWarning, match="posterior_sampling_method"):
        Estimation(m, posterior_sampling_method="dime_mcmc")                   # slice etc.: pydyn.samplers


def test_options_accumulate_in_file_order(tmp_path):
    """R23. Dynare writes the options of each statement into options_, where they stay until a later
    statement sets them again (reference/opt_acc.mod, Dynare 7.2 options_ saved by
    reference/r_options.m). The second stoch_simul keeps hp_filter=1600 and ar=2 of the first, so
    oo_.var is the HP-filtered variance (pydyn used the last statement's options only: unfiltered,
    off by 0.6); check(tolf=1e-9) sets the steady-state tolerance, steady(maxit=30) adds to
    steady(solve_algo=9); check's qz_zero_threshold, after stoch_simul's, wins. Measured: steady state
    identical, var 4e-16, autocorrelations 1.5e-14."""
    from scipy.io import loadmat
    from pydyn import options as O
    r = loadmat(REF / "clean_opt_acc.mat", squeeze_me=True)
    shutil.copy(REF / "opt_acc.mod", tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = pydyn.Model(pydyn.run_preprocessor(tmp_path / "opt_acc.mod"))
    so = O.stoch_options(m)
    assert so["hp_filter"] == r["hp_filter"] and so["ar"] == r["ar"] and so["order"] == r["order"]
    assert so["qz_zero_threshold"] == r["qz_zero_threshold"]
    st = O.steady_options(m)
    assert st["solve_algo"] == r["solve_algo"] and st["steady.maxit"] == r["steady_maxit"]
    assert st["solve_tolf"] == r["solve_tolf"]
    assert [k for k, _ in m.options_sequence] == ["steady", "stoch_simul", "check", "steady", "stoch_simul"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ys, _ = pydyn.steady_state(m)
        mo = pydyn.moments.theoretical_moments(m)
    np.testing.assert_allclose(ys, r["ys"], rtol=1e-12, atol=1e-14)
    assert mo.filter == "hp" and mo.ar == 2
    np.testing.assert_allclose(mo.var, r["var"], rtol=1e-9, atol=1e-15)
    np.testing.assert_allclose(mo.autocorr[0], r["autocorr1"], rtol=1e-9, atol=1e-14)
    np.testing.assert_allclose(mo.autocorr[1], r["autocorr2"], rtol=1e-9, atol=1e-14)
    # options changed after loading still take precedence; an emptied kind does not contribute
    m.options["stoch_simul"]["ar"] = 4
    assert O.stoch_options(m)["ar"] == 4
    m.options["check"] = {}
    assert O.stoch_options(m)["qz_zero_threshold"] == 1e-7


def test_options_changed_by_hand_are_noticed(tmp_path):
    """The accumulated options and what the steady state works out of them are kept between calls; any change by hand counts at once."""
    from pydyn import options as opt, steady
    from pydyn.perturbation import BlanchardKahnError, first_order
    m = build(tmp_path, RBC % ("", "steady(tolf=1e-7);\ncheck;\nstoch_simul(order=1,irf=0,nograph,qz_criterium=1.01);"), "byhand")

    def fresh(kinds):
        got, ref = opt.accumulated(m, kinds), opt._accumulate(m, kinds)
        assert got == ref and list(got) == list(ref) and all(got[k] is ref[k] for k in ref)
        return got
    kinds = ("check", "stoch_simul", "estimation", "calib_smoother")
    assert fresh(kinds)["qz_criterium"] == 1.01 and opt.qz_criterium(m) == 1.01
    fresh(kinds)["qz_criterium"] = 5                          # the caller's copy
    assert opt.qz_criterium(m) == 1.01
    m.options["stoch_simul"]["qz_criterium"] = 1.02           # a value
    assert fresh(kinds)["qz_criterium"] == 1.02 and opt.qz_criterium(m) == 1.02
    m.options["estimation"] = {"qz_criterium": 1.5}           # a new option
    assert opt.qz_criterium(m) == 1.5
    del m.options["estimation"]["qz_criterium"]               # taken away again
    assert opt.qz_criterium(m) == 1.02
    m.options["stoch_simul"] = {}                             # a kind emptied
    assert "qz_criterium" not in fresh(kinds) and opt.qz_criterium(m) == 1.0 + 1e-6
    m.matlab_options_log.append((99, "qz_criterium", 1.25))   # a MATLAB line
    assert opt.qz_criterium(m) == 1.25
    m.matlab_options_log.pop()
    assert opt.qz_criterium(m) == 1.0 + 1e-6
    m.options["stoch_simul"]["order"] = True                  # equal to 1, another object
    assert fresh(kinds)["order"] is True

    first_order(m)
    m.options["stoch_simul"]["qz_criterium"] = 0.5            # now a stable root counts as unstable
    with pytest.raises(BlanchardKahnError):
        first_order(m)
    del m.options["stoch_simul"]["qz_criterium"]
    first_order(m)

    def tol():
        seen = []
        keep = steady._steady_state, steady._dynare_steady_state_file
        steady._steady_state = lambda model, p, g, x, tol, **kw: (seen.append((tol, kw["solve_algo"], kw["maxit"])), keep[0](model, p, g, x, tol=tol, **kw))[1]
        steady._dynare_steady_state_file = lambda model, p, x, c, t: (seen.append((t, None, None)), keep[1](model, p, x, c, t))[1]
        try:
            pydyn.steady_state(m)
        finally:
            steady._steady_state, steady._dynare_steady_state_file = keep
        return seen[0]
    first = tol()
    assert first[0] == 1e-7 and tol() == first
    m.options["steady"]["solve_tolf"] = 1e-6
    assert tol()[0] == 1e-6
    m.options["steady"]["solve_tolf"] = np.array([1e-5])      # an array can change in place
    assert tol()[0] == 1e-5
    m.options["steady"]["solve_tolf"][0] = 1e-4
    assert tol()[0] == 1e-4
    del m.options["steady"]["solve_tolf"]
    m.options_sequence = [(k, o) for k, o in m.options_sequence if k != "steady"]
    m.matlab_options_log.append((99, "solve_tolf", 1e-3))
    assert tol()[0] == 1e-3
