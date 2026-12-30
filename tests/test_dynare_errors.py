"""pydyn.dynare_errors: get_error_message.m and print_info.m of Dynare 7.2.

tests/data/dynare_errors/octave_messages.txt holds get_error_message's text under Octave 8.4 for every code 0..450 (info(2) =
0.123456, info(3) = 7) and the special forms (NaN and Inf in %5.4f, options_.linear, qz_zero_threshold, the parameter names of
code 8 from the global M_); made by gen.m beside it.
"""
from pathlib import Path

import numpy as np
import pytest

from pydyn.dynare_errors import DynareInfoError, get_error_message, print_info

DATA = Path(__file__).resolve().parent / "data" / "dynare_errors"


def _cases():
    txt = (DATA / "octave_messages.txt").read_text()
    for block in txt.split("#CASE ")[1:]:
        head, rest = block.split("\n", 1)
        vals, flag = head.split("|")
        yield [float(x) for x in vals.split()], int(flag), rest.rsplit("\n#END", 1)[0]


def test_every_message_is_octaves():
    n = 0
    for info, flag, msg in _cases():
        opt = {"linear": flag & 1, "qz_zero_threshold": 1e-3 if flag & 2 else 1e-6}
        if info[0] == 314:                                # pydyn's own code (occbin max_rule_size); Dynare has none with this number
            assert "explode" in get_error_message(info, opt) and "shouldn't happen" in msg
        else:
            assert get_error_message(info, opt, ["alpha", "beta", "gamma"]) == msg, info
        n += 1
    assert n == 458


def test_print_info_stops_unless_noprint():
    print_info([3, 1.5], True)
    print_info(np.array([[4, 0]]), 1)
    with pytest.raises(DynareInfoError, match="Blanchard & Kahn conditions are not satisfied: indeterminacy.") as e:
        print_info([4, 0.2], False)
    assert e.value.info == [4, 0.2] and e.value.matlab_message.startswith("Blanchard")
    with pytest.raises(ValueError, match="Likelihood is Inf"):
        print_info(50, 0, error=ValueError)


def _run_m(code):
    from pydyn import matlab as M
    I = M.Interpreter(None)
    body, funcs = M.parse(code)
    I.base.funcs = funcs
    I.exec_block(body, I.base)
    return I


def test_matlab_builtins():
    """print_info and get_error_message called from MATLAB code of a .mod file (print_info used to be a no-op there)."""
    I = _run_m("o.linear = 1; o.qz_zero_threshold = 1e-6;\nm = get_error_message([20 0.5], o);\nprint_info([3 1], 1, o);\n"
               "try\n  print_info([22 0], 0, o);\n  e = 'no error';\ncatch err\n  e = err.message;\nend")
    v = I.base.vars
    assert v["m"] == get_error_message([20, 0.5], {"linear": 1})
    assert v["e"] == "The steady state has NaNs or Inf."


def test_initial_estimation_checks_stop_with_dynares_message(tmp_path):
    """initial_estimation_checks.m (lines 263-273): a failure of the likelihood at the initial values (here indeterminacy, phi =
    0.5) is print_info(info, options_.noprint): Dynare 7.2 under Octave 8.4 prints 'Error in computing likelihood for initial
    parameter values' and stops with 'Blanchard & Kahn conditions are not satisfied: indeterminacy.'."""
    import shutil
    import warnings
    import pydyn
    src = DATA / "nk"
    shutil.copy(src / "nkdat.m", tmp_path)
    text = (src / "nk.mod").read_text()
    (tmp_path / "bad.mod").write_text(text.replace("@{PHI0}", "0.5"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(pydyn.results.ResultsError) as e:
            pydyn.dynare(tmp_path / "bad.mod")
    assert e.value.matlab_message == "Blanchard & Kahn conditions are not satisfied: indeterminacy."


@pytest.mark.parametrize("mod,msg", [
    ("ss.mod", "Blanchard & Kahn conditions are not satisfied: indeterminacy."),           # stoch_simul.m: print_info
    ("st.mod", "Impossible to find the steady state (the sum of squared residuals of the static equations is 9.0000). Either "
               "the model doesn't have a steady state, there are an infinity of steady states, or the guess values are too far "
               "from the solution"),                                                    # steady.m: print_info
    ("calib_bk.mod", "Blanchard & Kahn conditions are not satisfied: indeterminacy."),     # DsgeSmoother.m: print_info
    (None, None),
])
def test_commands_stop_with_dynares_messages(tmp_path, mod, msg):
    """Dynare 7.2 under Octave 8.4 on the same files (15 Dec 2026): the messages of print_info; check.m does not stop on the
    Blanchard-Kahn conditions (chk.mod: check, then stoch_simul(noprint), runs to the end)."""
    import shutil
    import warnings
    import pydyn
    src = DATA / "cmds"
    for f in src.iterdir():
        shutil.copy(f, tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if mod is None:
            pydyn.dynare(tmp_path / "chk.mod")
            return
        with pytest.raises(pydyn.results.ResultsError) as e:
            pydyn.dynare(tmp_path / mod)
    assert e.value.matlab_message == msg


def test_logged_steady_state_at_calib_smoother(tmp_path):
    """Registered Dynare bug estimation-init-logged-steady-state: calib_smoother after stoch_simul(loglinear) solves the steady
    state from the logged values.  Octave 8.4: D4 (a = 1 starts from log(1) = 0, log(a) is NaN) stops with Dynare's two lines;
    D7 converges to 5.9999981229544037, 2.9999990614772019 and leaves options_.logged_steady_state = 1.  pydyn's default undoes
    the logged steady state first and warns."""
    import shutil
    import warnings
    import pydyn
    for f in (DATA / "logged").iterdir():
        shutil.copy(f, tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(pydyn.results.ResultsError) as e:
            pydyn.dynare(tmp_path / "D4.mod", replicate_dynare_bugs=True)
        assert e.value.matlab_message == "The steady state has NaNs or Inf."
        r = pydyn.dynare(tmp_path / "D7.mod", replicate_dynare_bugs=True)
        assert np.ravel(r.oo_["steady_state"]).tolist() == [5.9999981229544037, 2.9999990614772019]
        assert float(np.ravel(r.options_["logged_steady_state"])[0]) == 1.0
        # calib_smoother keeps stoch_simul's loglinear (options_ persists): Octave's smoothed a (in logs) and shock e
        v = np.concatenate([np.ravel(r.oo_["SmoothedVariables"]["a"]), np.ravel(r.oo_["SmoothedShocks"]["e"])])
        assert np.allclose(v, np.loadtxt(DATA / "logged" / "D7_octave_smoothed.txt"), rtol=0, atol=1e-14)
    with pytest.warns(pydyn.DynareBugWarning, match="calib_smoother, prior and a direct dynare_estimation_init"):
        r = pydyn.dynare(tmp_path / "D4.mod")
    assert np.allclose(np.ravel(r.oo_["steady_state"]), [2.0, 1.0], rtol=0, atol=1e-12)


def test_nonlinear_filter_unit_root_stops(tmp_path):
    """initial_estimation_checks.m (lines 263-267), order 2: the likelihood at the initial values fails and check() finds a unit
    root (x = x(-1) + e): Dynare 7.2 under Octave 8.4 stops with this message."""
    import shutil
    import warnings
    import pydyn
    for f in (DATA / "unit_root").iterdir():
        shutil.copy(f, tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(pydyn.results.ResultsError) as e:
            pydyn.dynare(tmp_path / "ur.mod")
    assert e.value.matlab_message == ("Your model has at least one unit root and you are using a nonlinear filter. Please set "
                                      "nonlinear_filter_initialization=3.")


def test_prior_moments_message(tmp_path, capsys):
    """cli/prior.m: 'Cannot solve the model on the prior mode (info = %d, %s)' with get_error_message's text (Octave 8.4)."""
    import shutil
    import warnings
    import pydyn
    for f in (DATA / "cmds").iterdir():
        shutil.copy(f, tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pydyn.dynare(tmp_path / "prior_bk.mod")
    assert ("Cannot solve the model on the prior mode (info = 4, Blanchard & Kahn conditions are not satisfied: indeterminacy.)"
            in capsys.readouterr().out)


def test_steady_failure_under_noprint_goes_on(tmp_path):
    """steady.m: print_info(info, options_.noprint): with options_.noprint = 1 Dynare 7.2 (Octave 8.4) goes on, oo_.steady_state
    being the point the solver returned (1 here)."""
    import shutil
    import warnings
    import pydyn
    for f in (DATA / "cmds").iterdir():
        shutil.copy(f, tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = pydyn.dynare(tmp_path / "st_np.mod")
    assert np.ravel(r.oo_["steady_state"]).tolist() == [1.0]


def _np_run(tmp_path, name):
    import shutil
    import warnings
    import pydyn
    for f in (DATA / "noprint").iterdir():
        shutil.copy(f, tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pydyn.dynare(tmp_path / name)


def test_noprint_occbin_solver_returns_what_dynare_leaves(tmp_path):
    """occbin.solver under noprint (Octave 8.4, simul_maxit=2 on occ_rbc_err): oo_.occbin.simul holds shocks_sequence (3x1),
    exo_pos, ys and error_flag = 311 only, and the run goes on."""
    r = _np_run(tmp_path, "occ_err_np.mod")
    s = r.oo_["occbin"]["simul"]
    assert list(s.keys()) == ["shocks_sequence", "exo_pos", "ys", "error_flag"]
    assert np.shape(s["shocks_sequence"]) == (3, 1) and float(s["exo_pos"]) == 1.0 and float(s["error_flag"]) == 311.0
    assert np.allclose(np.ravel(s["ys"]), [0, 1.16335, 0.353288, 3.53288, 0, 1.26211, -1.04047, 0.151306], atol=5e-6)


def test_noprint_calib_smoother_unsolvable_model(tmp_path):
    """DsgeSmoother.m returns before setting its outputs: under noprint Octave 8.4 stops with "'trend_addition' undefined"."""
    import pydyn
    with pytest.raises(pydyn.results.ResultsError) as e:
        _np_run(tmp_path, "calib_bk_np.mod")
    assert e.value.matlab_message == "'trend_addition' undefined"


def test_noprint_steady_state_model_failure_goes_on(tmp_path):
    """A steady_state_model block that does not solve the model (info 19): Octave 8.4 keeps its values (x = 3) under noprint."""
    r = _np_run(tmp_path, "ssm_np.mod")
    assert np.ravel(r.oo_["steady_state"]).tolist() == [3.0]


def test_posterior_irf_errordef():
    """PosteriorIRF_core1.m (lines 151-164): its own texts for info 1-5, get_error_message's otherwise."""
    from pydyn.dynare_errors import posterior_irf_errordef
    assert posterior_irf_errordef([4, 0.3]) == "Indeterminacy"
    assert posterior_irf_errordef(5) == "Rank condition  is not satisfied"
    assert posterior_irf_errordef([22, np.nan]) == "The steady state has NaNs or Inf."


# ------------------------------------------------------------------ prior_posterior_statistics_core.m's looser qz_criterium
def _qz_retry_draws(tmp_path, edit):
    """qz_retry/nkq.mod: 20 Metropolis draws by pydyn (-DPHASE=1), then ``edit(x2)`` on the stored draws, then the posterior
    smoother over all of them (-DPHASE=2: load_mh_file, sub_draws=20). The Octave references were made from the same files."""
    import shutil
    import warnings
    import scipy.io as sio
    import pydyn
    for f in (DATA / "qz_retry").glob("nk*"):
        shutil.copy(f, tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pydyn.dynare(tmp_path / "nkq.mod", "-DPHASE=1")
    f = tmp_path / "nkq" / "metropolis" / "nkq_mh1_blck1.mat"
    d = sio.loadmat(f)
    x = d["x2"]
    x[:, 0], x[:, 1] = 1.5, 0.5                                     # phi, rho
    edit(x)
    sio.savemat(f, {k: v for k, v in d.items() if not k.startswith("__")})
    return tmp_path / "nkq.mod", x


def _near_unit_roots(x):
    # info 3 at qz_criterium = 1+1e-6; the retry's 1+1e-5 solves draw 5 and stays for the later draws, so draw 10 (root 1+5e-5)
    # fails again and is solved with 1+1e-4
    x[5, 1], x[10, 1] = 1 + 3e-6, 1 + 5e-5


@pytest.mark.octave_exact
def test_posterior_draw_qz_retry(tmp_path):
    """prior_posterior_statistics_core.m (lines 230-235): a draw with info 3 is solved again with opts_local.qz_criterium =
    1 + (qz_criterium-1)*10, kept for the later draws and passed to DsgeSmoother. Reference: Dynare 7.2 / Octave 8.4 with line 233
    given the steady state; unchanged, Dynare stops there with "'endo_steady_state' undefined" (replicate_dynare_bugs)."""
    import warnings
    import pydyn
    mod, x = _qz_retry_draws(tmp_path, _near_unit_roots)
    ref = np.loadtxt(DATA / "qz_retry" / "octave_smoothed_mean.txt", comments="%")
    with pytest.warns(pydyn.DynareBugWarning, match="posterior-draw-qz-retry"):
        r = pydyn.dynare(mod, "-DPHASE=2")
    sm = r.oo_["SmoothedVariables"]["Mean"]
    got = np.column_stack([np.ravel(sm[v]) for v in ("y", "pi", "i", "u")])
    assert np.array_equal(got, ref)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(pydyn.results.ResultsError) as e:
            pydyn.dynare(mod, "-DPHASE=2", replicate_dynare_bugs=True)
    assert e.value.matlab_message == "'endo_steady_state' undefined"
    # the same loop through the library (posterior_smoother_statistics)
    from pydyn import estimation, posterior_moments as pm
    est = estimation.Estimation(pydyn.Model(pydyn.run_preprocessor(mod, extra_args=("-DPHASE=2",))))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = pm.posterior_smoother_statistics(est, params=x)
        with pytest.raises(RuntimeError, match="'endo_steady_state' undefined"):
            pm.posterior_smoother_statistics(est, params=x, replicate_dynare_bugs=True)
    assert res.var_names == ["y", "pi", "i", "u"]
    assert np.array_equal(np.asarray(res.smoothed_variables.mean, float), ref)


def test_posterior_draw_qz_retry_fails_again(tmp_path, capsys):
    """An indeterminate draw (phi = 0.5): the looser qz_criterium does not help; Dynare 7.2 (Octave 8.4, line 233 given the
    steady state) prints the draw's message, then DsgeSmoother's print_info stops the run."""
    import warnings
    import pydyn

    def indeterminate(x):
        x[3, 0] = 0.5
    mod, _ = _qz_retry_draws(tmp_path, indeterminate)
    capsys.readouterr()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(pydyn.results.ResultsError) as e:
            pydyn.dynare(mod, "-DPHASE=2")
    assert e.value.matlab_message == "Blanchard & Kahn conditions are not satisfied: indeterminacy."
    out = capsys.readouterr().out
    assert ("prior_posterior_statistics: One of the draws failed with the error:\n"
            "Blanchard & Kahn conditions are not satisfied: indeterminacy.\n"
            "prior_posterior_statistics: This should not happen. Please contact the developers.\n") in out


def test_osr_initial_evaluation(tmp_path, capsys):
    """o.mod: the model is indeterminate at the initial phi. osr/run.m's "if info~=0" never holds for osr.objective's info
    vector (info(3) = 0): Dynare 7.2 (Octave 8.4) prints "OSR: Initial value of the objective function: 1e+08", runs csminwel on
    the penalised objective and stops in the final stoch_simul (replicate_dynare_bugs).  Corrected (osr-initial-check-vector-info):
    print_info stops at the initial evaluation."""
    import shutil
    import warnings
    import pydyn
    for f in (DATA / "cmds").iterdir():
        shutil.copy(f, tmp_path)
    msg = "Blanchard & Kahn conditions are not satisfied: indeterminacy."
    with pytest.warns(pydyn.DynareBugWarning, match="osr-initial-check-vector-info"):
        with pytest.raises(pydyn.results.ResultsError) as e:
            pydyn.dynare(tmp_path / "o.mod")
    assert e.value.matlab_message == msg and str(e.value).startswith("osr: ")
    assert "OSR: Initial value" not in capsys.readouterr().out
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(pydyn.results.ResultsError) as e:
            pydyn.dynare(tmp_path / "o.mod", replicate_dynare_bugs=True)
    assert e.value.matlab_message == msg and str(e.value).startswith("stoch_simul: ")
    assert "\nOSR: Initial value of the objective function: 1e+08 \n" in capsys.readouterr().out
    from pydyn import optimal_policy as op
    m = pydyn.Model(pydyn.run_preprocessor(tmp_path / "o.mod"))
    m._replicate_dynare_bugs = True
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = op.osr(m)
    # Octave: "f at the beginning of new iteration, 100000001.3828437328", then "smallest step still improving too slow,
    # reversed gradient"; the parameter stays at 0.5
    assert abs(r.objective_function - 100000001.3828437328) < 1e-6 and r.x.tolist() == [0.5]
    assert r.message == "smallest step still improving too slow, reversed gradient"


def test_check_goes_on_after_a_rank_failure(tmp_path):
    """check.m runs resol with task 1: dyn_first_order_solver.m returns after the Blanchard-Kahn test, so a rank failure (info 5 of
    the solver) is no error there ("The rank condition is NOT verified."), and the driver stores oo_.dr.eigval (Octave 8.4)."""
    import shutil
    import warnings
    import pydyn
    shutil.copy(DATA / "cmds" / "rank.mod", tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = pydyn.dynare(tmp_path / "rank.mod")
    assert np.ravel(r.oo_["dr"]["eigval"]).tolist() == [0.5, 2.0]
    assert np.ravel(r.vars["x_after"]).tolist() == [0.5, 2.0]
