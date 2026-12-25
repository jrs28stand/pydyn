"""Fixes of the second pass over the acceptance sweep's wrong and refused files (docs/WRONGS_NOTES.md).  Numbers marked
"Dynare" come from Dynare 7.2 under Octave 8.4 for the same .mod text; tests that need Dynare's own tests folder skip
without it (``DYNARE_SRC``)."""
import os
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest

import pydyn

SRC = Path(os.environ.get("DYNARE_SRC", "/home/claude/dl/src72")) / "tests"
needs_suite = pytest.mark.skipif(not (SRC / "kalman" / "likelihood_from_dynare" / "fs2000ns_model.inc").exists(),
                                 reason="Dynare's tests folder is not available")


def run(path):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pydyn.dynare(str(path))


AR = """var y z; varexo e u;
parameters rho phi;
rho = 0.5; phi = 0.2;
model;
y = rho*y(-1) + e;
z = phi*z(-1) + u;
end;
shocks; var e; stderr 0.1; var u; stderr 0.2; end;
steady;
varobs y;
"""


def test_estimated_params_blocks_are_concatenated_removed_and_overwritten(tmp_path):
    """Several estimated_params blocks add to estim_params_ (a repeated entry is an error), estimated_params_remove deletes
    entries (it is an error for one that is not estimated), and ``estimated_params(overwrite)`` starts again; the .mod code
    sees estim_params_ in Dynare's layout (row: index, init, lower, upper, prior shape, mean, std, p3, p4, jscale)."""
    f = tmp_path / "blocks.mod"
    f.write_text(AR + """
estimated_params;
rho, beta_pdf, 0.5, 0.1;
stderr e, inv_gamma_pdf, 0.1, inf;
end;
estimated_params_remove;
stderr e;
end;
estimated_params;
phi, beta_pdf, 0.2, 0.1;
stderr u, inv_gamma_pdf, 0.2, inf;
end;
if size(estim_params_.param_vals, 1) ~= 2 || size(estim_params_.var_exo, 1) ~= 1 || size(estim_params_.var_endo, 1) ~= 0
    error('wrong number of entries')
end
if estim_params_.param_vals(1, 1) ~= 1 || estim_params_.param_vals(2, 1) ~= 2 || estim_params_.var_exo(1, 1) ~= 2
    error('wrong indices')
end
if estim_params_.param_vals(2, 6) ~= 0.2 || estim_params_.param_vals(2, 5) ~= 1 || ~isnan(estim_params_.param_vals(2, 2))
    error('wrong values')
end
""")
    r = run(f)
    assert [e.get("param") or e.get("var") for e in r.model.estimated_entries()] == ["rho", "phi", "u"]
    # overwrite: the block replaces what came before (the option is not in the preprocessor's JSON; read from the .mod text)
    g = tmp_path / "over.mod"
    g.write_text(AR + """
estimated_params;
rho, beta_pdf, 0.5, 0.1;
stderr e, inv_gamma_pdf, 0.1, inf;
end;
estimated_params(overwrite);
phi, beta_pdf, 0.2, 0.1;
end;
if size(estim_params_.param_vals, 1) ~= 1 || size(estim_params_.var_exo, 1) ~= 0
    error('overwrite did not replace the earlier block')
end
""")
    r = run(g)
    assert [e.get("param") for e in r.model.estimated_entries()] == ["phi"]
    h = tmp_path / "twice.mod"
    h.write_text(AR + "estimated_params; rho, beta_pdf, 0.5, 0.1; end;\nestimated_params; rho, beta_pdf, 0.5, 0.1; end;\n")
    with pytest.raises(pydyn.ResultsError, match="specified twice"):
        run(h)
    k = tmp_path / "notest.mod"
    k.write_text(AR + "estimated_params; rho, beta_pdf, 0.5, 0.1; end;\nestimated_params_remove; phi; end;\n")
    with pytest.raises(pydyn.ResultsError, match="is not estimated"):
        run(k)


@needs_suite
def test_estimated_params_remove_file_of_dynare_runs(tmp_path):
    """estimation/fs2000_estimated_params_remove.mod: the file itself stops with an error unless estim_params_ has 2 var_exo, 7
    param_vals and no var_endo, corrn or corrx after the estimation (Dynare 7.2 runs it)."""
    shutil.copy(SRC / "estimation" / "fs2000_estimated_params_remove.mod", tmp_path)
    shutil.copy(SRC / "estimation" / "fsdat_simul.m", tmp_path) if (SRC / "estimation" / "fsdat_simul.m").exists() else \
        shutil.copy(SRC / "fs2000" / "fsdat_simul.m", tmp_path)
    r = run(tmp_path / "fs2000_estimated_params_remove.mod")
    assert len(r.model.estimated_entries()) == 9


def test_user_has_octave_package_answers_for_the_reference_installation(tmp_path):
    f = tmp_path / "pk.mod"
    f.write_text(AR + """
if ~user_has_octave_package('optim', '1.6') || ~user_has_octave_package('control') || ~user_has_octave_package('optim')
    error('optim 1.6.2 and control 4.0.1 are in the reference Octave')
end
if user_has_octave_package('optim', '1.7') || user_has_octave_package('nonexistent_package')
    error('not installed or too old')
end
""")
    run(f)


DATA_AR = """var y; varexo e;
parameters rho;
rho = 0.5;
model;
y = rho*y(-1) + e;
end;
shocks; var e; stderr 0.1; end;
steady;
varobs y;
estimated_params;
rho, 0.4;
stderr e, 0.12;
end;
"""


def test_estimation_writes_the_mode_file_and_reads_it_back(tmp_path):
    """dynare_estimation_1.m saves <name>/Output/<name>_mode.mat (xparam1, hh, parameter_names, fval) after an optimiser run; a later
    ``mode_file=`` of Dynare's names (SE_e) reads it, also from another .mod file (kalman_filter_smoother/algo2 reads algo1's)."""
    from scipy.io import loadmat
    rng = np.random.default_rng(1)
    y = np.zeros(120)
    for t in range(1, 120):
        y[t] = 0.6 * y[t - 1] + 0.1 * rng.standard_normal()
    (tmp_path / "data.m").write_text("y = [" + ";".join(repr(float(v)) for v in y) + "];\n")
    (tmp_path / "a.mod").write_text(DATA_AR + "estimation(datafile=data, mode_compute=4, nograph, order=1, silent_optimizer);\n")
    r = run(tmp_path / "a.mod")
    mf = tmp_path / "a" / "Output" / "a_mode.mat"
    d = loadmat(mf, squeeze_me=True)
    names = [str(x) for x in np.atleast_1d(d["parameter_names"])]
    assert names == ["stderr e", "rho"]          # bayestopt_.name of Dynare 7.2
    np.testing.assert_allclose(d["xparam1"], np.asarray(r.oo_["posterior"]["optimization"]["mode"]).ravel(), rtol=1e-12)
    assert d["hh"].shape == (2, 2) and np.isfinite(float(d["fval"]))
    (tmp_path / "b.mod").write_text(DATA_AR + "estimation(datafile=data, mode_compute=0, mode_file='a/Output/a_mode', nograph, order=1);\n")
    r2 = run(tmp_path / "b.mod")
    np.testing.assert_allclose(np.asarray(r2.oo_["posterior"]["optimization"]["mode"]).ravel(), d["xparam1"], rtol=1e-12)


def test_correlation_between_measurement_errors_without_variance_is_no_measurement_error(tmp_path):
    """``corr y, z = 0.5`` of two observed variables whose measurement-error variances are zero gives M_.H = 0: the theoretical
    moments are those of the model (fs2000_uncorr_ME.mod has this in its shocks block)."""
    f = tmp_path / "me.mod"
    f.write_text(AR.replace("varobs y;", "varobs y z;").replace("end;\nsteady;", "corr y, z = 0.5;\nend;\nsteady;")
                 + "stoch_simul(order=1, irf=0, nograph);\n")
    r = run(f)
    np.testing.assert_allclose(np.asarray(r.oo_["var"]).diagonal(), [0.1 ** 2 / (1 - 0.25), 0.2 ** 2 / (1 - 0.04)], rtol=1e-10)


@needs_suite
def test_diffuse_filter_estimation_does_not_check_the_steady_state(tmp_path):
    """estimation(diffuse_filter) makes the preprocessor write options_.steadystate.nocheck = true (#400): the likelihood at a
    parameter vector where the steady state file's point is not a steady state of the unit-root model (gam ~= 0) is finite.
    Dynare 7.2 under Octave 8.4, kalman/likelihood_from_dynare/fs2000ns_uncorr_ME.mod's model, data from set_dynare_seed(2), mode of its
    first estimation as initial values, mode_compute=0, debug: oo_.likelihood_at_initial_parameters = -589.2534278920."""
    d = tmp_path
    shutil.copy(SRC / "kalman" / "likelihood_from_dynare" / "fs2000ns_model.inc", d)
    text = (SRC / "kalman" / "likelihood_from_dynare" / "fs2000ns_uncorr_ME.mod").read_text()
    head = text[:text.index("@#define mode_file_name")]
    init = """estimated_params_init;
stderr e_a, 1.0174e-02; stderr e_m, 2.0350e-03; stderr P_obs, 4.7750e-02; stderr Y_obs, 4.7758e-02;
corr e_m, e_a, -7.4941e-02; alp, 0.093094; gam, -0.17522; del, 0.15271;
end;
"""
    est = ("estimation(diffuse_filter,kalman_algo=3,silent_optimizer,mode_compute=0,order=1,datafile=fs_ns_dat_simul_uncorr_ME,"
           "nograph) m P c e W R k d y gy_obs;\n")
    f = d / "ns.mod"
    f.write_text(head + init + est)
    r = run(f)
    assert float(np.asarray(r.oo_["likelihood_at_initial_parameters"]).ravel()[0]) == pytest.approx(-589.2534278920, abs=1e-6)


@needs_suite
def test_diffuse_univariate_smoother_with_correlated_measurement_errors(tmp_path):
    """kalman_algo=4 with correlated measurement errors recomputes Pinf and Pstar for the expanded state vector.  The .mod files stop
    with an error unless the smoothed variables, shocks and measurement errors of the multivariate (kalman_algo=3) and the
    univariate diffuse smoother agree to 1e-8 (SmoothedVariables 5e-6) and the log likelihoods to 1e-6 (Dynare 7.2 runs them).

    The mode of the corr_ME file wanders in a flat likelihood (it depends on the last bits of the optimiser), and at one of the
    modes the univariate smoother lost its diffuse directions: for kalman_algo=4 DsgeSmoother.m calls compute_Pinf_Pstar with
    my_mf = find(any([Z I])), the observed states and the measurement-error states, not only the observed ones; with the
    smaller set the zeroing of the diffuse directions (an indexing that depends on the ordering) removed both (Pinf = 0, no
    diffuse period, smoothed measurement errors 0.2 away from the multivariate smoother and from Dynare/Octave at the same
    parameters, which agree to 1e-9)."""
    d = tmp_path
    for n in ("fs2000ns_model.inc", "fs2000ns_estimation_check.inc"):
        shutil.copy(SRC / "kalman" / "likelihood_from_dynare" / n, d)
    for n in ("fs2000ns_uncorr_ME", "fs2000ns_corr_ME"):
        shutil.copy(SRC / "kalman" / "likelihood_from_dynare" / (n + ".mod"), d)
    run(d / "fs2000ns_uncorr_ME.mod")
    run(d / "fs2000ns_corr_ME.mod")



@pytest.mark.skipif(not (SRC / "kalman_initial_state" / "fs2000_smoother_only_initial_state.mod").exists(),
                    reason="Dynare's tests folder is not available")
def test_estimation_without_estimated_params_and_filter_initial_state_with_the_diffuse_filter(tmp_path):
    """kalman_initial_state/fs2000_smoother_only_initial_state.mod: ``estimation(mode_compute=0, smoother)`` without an estimated_params
    block is the smoother at the calibration, here with filter_initial_state and kalman_algo 1 to 4 (diffuse ones applying T twice
    to the prescribed state in the diffuse phase).  Dynare 7.2 under Octave 8.4 (last statement, kalman_algo=4):
    oo_.Smoother.Init_State.m = 0.008861811422829371, oo_.SmoothedVariables.m(1:3) = [0.00548296 0.00756979 0.0190458].  pydyn gives
    these with replicate_dynare_bugs=True; by default it corrects the period-0 state (README, Dynare bugs pydyn corrects) and
    nothing else changes."""
    (tmp_path / "kalman_initial_state").mkdir()
    (tmp_path / "fs2000").mkdir()
    shutil.copy(SRC / "fs2000" / "fsdat_simul.m", tmp_path / "fs2000")
    for n in ("fs2000_smoother_only_initial_state.mod", "fs2000_common.inc"):
        shutil.copy(SRC / "kalman_initial_state" / n, tmp_path / "kalman_initial_state")
    f = tmp_path / "kalman_initial_state" / "fs2000_smoother_only_initial_state.mod"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r_bug = pydyn.dynare(str(f), replicate_dynare_bugs=True)
        r = pydyn.dynare(str(f))
    for res, init_ok in ((r_bug, True), (r, False)):
        oo = res.oo_
        np.testing.assert_allclose(np.asarray(oo["SmoothedVariables"]["m"]).ravel()[:3], [0.00548296, 0.00756979, 0.0190458], atol=5e-9)
        got = float(np.asarray(oo["Smoother"]["Init_State"]["m"]).ravel()[0])
        assert (abs(got - 0.008861811422829371) < 1e-9) == init_ok


@pytest.mark.skipif(not (SRC / "kalman_initial_state" / "fs2000_kalman_initial_2_lag.mod").exists(),
                    reason="Dynare's tests folder is not available")
def test_filter_initial_state_on_a_lagged_variable(tmp_path):
    """kalman_initial_state/fs2000_kalman_initial_2_lag.mod (m(-2) in the model, ``m(-1) = mst`` in filter_initial_state: the
    preprocessor files it under AUX_ENDO_LAG_0_1).  Dynare 7.2 under Octave 8.4: oo_.posterior.optimization.log_density =
    1215.328219443017 at its mode (below); pydyn's log posterior at that point equals it."""
    from pydyn.estimation import Estimation
    (tmp_path / "kalman_initial_state").mkdir()
    (tmp_path / "fs2000").mkdir()
    shutil.copy(SRC / "fs2000" / "fsdat_simul.m", tmp_path / "fs2000")
    shutil.copy(SRC / "kalman_initial_state" / "fs2000_common.inc", tmp_path / "kalman_initial_state")
    text = (SRC / "kalman_initial_state" / "fs2000_kalman_initial_2_lag.mod").read_text()
    head = text[:text.index("estimation(")]
    names = ["stderr e_a", "stderr e_m", "alp", "bet", "gam", "mst", "rho", "psi", "del"]
    x = [0.014198297287674841, 0.008930449712698456, 0.3284416715005297, 0.9913623365506113, 0.0034908523456714463,
         1.012496730601631, 0.2569014160111842, 0.8176092588835856, 0.017169180259288607]
    init = "estimated_params_init;\n" + "".join(f"{n},{v!r};\n" for n, v in zip(names, x)) + "end;\n"
    f = tmp_path / "kalman_initial_state" / "p.mod"
    f.write_text(head + init + "estimation(order=1,datafile='../fs2000/fsdat_simul',nobs=192,loglinear,mode_compute=0,nograph);\n")
    r = run(f)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        est = Estimation(r.model)
        assert est.log_posterior(est.x0) == pytest.approx(1215.328219443017, rel=1e-9)


def _run_m(code):
    from pydyn import matlab as M
    I = M.Interpreter(None)
    body, funcs = M.parse(code)
    I.base.funcs = funcs
    I.exec_block(body, I.base)
    return I


def test_elapsed_time_may_only_be_displayed():
    from pydyn import matlab as M
    # display-only use, including a branch on a comparison of two timings, is accepted
    I = _run_m("tic; a = toc; tic; b = toc;\ndisp(num2str(a))\nif a < b\n  disp('slower')\nend\nx = 1;")
    assert float(I.base.vars["x"]) == 1.0
    # a branch that assigns would make the result depend on the clock
    with pytest.raises(M.Unsupported):
        _run_m("tic; a = toc; tic; b = toc;\nif a < b\n  y = 1;\nend")
    # so does any numeric use of it
    with pytest.raises(M.Unsupported):
        _run_m("tic; a = toc; y = zeros(2,2) + a; w = abs(y);")


def test_simulated_moments_with_correlated_measurement_errors_as_disp_moments():
    """disp_moments.m draws the measurement errors with chol(M_.H(i_ME, i_ME)), correlations included
    (estimation/fs2000_calibrated_covariance: `var gy_obs, gp_obs = 0.00005;` then stoch_simul(periods=1000)).
    Before: refused ('theoretical moments with correlated measurement errors')."""
    import os
    import sys
    import tempfile
    from pathlib import Path
    import pytest
    name = "estimation/fs2000_calibrated_covariance"
    ref = Path(os.environ.get("PYDYN_ACCEPT_REF", "/home/claude/accept_ref"))
    if not (ref / f"{name}.mat").exists():
        pytest.skip("no Dynare reference for " + name)
    if not os.environ.get("DYNARE_PREPROCESSOR"):
        pytest.skip("Dynare 7.2 preprocessor not set")
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
    import accept_sweep as s
    with tempfile.TemporaryDirectory() as out:
        res = s.run_tests([name], out=out, ref=ref, timeout=600)
    assert res[name]["verdict"] in ("match", "partial"), res[name]["detail"]


def test_isequaln_treats_nan_as_equal():
    """Octave's isequaln: isequal with NaN == NaN (kalman_skewed/skew_in_estimated_params checks estim_params_.skew_exo with it)."""
    import pydyn.matlab as M
    I = M.Interpreter(None)
    body, funcs = M.parse("a = [1 NaN; 3 4]; r1 = isequal(a, a); r2 = isequaln(a, a); r3 = isequaln(a, [1 NaN 3 4]); "
                          "s.x = NaN; t.x = NaN; r4 = isequaln(s, t); r5 = isequaln(1, 1, 2); r6 = isequaln({NaN, 'a'}, {NaN, 'a'});")
    I.base.funcs = funcs
    I.exec_block(body, I.base)
    assert [bool(I.base.vars[k]) for k in ("r1", "r2", "r3", "r4", "r5", "r6")] == [False, True, False, True, False, True]


def test_skew_entries_in_estimated_params_are_not_read_as_stderr():
    """`skew eta_a, ...;` in estimated_params has "type": "skewness" in the preprocessor's JSON, and the keys of `stderr eta_a` otherwise: two
    different parameters."""
    from pydyn.declared import Declared
    d = Declared(None)
    e = {"var": "eta_a", "init_val": "NaN", "lower_bound": 0, "upper_bound": 1, "prior_distribution": 3, "mean": 1, "std": 0.1, "p3": "NaN",
         "p4": "NaN", "jscale": "NaN"}
    d.execute({"statementName": "estimated_params", "params": [{**e, "type": "skewness"}, e]})
    d.execute({"statementName": "estimated_params_init", "params": [{"var": "eta_a", "type": "skewness", "init_val": 0.5}]})
    assert [x["init_val"] for x in d.estimated][0] == 0.5 and d.estimated[1]["init_val"] != 0.5
    d.execute({"statementName": "estimated_params_remove", "params": [{"var": "eta_a"}]})
    assert [x.get("type") for x in d.estimated] == ["skewness"]
