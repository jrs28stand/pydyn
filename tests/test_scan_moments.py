"""Settings that did nothing without a word: method_of_moments, the particle filter for the bound, partial information and estimated
initial states. Each is now honoured, refused as Dynare refuses it, or said."""
import re
import warnings

import numpy as np
import pytest

import pydyn
from pydyn.results import ResultsError

MOM = """var y x; varexo e u; parameters rho a; rho=0.8; a=0.5;
model; y=rho*y(-1)+e; x=a*y+0.3*x(-1)+u; end;
steady_state_model; y=0; x=0; end;
shocks; var e; stderr 0.1; var u; stderr 0.05; end;
varobs y x;
{block}
estimated_params; rho, 0.7, 0.01, 0.99{p1}; a, 0.4, 0, 2{p2}; end;
{pre}
method_of_moments(mom_method={method}, mode_compute=4{data}{opt});
"""
MOMENTS = "matched_moments; y*y; x*x; y*x; y*y(-1); x*x(-1); end;"
IRFS = "matched_irfs; var y; varexo e; periods 1 2 3; values 0.1 0.07 0.05; var x; varexo e; periods 1 2 3; values 0.05 0.06 0.05; end;"
PRIORS = (", beta_pdf, 0.7, 0.1", ", normal_pdf, 0.4, 0.3")


def mom(tmp_path, method, pre="", opt="", priors=False):
    """(the run, the messages about things that have no effect)"""
    r, y, x, Y, X = np.random.default_rng(3), 0.0, 0.0, [], []
    for _ in range(120):
        y = 0.8 * y + 0.1 * r.normal()
        x = 0.5 * y + 0.3 * x + 0.05 * r.normal()
        Y.append(y), X.append(x)
    from scipy.io import savemat
    savemat(tmp_path / "d.mat", dict(y=np.array(Y)[:, None], x=np.array(X)[:, None]))
    irf = method == "irf_matching"
    p1, p2 = PRIORS if priors else ("", "")
    (tmp_path / "m.mod").write_text(MOM.format(block=IRFS if irf else MOMENTS, data="" if irf else ", datafile=d", method=method,
                                               pre=pre, opt=opt, p1=p1, p2=p2))
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        out = pydyn.dynare(str(tmp_path / "m.mod"), quiet=True, nosave=True)
    return out, [str(w.message) for w in seen if "no effect" in str(w.message) or "does not use" in str(w.message)]


@pytest.mark.parametrize("method", ["gmm", "smm", "irf_matching"])
def test_observation_trends_stop_method_of_moments(tmp_path, method):
    # default_option_mom_values.m: isfield(options_,'trend_coeffs'); Octave 8.4 stops with this text
    with pytest.raises(ResultsError, match=f"{method.upper()} does not allow for trend in data"):
        mom(tmp_path, method, pre="observation_trends; y(0.1); end;")


@pytest.mark.parametrize("method, opt, names", [
    ("gmm", ", burnin=100, seed=5, drop=10, bartlett_kernel_lag=4", "method_of_moments(burnin, drop, seed)"),
    ("smm", ", burnin=100, relative_irf, logdata", "method_of_moments(relative_irf)"),
    ("irf_matching", ", weighting_matrix_scaling_factor=10, first_obs=20, replic=5", "method_of_moments(first_obs, weighting_matrix_scaling_factor)"),
    ("gmm", ", mh_nblocks=2, load_mh_file", "method_of_moments(load_mh_file, mh_nblocks): no effect in Dynare 7.2 or in pydyn: there are no priors"),
])
def test_options_of_another_estimator_are_said(tmp_path, method, opt, names):
    with_opt, said = mom(tmp_path, method, opt=opt)
    assert any(t.startswith(names) for t in said), said


def test_messages_leave_the_numbers_and_a_plain_run_is_quiet(tmp_path):
    plain, said = mom(tmp_path, "gmm")
    assert said == []
    other, said = mom(tmp_path, "gmm", pre="filter_initial_state; y(0)=1; end;\nhistval; y(0)=1; end;", opt=", seed=5, simulation_multiple=3")
    assert any(t.startswith("method_of_moments(seed, simulation_multiple)") for t in said)
    assert any("these blocks" in t and "filter_initial_state, histval" in t for t in said), said
    assert np.array_equal(plain.oo_["mom"]["gmm_mode"]["parameters"]["rho"], other.oo_["mom"]["gmm_mode"]["parameters"]["rho"])


def test_sampler_options_without_sampling(tmp_path):
    _, said = mom(tmp_path, "irf_matching", opt=", mh_nblocks=2, mh_drop=0.3", priors=True)
    assert said == ["method_of_moments(mh_drop, mh_nblocks): no effect in Dynare 7.2 or in pydyn: there is no posterior sampling (mh_replic=0)"]


def test_partial_information_names_drop_and_replic(tmp_path):
    (tmp_path / "p.mod").write_text("var y z; varexo e; parameters b; b=0.9; model(linear); y=b*y(+1)+z; z=0.5*z(-1)+e; end;\n"
                                    "shocks; var e; stderr 1; end; varobs y;\n"
                                    "stoch_simul(partial_information, irf=4, drop=10, replic=10, nograph);\n")
    with pytest.warns(UserWarning, match="does not use the options drop, replic with partial_information"):
        pydyn.dynare(str(tmp_path / "p.mod"), quiet=True, nosave=True)


# ------------------------------------------------------------------------------------------ the particle and ensemble filters for a bound
def bound(tmp_path, filt="particle", pre="", opt="", run="mode_compute=0, cova_compute=0, mh_replic=0", after="", replicate=False):
    """(the run, its messages) of estimation at given values with obc_filter=filt"""
    from scipy.io import savemat
    r, x, w, c, y = np.random.default_rng(3), 2.0, 1.0, [], []
    for _ in range(12):
        x, w = 0.8 * x + 0.5 * r.normal(), 0.5 * w + 0.3 * x + 0.4 * r.normal()
        c.append(min(x, 1.2) + 0.3 * w + 0.3 * r.normal()), y.append(0.4 * x - w + 0.3 * r.normal())
    savemat(tmp_path / "d.mat", dict(c=np.array(c)[:, None], y=np.array(y)[:, None]))
    choose = ""
    if filt:
        size = "obc_pf_particles=50" if filt == "particle" else "obc_enkf_members=30"
        choose = f"options_.occbin.obc_filter='{filt}'; options_.occbin.obc_method='news'; options_.occbin.{size};"
    (tmp_path / "m.mod").write_text(f"""var x w c y xb; varexo e u; parameters rho a b; rho=0.8; a=0.5; b=0.3;
model; x=rho*x(-1)+e; w=a*w(-1)+0.3*x(-1)+u; c=xb+b*w; y=0.4*x-w;
[name='b',relax='bnd'] xb=x; [name='b',bind='bnd'] xb=1.2; end;
steady_state_model; x=0; w=0; c=0; y=0; xb=0; end;
occbin_constraints; name 'bnd'; bind x>1.2; relax x<1.2; end;
shocks; var e; stderr 0.5; var u; stderr 0.4; {'var c; stderr 0.3; var y; stderr 0.3;' if filt else ''} end;
varobs c y; estimated_params; rho, 0.8, uniform_pdf, , , 0.6, 0.95; end;
occbin_setup; options_.occbin.smoother.plot=false;
{choose}
{pre}
estimation(datafile=d, nograph, {run}{opt});
{after}
""")
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        out = pydyn.dynare(str(tmp_path / "m.mod"), quiet=True, nosave=True, replicate_dynare_bugs=replicate)
    return out, [str(w.message) for w in seen if "not used" in str(w.message) or "simulations only" in str(w.message) or "has no smoother" in str(w.message)
                 or "of the reference regime" in str(w.message)]


@pytest.mark.parametrize("filt", ["particle", "enkf"])
@pytest.mark.parametrize("pre, opt, match", [
    # refused by the filter at its first evaluation: with no optimiser and no chain the run used to end without a word
    ("options_.occbin.obc_selection='shortest';", "", "obc_selection other than 'occbin' is not available"),
    ("options_.occbin.obc_pruning='lan_meyer_gohde';", "", "obc_pruning='lan_meyer_gohde' concerns"),
    ("", ", conditional_likelihood", "conditional_likelihood is not available"),
    ("", ", dsge_var=1.5, first_obs=6", "dsge_var is not available"),
])
def test_bound_filters_refuse(tmp_path, filt, pre, opt, match):
    with pytest.raises((ResultsError, NotImplementedError), match=match):
        bound(tmp_path, filt, pre, opt)


@pytest.mark.parametrize("filt", ["particle", "enkf"])
def test_bound_filters_say_what_they_do_not_use(tmp_path, filt):
    assert bound(tmp_path, filt)[1] == []
    said = bound(tmp_path, filt, "occbin_setup(likelihood_inversion_filter, likelihood_curb_retrench);\n"
                 "options_.occbin.obc_horizon_max=80;\noptions_.occbin.obc_m_diagnostic='s';", ", number_of_particles=7, kalman_tol=1e-3")[1]
    for text in ("likelihood.inversion_filter, likelihood.curb_retrench: settings of OccBin's own filters", "particle.number_of_particles",
                 "kalman_tol: settings of the Kalman filter", "obc_horizon_max", "obc_m_diagnostic"):
        assert any(text in t for t in said), (text, said)


IVF = "occbin_setup(likelihood_inversion_filter, smoother_inversion_filter);"
DROPS = [("", "", ", conditional_likelihood", "Remove conditional_likelihood"),
         ("", "", ", dsge_var=3, first_obs=6", "Remove dsge_var"),
         ("", IVF, ", conditional_likelihood", "Dynare 7.2 ignores it with the inversion filter"),
         ("", IVF, ", dsge_var=3, first_obs=6", "Remove dsge_var"),
         ("inversion", "", ", conditional_likelihood", "Remove conditional_likelihood"),
         ("piecewise_kalman", "", ", dsge_var=3, first_obs=6", "Remove dsge_var")]


@pytest.mark.parametrize("filt, pre, opt, match", DROPS)
def test_a_likelihood_without_the_bound_stops_before_the_search(tmp_path, filt, pre, opt, match, monkeypatch):
    from pydyn.occbin_estimation import OccbinEstimation
    monkeypatch.setattr(OccbinEstimation, "mode", lambda *a, **k: pytest.fail("the mode search ran"))
    if filt:                                              # bound() gives the chosen filters measurement errors
        pre = f"options_.occbin.obc_filter='{filt}';" + ("options_.occbin.obc_method='news';" if filt == "inversion" else "")
    with pytest.raises(ResultsError, match=f"cannot be combined with occbin_constraints.*{match}"):
        bound(tmp_path, "", pre, opt, run="mode_compute=4, mh_replic=0")


def _linear_twin(tmp_path, replicate):
    """the run of the .mod file that bound() left, with and without the constraint"""
    text = (tmp_path / "m.mod").read_text()
    with_bound = pydyn.dynare(str(tmp_path / "m.mod"), quiet=True, nosave=True, replicate_dynare_bugs=replicate)
    plain = text[:text.index("occbin_constraints;")] + text[text.index("shocks; var e"):]
    plain = plain.replace("[name='b',relax='bnd'] xb=x; [name='b',bind='bnd'] xb=1.2;", "xb=x;")
    plain = "\n".join(ln for ln in plain.splitlines() if "occbin" not in ln)
    (tmp_path / "lin").mkdir()
    (tmp_path / "lin" / "m.mod").write_text(plain.replace("datafile=d", "datafile='../d'"))
    return with_bound, pydyn.dynare(str(tmp_path / "lin" / "m.mod"), quiet=True, nosave=True)


@pytest.mark.parametrize("pre, opt, bug", [
    ("", ", conditional_likelihood", "occbin-conditional-likelihood-drops-bound"),
    ("", ", dsge_var=3, first_obs=6", "occbin-dsge-var-drops-bound"),
    (IVF, ", dsge_var=3, first_obs=6", "occbin-dsge-var-drops-bound"),
])
def test_replicated_likelihood_is_that_of_the_model_without_the_bound(tmp_path, pre, opt, bug):
    # Octave 8.4 gives the same modes with and without the occbin_constraints block (and the same smoothed variables as here)
    try:
        bound(tmp_path, "", pre, opt + ", smoother", run="mode_compute=4, mh_replic=0")
    except ResultsError:
        pass
    with pytest.warns(pydyn.DynareBugWarning, match=bug):
        a, b = _linear_twin(tmp_path, True)
    assert a.oo_["posterior_mode"]["parameters"]["rho"] == pytest.approx(b.oo_["posterior_mode"]["parameters"]["rho"], abs=1e-6)
    assert np.size(a.oo_["SmoothedVariables"]["c"]) == (11 if "dsge" in opt else 12)    # 12 - 5 + the VAR's 4 initial rows


def test_the_linear_likelihood_that_the_file_asks_for_runs(tmp_path):
    bound(tmp_path, "", "options_.occbin.likelihood.status=false;", ", conditional_likelihood")


# ------------------------------------------------------------------------------------------ slice sampler, estimated initial states
def sliced(tmp_path, opt):
    from scipy.io import savemat
    y = np.random.default_rng(3).standard_normal(20)
    savemat(tmp_path / "d.mat", dict(y=y[:, None]))
    (tmp_path / "m.mod").write_text("var x y; varexo e u; parameters r; r=0.5; model; x=r*x(-1)+e; y=x+u; end;\n"
                                    "steady_state_model; x=0; y=0; end; shocks; var e; stderr 1; var u; stderr 0.5; end; varobs y;\n"
                                    "estimated_params; r, 0.5, uniform_pdf, , , 0.1, 0.9; end;\n"
                                    f"estimation(datafile=d, nograph, mh_replic=2, mh_nblocks=1, mh_drop=0.5, posterior_sampling_method='slice'{opt});\n")
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        out = pydyn.dynare(str(tmp_path / "m.mod"), quiet=True, nosave=True)
    return out, [str(w.message) for w in seen if "no effect with the slice" in str(w.message) or "not used with estimate" in str(w.message) or "bounded support" in str(w.message)]


def test_slice_sampler_names_what_it_does_not_read(tmp_path):
    assert sliced(tmp_path, "")[1] == []
    said = sliced(tmp_path, ", mode_compute=4, mh_jscale=0.3")[1]
    assert any(t.startswith("estimation(mh_jscale)") for t in said) and any(t.startswith("estimation(mode_compute=4)") for t in said), said


def test_estimated_initial_states_name_the_replaced_start(tmp_path):
    base = ", mode_compute=0, estimate_initial_states_endogenous_prior"
    assert sliced(tmp_path, base)[1] == []
    said = sliced(tmp_path, base + ", lik_init=4")[1]
    assert any(t.startswith("lik_init = 4: not used") for t in said), said


@pytest.mark.parametrize("run, asked", [
    ("mode_compute=4, mh_replic=0", ""),
    ("mode_compute=4, mh_replic=0, smoother, filtered_vars", "(smoother, filtered_vars"),
    ("mode_compute=4, mh_replic=20, mh_nblocks=1, smoother", "(smoother asked for)"),
    ("mode_compute=0, cova_compute=0, mh_replic=0, smoother", "(smoother asked for)"),
])
def test_particle_filter_for_a_bound_keeps_the_estimation_and_says_what_is_missing(tmp_path, run, asked):
    out, said = bound(tmp_path, run=run)
    assert any("has no smoother" in t and asked in t for t in said), said
    assert "SmoothedVariables" not in out.oo_
    if "mode_compute=4" in run:
        assert np.isfinite(out.oo_["posterior_mode"]["parameters"]["rho"])


@pytest.mark.parametrize("filt, run, text", [
    ("particle", "mode_compute=4, mh_replic=0, forecast=3", "obc_filter='particle' has no smoother"),
    ("particle", "mode_compute=4, mh_replic=20, mh_nblocks=1, forecast=3", "obc_filter='particle' has no smoother")])
def test_an_occbin_forecast_that_cannot_run_is_refused_before_the_mode_search(tmp_path, filt, run, text, monkeypatch):
    _no_search(monkeypatch)
    with pytest.raises(ResultsError, match=text):
        bound(tmp_path, filt, run=run)


@pytest.mark.parametrize("filt", ["", "enkf"])
def test_occbin_forecasts_from_the_draws_of_a_chain_respect_the_bound(tmp_path, filt):
    out, said = bound(tmp_path, filt, run="mode_compute=4, mh_replic=60, mh_nblocks=1, sub_draws=40, mh_drop=0, smoother, forecast=12")
    assert not any("the forecast is linear" in t for t in said)
    for f in ("MeanForecast", "PointForecast"):
        xb, x = (np.ravel(out.oo_[f]["HPDsup"][v]) for v in ("xb", "x"))
        assert len(xb) == 12 and np.isfinite(xb).all() and xb.max() <= 1.2 + 1e-9
    assert x.max() > 1.2                                             # it would pass without the bound


@pytest.mark.parametrize("filt", ["", "enkf"])
def test_an_occbin_forecast_at_the_mode_is_linear_and_says_so(tmp_path, filt):
    out, said = bound(tmp_path, filt, run="mode_compute=4, mh_replic=0, forecast=3")
    assert any("the forecast is linear" in t for t in said) and len(out.oo_["forecast"]["Mean"]["c"]) == 3


def test_slice_sampler_says_that_a_written_prior_trunc_zero_becomes_1e_10(tmp_path):
    text = "slice requires bounded support. Setting options_.prior_trunc=1e-10."
    said = sliced(tmp_path, ", prior_trunc=0")[1]
    assert sum(text in t for t in said) == 1, said
    assert not any(text in t for t in sliced(tmp_path, "")[1])          # Dynare's default is 0 too: only its printed line


def test_written_matlab_options_are_those_of_the_file(tmp_path):
    from pydyn.options import written_matlab_options
    (tmp_path / "w.mod").write_text("var x; varexo e; parameters r; r=0.5; model; x=r*x(-1)+e; end; shocks; var e; stderr 1; end;\n"
                                    "options_.prior_trunc = 0; options_.particle.number_of_particles=7;\n"
                                    "if options_.order == 2, disp(1); end;\nstoch_simul(irf=0, noprint, nograph);\n")
    out = pydyn.dynare(str(tmp_path / "w.mod"), quiet=True, nosave=True)
    assert written_matlab_options(out.model) == ["prior_trunc", "particle.number_of_particles"]


# ------------------------------------------------------------------------------------------ ruled 30 December 2026
ME = "shocks; var y; stderr 0.3; var x; stderr 0.2; corr y, x = 0.4; end;"


def moments_of(tmp_path, method="gmm", pre="", opt="", replicate=False, order=1):
    """(model moments at the calibration-free start, the run): mode_compute=0"""
    mom(tmp_path, method)                                                     # writes d.mat
    text = (tmp_path / "m.mod").read_text().replace("mode_compute=4", "mode_compute=0" + opt)
    text = text.replace("method_of_moments(", pre + "\nmethod_of_moments(")
    if order > 1:
        text = text.replace("y=rho*y(-1)+e;", "y=rho*y(-1)+e+0.3*y(-1)^2+0.1*y(+1);").replace("model;", "model;", 1)
        text = text.replace("method_of_moments(", f"method_of_moments(order={order}, ")
    (tmp_path / "m.mod").write_text(text)
    out = pydyn.dynare(str(tmp_path / "m.mod"), quiet=True, nosave=True, replicate_dynare_bugs=replicate)
    return np.asarray(out.oo_["mom"]["model_moments"], float).ravel(), out


@pytest.mark.parametrize("order", [1, 2, 3])
@pytest.mark.parametrize("opt", ["", ", prefilter=1"])
def test_gmm_adds_calibrated_measurement_errors_to_its_model_moments(tmp_path, order, opt):
    # matched_moments: y*y; x*x; y*x; y*y(-1); x*x(-1)
    plain, _ = moments_of(tmp_path, opt=opt, order=order)
    with pytest.warns(pydyn.DynareBugWarning, match="mom-gmm-calibrated-measurement-error"):
        noisy, _ = moments_of(tmp_path, pre=ME, opt=opt, order=order)
    np.testing.assert_allclose(noisy - plain, [0.09, 0.04, 0.4 * 0.3 * 0.2, 0, 0], atol=1e-13)
    if order < 3:                                  # Dynare stops at order 3 (mom-order-3-stops), and so does the replication
        as_dynare, _ = moments_of(tmp_path, pre=ME, opt=opt, order=order, replicate=True)
        np.testing.assert_array_equal(as_dynare, plain)


def test_gmm_with_measurement_errors_agrees_with_a_long_simulation(tmp_path):
    gmm, _ = moments_of(tmp_path, pre=ME)
    smm, _ = moments_of(tmp_path, "smm", pre=ME, opt=", simulation_multiple=2000, burnin=500")
    np.testing.assert_allclose(smm, gmm, atol=0.006)                        # without the errors y*y is off by 0.09


def test_gmm_statistics_follow_the_corrected_moments(tmp_path):
    runs = [moments_of(tmp_path, pre=ME, opt=o)[1].oo_["mom"] for o in ("", ", se_tolx=1e-5, analytic_standard_errors")]
    a, b = ([r["gmm_std_at_mode"]["parameters"][k] for k in ("rho", "a")] for r in runs)
    np.testing.assert_allclose(a, b, rtol=1e-4)
    assert runs[0]["J_test"]["j_stat"] == pytest.approx(runs[1]["J_test"]["j_stat"])


def test_options_lines_that_method_of_moments_does_not_read_are_said(tmp_path):
    plain, said = mom(tmp_path, "gmm")
    lines = "options_.order=2; options_.mom.penalized_estimator=true; options_.nograph=1;\noptions_.solve_tolf=1e-9;"
    other, said = mom(tmp_path, "gmm", pre=lines)
    assert [t for t in said if "options_." in t] == [
        "method_of_moments: options_.order, options_.mom.penalized_estimator, options_.nograph: no effect in Dynare 7.2 or in "
        "pydyn: these settings are taken from the statement's own options only"], said
    assert np.array_equal(plain.oo_["mom"]["model_moments"], other.oo_["mom"]["model_moments"])


@pytest.mark.parametrize("filt", ["particle", "enkf"])
def test_bound_filters_name_the_particle_options_of_matlab_lines(tmp_path, filt):
    said = bound(tmp_path, filt, "options_.particle.number_of_particles=7;")[1]
    assert any(t.startswith("particle.number_of_particles: settings of Dynare's nonlinear particle filters") for t in said), said


def test_analytic_derivatives_at_order_3_of_a_model_without_third_derivatives(tmp_path):
    a, b = (moments_of(tmp_path, order=3, opt=o)[1].oo_["mom"]["gmm_std_at_mode"]["parameters"]
            for o in ("", ", analytic_standard_errors"))
    np.testing.assert_allclose([b["rho"], b["a"]], [a["rho"], a["a"]], rtol=1e-4)


def test_sampler_sub_options_without_their_switch_are_said(tmp_path):
    _, said = mom(tmp_path, "irf_matching", priors=True,
                  opt=", mh_replic=40, mh_nblocks=1, mh_tune_guess=0.5, load_results_after_load_mh, "
                      "mh_initialize_from_previous_mcmc_directory='zz'")
    for text in ("(mh_tune_guess): no effect in Dynare 7.2 or in pydyn: mh_tune_jscale is not given",
                 "(mh_initialize_from_previous_mcmc_directory): no effect", "(load_results_after_load_mh): no effect"):
        assert any(text in t for t in said), (text, said)


# ------------------------------------------------------------------ commands after an estimation of an OccBin model
PATHS = "conditional_forecast_paths; var x; periods 1:2; values 0.1; end; "
DECOMPOSITIONS = [("shock_decomposition(nograph) c;", "shock_decomposition"),
                  ("initial_condition_decomposition c;", "initial_condition_decomposition"),
                  ("realtime_shock_decomposition(presample=4, nobs=12, nograph) c;", "realtime_shock_decomposition")]
CF_MODE = PATHS + "conditional_forecast(parameter_set=posterior_mode, controlled_varexo=(e), periods=3, replic=10);"
FORECASTS = ["forecast(periods=3, nograph);",
             PATHS + "conditional_forecast(parameter_set=calibration, controlled_varexo=(e), periods=3, replic=10);"]
NO_SMOOTHER = [("calib_smoother(datafile=d, parameter_set=posterior_mode) c;", r"calib_smoother\(parameter_set=posterior_mode\)"),
               ("smoother2histval;", "smoother2histval"), ("occbin_write_regimes(smoother);", r"occbin_write_regimes\(smoother\)")]
SEARCH = "mode_compute=4, mh_replic=0"


def _no_search(monkeypatch):
    from pydyn.occbin_estimation import OccbinEstimation
    monkeypatch.setattr(OccbinEstimation, "mode", lambda *a, **k: pytest.fail("the mode search ran"))


@pytest.mark.parametrize("filt", ["", "enkf"])
@pytest.mark.parametrize("after", [a for a, _ in DECOMPOSITIONS] + FORECASTS + [CF_MODE])
def test_the_linear_commands_run_after_an_estimation_of_an_occbin_model_and_say_so(tmp_path, filt, after):
    if filt and after.startswith("realtime"):
        with pytest.raises(ResultsError, match="would fail after this estimation, at realtime.* runs on the whole sample only"):
            bound(tmp_path, filt, run=SEARCH, after=after)
        return
    out, said = bound(tmp_path, filt, run=SEARCH, after=after)
    assert sum("as in Dynare 7.2: " in t and "of the reference regime" in t for t in said) == 1, said
    field = re.search(r"(\w+)(\(| c;)", after.replace(PATHS, "")).group(1).replace("initial_condition", "initval")
    assert field in out.oo_


def test_a_forecast_without_decision_rules_stops_before_the_chain(tmp_path, monkeypatch):
    _no_search(monkeypatch)
    with pytest.raises(ResultsError, match="at forecast: the smoother of the draws leaves no decision rules"):
        bound(tmp_path, "", run="mode_compute=4, mh_replic=20, mh_nblocks=1, smoother", after="forecast(periods=3, nograph);")


@pytest.mark.parametrize("after", FORECASTS)
def test_the_linear_forecasts_run_after_the_particle_filter(tmp_path, after):
    bound(tmp_path, "particle", run=SEARCH, after=after)


@pytest.mark.parametrize("after, name", NO_SMOOTHER + DECOMPOSITIONS + [
    (CF_MODE, r"conditional_forecast \(without parameter_set=calibration\)")])
def test_what_needs_the_particle_filters_smoother_stops_before_the_search(tmp_path, after, name, monkeypatch):
    _no_search(monkeypatch)
    with pytest.raises(ResultsError, match=f"at {name}: obc_filter='particle' has no smoother"):
        bound(tmp_path, "particle", run=SEARCH, after=after)


@pytest.mark.parametrize("filt", ["", "enkf"])
@pytest.mark.parametrize("after", [a for a, _ in NO_SMOOTHER])
def test_the_filters_with_a_smoother_run_those_commands(tmp_path, filt, after):
    out, _ = bound(tmp_path, filt, run=SEARCH, after=after)
    assert "SmoothedVariables" in out.oo_


@pytest.mark.parametrize("after", [
    "calib_smoother(datafile=d) c; smoother2histval; occbin_write_regimes(smoother);",     # a smoother at the calibration comes first
    "if 0\n shock_decomposition(nograph) c;\nend",                                           # may not run
    "return;\nshock_decomposition(nograph) c;",                                              # does not run
])
def test_commands_that_can_run_or_may_not_run_leave_the_estimation_alone(tmp_path, after):
    out, _ = bound(tmp_path, "particle", run=SEARCH, after=after)
    assert np.isfinite(out.oo_["posterior_mode"]["parameters"]["rho"])


def test_a_filter_chosen_after_the_estimation_is_left_to_the_command(tmp_path):
    after = ("options_.occbin = rmfield(options_.occbin, 'obc_pf_particles');\noptions_.occbin.obc_filter='enkf';\n"
             "calib_smoother(datafile=d, parameter_set=posterior_mode) c;")
    out, _ = bound(tmp_path, "particle", run=SEARCH, after=after)
    assert "SmoothedVariables" in out.oo_


def test_nothing_is_stopped_with_replicate_or_without_a_search(tmp_path):
    # with replicate_dynare_bugs, and at mode_compute=0 without chains, the command says itself why it cannot run
    after = PATHS + "conditional_forecast(parameter_set=posterior_mode, controlled_varexo=(e), periods=3);"
    with pytest.raises(ResultsError, match="^conditional_forecast: "):
        bound(tmp_path, "particle", run=SEARCH, after=after, replicate=True)
    with pytest.raises(ResultsError, match="^shock_decomposition: "):
        bound(tmp_path, "particle", after="shock_decomposition(nograph) c;")


@pytest.mark.parametrize("weight", ["dsge_var=0.3", "dsge_var"])
@pytest.mark.parametrize("replicate, least", [(False, "0.4400"), (True, "0.3793")])
def test_a_dsge_var_weight_that_is_too_low_is_printed_with_the_smallest_one(tmp_path, weight, replicate, least):
    # 25 observations, 2 observed, 4 lags: (k + n) / T = 11/25, and Octave 8.4 prints 11/29 (dsge-var-sample-size)
    from scipy.io import savemat
    r = np.random.default_rng(3)
    savemat(tmp_path / "d.mat", dict(y=r.standard_normal((30, 1)), x=r.standard_normal((30, 1))))
    estimated = "dsge_prior_weight, 0.3, uniform_pdf, , , 0, 2;" if weight == "dsge_var" else ""
    (tmp_path / "m.mod").write_text(f"""var x y; varexo e u; parameters r; r=0.5; model; x=r*x(-1)+e; y=x+u; end;
steady_state_model; x=0; y=0; end; shocks; var e; stderr 1; var u; stderr 0.5; end; varobs x y;
estimated_params; {estimated} r, 0.5, uniform_pdf, , , 0.1, 0.9; end;
estimation(datafile=d, nograph, mode_compute=4, {weight}, first_obs=6, nobs=25);
""")
    with pytest.raises(ResultsError, match=f"dsge_var=0.3000, but must be at least {least} for the prior"):
        pydyn.dynare(str(tmp_path / "m.mod"), quiet=True, nosave=True, replicate_dynare_bugs=replicate)
