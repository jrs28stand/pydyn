# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""Second independent review (December 2026), models with a bound and nonlinear filters.  The cases with Dynare's numbers under Octave are in
tests/data/review/bounds (run by tests/test_review_cases.py); here is what Dynare does not have, stops at, or gets wrong."""
import re
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest

import pydyn
from pydyn.occbin import Occbin
from pydyn.results import ResultsError

DATA = Path(__file__).parent / "data" / "review" / "bounds"
HEAD = (DATA / "ob5a" / "ob5a.mod").read_text().split("shocks;")[0]
SHOCKS = "shocks; var ey; stderr .012; var ep; stderr .003; var er; stderr .002; end;\n"
SAMPLE = {m[0]: np.array(m[1].split(), float) for m in re.findall(r"(\w+)=\[(.*?)\]", (DATA / "ob5a" / "bdat.m").read_text())}


def run(tmp_path, tail, head=HEAD, shocks=SHOCKS, name="m", replicate=False):
    """(the run, the texts of its warnings)"""
    (tmp_path / "bdat.m").write_text((DATA / "ob5a" / "bdat.m").read_text())
    (tmp_path / f"{name}.mod").write_text(head + shocks + tail)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = pydyn.dynare(str(tmp_path / f"{name}.mod"), quiet=True, nosave=True, replicate_dynare_bugs=replicate)
    return out, [str(x.message) for x in w]


def num(x):
    return np.asarray(x, float)


# ------------------------------------------------------------------------------------------ occbin_solver
CURVED = HEAD.replace("+a;", "+a+0.5*y(+1)^2;").replace("+ka*y+u;", "+ka*y+u+0.5*p(+1)^2;")
SURPRISE = "shocks(surprise); var ey; periods 1 2 3; values -0.03, -.02, -.01; end;\noccbin_setup;\n"


@pytest.mark.parametrize("opts", [dict(obc_linearisation="rss"), dict(obc_linearisation="mean"), dict(obc_pruning="lan_meyer_gohde")])
def test_a_higher_order_simulation_starts_at_its_point_of_approximation(tmp_path, opts):
    opts = {"obc_method": "news", "obc_order": 2, **opts}
    lines = "".join(f"options_.occbin.{k} = {v!r};\n" for k, v in opts.items())
    shocks = np.zeros((3, 3))
    shocks[:, 0] = [-.03, -.02, -.01]
    paths = {}
    for name, more, kw in (("default", "", {}), ("zeros", "options_.occbin.simul.endo_init = zeros(6,1);\n", {"init": np.zeros(6)}),
                           ("given", "options_.occbin.simul.endo_init = [0.01;0;0;0;0;0];\n", {"init": np.array([.01, 0, 0, 0, 0, 0])})):
        out, _ = run(tmp_path, SURPRISE + lines + more + "occbin_solver(simul_periods=20);\n", head=CURVED)
        paths[name] = num(out.oo_["occbin"]["simul"]["piecewise"])
        want = Occbin(out.model).simulate(shocks, periods=20, **opts, **kw).piecewise
        np.testing.assert_allclose(paths[name], want, atol=1e-13, err_msg=name)
    assert np.abs(paths["default"][0] - paths["zeros"][0]).max() > 1e-4         # zeros written in the file are a start like any other


def test_results_of_the_news_method_are_in_oo(tmp_path):
    news = SURPRISE + "options_.occbin.obc_method = 'news';\noccbin_solver(simul_periods=20);\n"
    nw = run(tmp_path, news)[0].oo_["occbin"]["news"]
    assert (str(nw["method"]), str(nw["formulation"]), float(nw["horizon"])) == ("news", "lcp", 40.0)
    assert nw["wedges"].shape == (3, 40) and num(nw["wedges"])[0].max() > 0
    assert list(nw["status"].items) == ["ok"] * 3 and list(nw["constraints"].items) == ["ELB"]
    assert bool(nw["diagnostics"]["is_s"]) and float(nw["diagnostics"]["min_diag"]) > 0
    second = run(tmp_path, news.replace("obc_method = 'news';", "obc_method = 'news'; options_.occbin.obc_order = 2;"), head=CURVED)[0]
    assert float(second.oo_["occbin"]["news"]["order"]) == 2 and second.oo_["occbin"]["news"]["wedges"].shape == (20, 40)
    # results of an earlier simulation do not stay beside those of OccBin's own solver
    assert "news" not in run(tmp_path, news + "options_.occbin.obc_method = 'occbin';\noccbin_solver;\n")[0].oo_["occbin"]


@pytest.mark.parametrize("line", ["simul.curb_retrench=true", "simul.periodic_solution=true", "simul.periodic_solution_threshold=2",
                                  "simul.periodic_solution_strict=false", "simul.reset_regime_in_new_period=true",
                                  "simul.reset_check_ahead_periods_in_new_period=true", "simul.algo_truncation=2",
                                  "forecast.maxit=40", "shock_decomp.nfrcst=1"])
def test_options_of_occbin_that_pydyn_reads_give_no_warning(tmp_path, line):
    assert not [t for t in run(tmp_path, SURPRISE + f"options_.occbin.{line};\noccbin_solver(simul_periods=20);\n")[1] if "options_" in t]


def test_options_of_occbin_that_nobody_reads_say_so(tmp_path):
    said = run(tmp_path, SURPRISE + "options_.occbin.plot_simul.nrows=2;\noptions_.occbin.shock_decomp.periods=9;\n")[1]
    assert sum("is ignored: Dynare 7.2 sets a default for it, and none of its commands reads it" in t for t in said) == 2, said


def test_errors_of_dynare_in_a_command_reach_catch_and_refusals_do_not(tmp_path):
    guess = "options_.occbin.simul.init_binding_indicator = true(30,1);\n"
    solve = "try\noccbin_solver(simul_periods=20, simul_check_ahead_periods=5);\ncatch e\nseen = 1;\noo_.seen = e.message;\nend\n"
    assert "init_binding_indicator has 30 rows, more than the 18 periods" in str(run(tmp_path, SURPRISE + guess + solve)[0].oo_["seen"])
    with pytest.raises(ResultsError, match="loglinear"):
        run(tmp_path, SURPRISE + "options_.loglinear = true;\n" + solve)


# ------------------------------------------------------------------------------------------ occbin.forecast
FORECAST = (DATA / "ob2b" / "ob2b.mod").read_text().split(SHOCKS.split("var ep")[0])[1].split("end;\n", 1)[1]


def forecast(tmp_path, cell, more="", **kw):
    tail = re.sub(r"options_\.occbin\.forecast\.SHOCKS0=.*\n", lambda _: f"options_.occbin.forecast.SHOCKS0={cell};\n{more}\n", FORECAST)
    out, said = run(tmp_path, tail, **kw)
    return {k: num(v) for k, v in out.oo_["occbin"]["forecast"]["piecewise"]["Mean"].items()}, said


ER, EY = "{'er',[0.01 0 0 -0.02]}", "{'ey',[-0.1 0 0.01 0]}"


def test_shocks_in_a_row_cell_are_all_used(tmp_path):
    row, said = forecast(tmp_path, f"{{{ER},{EY}}}")
    assert any("occbin-forecast-row-cell" in t for t in said)
    column, said = forecast(tmp_path, f"{{{ER};{EY}}}")
    assert not any("occbin-forecast" in t for t in said)
    first, _ = forecast(tmp_path, f"{{{ER}}}")
    dynare, _ = forecast(tmp_path, f"{{{ER},{EY}}}", replicate=True)
    for v in row:
        np.testing.assert_array_equal(row[v], column[v])
        np.testing.assert_array_equal(dynare[v], first[v])
    assert np.abs(row["y"] - first["y"]).max() > 0.1


def test_the_path_of_a_shock_without_variance_is_kept_with_replications(tmp_path):
    more = "options_.occbin.forecast.replic=7; options_.occbin.forecast.qmc=1;"
    quiet = SHOCKS.replace("stderr .012", "stderr 0")
    kept, said = forecast(tmp_path, f"{{{EY}}}", more, shocks=quiet)
    assert any("occbin-forecast-zero-variance-path" in t for t in said)
    assert kept["a"][0] == pytest.approx(0.8 * -0.02 - 0.1)                       # a(0) = -0.02, no other shock moves it
    assert forecast(tmp_path, f"{{{EY}}}", more, shocks=quiet, replicate=True)[0]["a"][0] == pytest.approx(0.8 * -0.02)
    assert not any("occbin-forecast" in t for t in forecast(tmp_path, "{{'er',[0 0 0 0]}}", more, shocks=quiet)[1])


@pytest.mark.parametrize("cell, text", [("{{'er',[1 2 3]}}", "SHOCKS0 must hold one value"), ("{{'zz',[0 0 0 0]}}", "unknown exogenous shock zz"),
                                        ("{'er',[0 0 0 0]}", "SHOCKS0 must be a cell")])
def test_wrong_shocks_of_a_forecast_are_said(tmp_path, cell, text):
    with pytest.raises(ResultsError, match=re.escape(text)):
        forecast(tmp_path, cell)


# ------------------------------------------------------------------------------------------ decompositions and forecasts after the smoother
SMOOTHED = "varobs y rn p;\noccbin_setup;\ncalib_smoother(datafile=bdat);\n"


def test_linear_commands_after_occbins_smoother_say_what_they_leave_out_once(tmp_path):
    out, said = run(tmp_path, SMOOTHED + "shock_decomposition(parameter_set=calibration, nograph) y;\nsmoother2histval;\n"
                    "forecast(periods=3, nograph);\nforecast(periods=4, nograph);\n")
    assert sum("is in the remainder" in t for t in said) == 1 and sum("a variable can pass its bound" in t for t in said) == 1, said
    z = num(out.oo_["shock_decomposition"])
    i = out.model.endo_names.index("r")
    np.testing.assert_allclose(z[i, -1], SAMPLE["r"], atol=2e-6)                            # the smoothed rate stays at its floor
    np.testing.assert_allclose(z[:, :-1].sum(axis=1), z[:, -1], atol=1e-14)


def test_occbins_own_decomposition_after_the_sample(tmp_path):
    tail = SMOOTHED + "options_.occbin.shock_decomp.nfrcst = {n};\noo_ = occbin.shock_decomposition(oo_, M_, options_, {{'y'}});\n"
    base = run(tmp_path, tail.format(n=0))[0].oo_["occbin"]
    out, said = run(tmp_path, tail.format(n=12))
    assert any("occbin-decomposition-forecast-stops" in t for t in said)
    occ, m = out.oo_["occbin"], out.model
    for part, field in (("smoother", "decomp"), ("smoother", "wdecomp"), ("smoother", "init_decomp"), ("linear_smoother", "decomp")):
        a, b = num(base[part][field]), num(occ[part][field])
        assert b.shape[2] == a.shape[2] + 12
        np.testing.assert_allclose(b[:, :, :40], a, atol=1e-14)
    z = num(occ["smoother"]["decomp"])
    np.testing.assert_allclose(z[:, :-1].sum(axis=1), z[:, -1], atol=1e-12)
    # the added periods are OccBin's path without shocks from the last smoothed state
    last = np.array([num(occ["smoother"]["SmoothedVariables"][v]).ravel()[-1] for v in m.endo_names])
    path = Occbin(m).simulate(np.zeros((1, 3)), init=last, periods=12).piecewise
    np.testing.assert_allclose(z[:, -1, 40:].T, path, atol=1e-10)


def test_occbins_own_decomposition_names_what_is_missing(tmp_path):
    with pytest.raises(ResultsError, match="needs the results of OccBin's smoother"):
        run(tmp_path, "varobs y rn p;\noccbin_setup;\noo_ = occbin.shock_decomposition(oo_, M_, options_);\n")


# ------------------------------------------------------------------------------------------ smoothers and likelihoods
NOISE = "shocks; var y; stderr .002; var p; stderr .001; end;\n"
KA = "estimated_params; ka, 0.03, , , normal_pdf, 0.03, 0.005; end;\n"
ENSEMBLE = "options_.occbin.obc_filter = 'enkf'; options_.occbin.obc_method = 'news'; options_.occbin.obc_enkf_members = %d;\n"


def estimated(tmp_path, choose, run_="mode_compute=0, mh_replic=0, cova_compute=0, smoother"):
    return run(tmp_path, "varobs y rn p;\nobservation_trends; y(0.0005); end;\n" + NOISE + KA + "occbin_setup;\n" + choose
               + f"estimation(datafile=bdat, nograph, {run_}) y r p;\n")


def test_the_ensemble_smoother_has_the_trends_updates_and_measurement_errors(tmp_path):
    exact, ensemble = (estimated(tmp_path, c)[0].oo_ for c in ("", ENSEMBLE % 1000))
    for field, tol in (("SmoothedVariables", 1e-3), ("UpdatedVariables", 1e-3), ("SmoothedMeasurementErrors", 1e-3)):
        for v in ("y", "p"):
            np.testing.assert_allclose(num(ensemble[field][v]), num(exact[field][v]), atol=tol, err_msg=f"{field}.{v}")
    np.testing.assert_allclose(num(ensemble["Smoother"]["Trend"]["y"]).ravel(), 0.0005 * np.arange(1, 41))
    np.testing.assert_array_equal(num(ensemble["Smoother"]["TrendCoeffs"]), num(exact["Smoother"]["TrendCoeffs"]))


@pytest.mark.parametrize("option", ["", ", filtered_vars", ", smoothed_state_uncertainty", ", filter_covariance", ", filter_step_ahead=[1 2]"])
def test_the_ensemble_smoother_of_the_draws_of_a_chain(tmp_path, option):
    out, said = estimated(tmp_path, ENSEMBLE % 40, "mode_compute=4, mh_replic=6, mh_nblocks=1, mh_drop=0, sub_draws=3, smoother" + option)
    assert np.isfinite(num(out.oo_["SmoothedVariables"]["Mean"]["y"])).all() and np.isfinite(num(out.oo_["UpdatedVariables"]["Mean"]["y"])).all()
    assert any("the ensemble smoother" in t and "does not give these results" in t for t in said) == bool(option), said


@pytest.mark.parametrize("choose", ["", ENSEMBLE % 30, "options_.occbin.obc_filter='particle'; options_.occbin.obc_method='news'; options_.occbin.obc_pf_particles=50;\n"])
def test_every_occbin_filter_checks_the_covariances_of_the_measurement_errors(tmp_path, choose):
    # corr y, p = 0.9 fixes the covariance at the calibrated standard deviations: with a smaller stderr y the matrix is not positive definite
    text = ("varobs y rn p;\n" + NOISE.replace("end;", "corr y, p = 0.9; var rn; stderr .001; end;") + "estimated_params; stderr y, 0.002, , , uniform_pdf, , , 0.0001, 0.01; end;\n"
            "occbin_setup;\n" + choose + "estimation(datafile=bdat, nograph, mode_compute=0, mh_replic=0, cova_compute=0);\n")
    out, _ = run(tmp_path, text)
    from pydyn.occbin_estimation import OccbinEstimation
    e = OccbinEstimation(out.model)
    assert np.isfinite(e.objective(np.array([0.002]))[0]) and e.objective(np.array([0.0019]))[1] == 0
    assert e.objective(np.array([0.0015]))[1] == 44


def test_the_occbin_smoother_stops_at_a_stochastic_singularity(tmp_path):
    two = "shocks; var ey; stderr .012; var ep; stderr .003; end;\n"
    with pytest.raises(ResultsError, match="Stochastic singularity detected"):
        run(tmp_path, SMOOTHED, shocks=two)
    run(tmp_path, SMOOTHED.replace("bdat)", "bdat, use_univariate_smoother_if_singularity_is_detected)"), shocks=two)
    run(tmp_path, SMOOTHED.replace("calib", "options_.occbin.smoother.linear_smoother = false;\ncalib"), shocks=two)


# ------------------------------------------------------------------------------------------ nonlinear filters
FREE = (HEAD.replace("occbin_constraints; name 'ELB'; bind rn<rlb; relax rn>rlb; end;\n", "")
        .replace("[name='bound',relax='ELB'] r=rn;\n[name='bound',bind='ELB'] r=rlb;", "r=rn;").replace("+a;", "+a+0.5*y(+1)^2;"))


def filtered(tmp_path, opts, noise=NOISE, before="", after="", shocks=SHOCKS, **kw):
    """(the likelihood at the initial values, minus the log posterior kernel; the messages)"""
    out, said = run(tmp_path, "varobs y p;\n" + noise + KA + before + "options_.debug = true;\nestimation(datafile=bdat, nograph, order=2, "
                    f"mode_compute=0, mh_replic=0, cova_compute=0, {opts});\n" + after, head=FREE, shocks=shocks, **kw)
    return float(out.oo_["likelihood_at_initial_parameters"]), said


@pytest.mark.parametrize("filt", ["sis", "apf", "gf", "gmf", "nlkf", "cpf"])
def test_nonlinear_filters_run_with_a_shock_that_is_switched_off(tmp_path, filt):
    values = [filtered(tmp_path, f"filter_algorithm={filt}, number_of_particles=2000", shocks=SHOCKS.replace("stderr .003", f"stderr {sd}"))[0]
              for sd in ("0", "0.000001")]
    assert np.isfinite(values).all()
    if filt in ("gf", "gmf", "nlkf"):                                   # no random numbers in the weights
        assert values[0] == pytest.approx(values[1], abs=0.1)


@pytest.mark.parametrize("noise, text", [("", "requires measurement error on the observables"),
                                         ("shocks; var y; stderr .002; end;\n", "requires as many measurement errors as observed variables")])
def test_measurement_errors_that_a_nonlinear_filter_needs(tmp_path, noise, text):
    for filt in ("sis", "apf", "gf", "gmf", "cpf"):
        with pytest.raises(ResultsError, match=f"particle filtering {text}"):
            filtered(tmp_path, f"filter_algorithm={filt}", noise)
    assert np.isfinite(filtered(tmp_path, "filter_algorithm=nlkf", noise)[0])
    with pytest.raises(ResultsError, match=f"particle filtering {text}"):
        filtered(tmp_path, "filter_algorithm=nlkf", noise, replicate=True)


def test_the_online_sampler_names_the_variable_without_measurement_error(tmp_path):
    for noise, who in (("", "y, p have none"), ("shocks; var y; stderr .002; end;\n", "p has none")):
        with pytest.raises(ResultsError, match=f"the density of the measurement errors, and {who}"):
            run(tmp_path, "varobs y p;\n" + noise + KA + "estimation(datafile=bdat, nograph, order=1, mh_replic=0, cova_compute=0, "
                "posterior_sampling_method='online', posterior_sampler_options=('particles',50));\n", head=FREE)


def test_options_of_the_gaussian_mixture_filter(tmp_path):
    gmf = "filter_algorithm=gmf"
    five = filtered(tmp_path, gmf)[0]
    three = filtered(tmp_path, gmf + ", particle_filter_options=('mixture_state_variables',3)")[0]
    assert three != five
    assert filtered(tmp_path, gmf, before="options_.particle.mixture_state_variables = 3;\n")[0] == three
    # an earlier command's option stays in options_.particle, as in Dynare
    again = "estimation(datafile=bdat, nograph, order=2, mode_compute=0, mh_replic=0, cova_compute=0, filter_algorithm=gmf);\n"
    assert filtered(tmp_path, gmf + ", particle_filter_options=('mixture_state_variables',3)", after=again)[0] == three
    with pytest.raises(ResultsError, match="mixtures for the structural shocks are not implemented"):
        filtered(tmp_path, gmf + ", particle_filter_options=('mixture_structural_shocks',2)")
    with pytest.raises(ResultsError, match="takes a positive integer"):
        filtered(tmp_path, gmf + ", particle_filter_options=('mixture_state_variables',0)")


def test_what_a_nonlinear_filter_leaves_out_is_said_and_what_it_does_is_not_denied(tmp_path):
    _, said = filtered(tmp_path, "filter_algorithm=gmf", before="irf_calibration; y(1:2), ey, [0, 100]; end;\n")
    assert sum("irf_calibration and moment_calibration blocks have no effect" in t for t in said) == 1
    assert not any("options_.debug" in t for t in said)                    # it stores oo_.likelihood_at_initial_parameters
    collapse = [t for t in said if t.startswith("gaussian_mixture_filter: in some periods")]
    assert collapse and "montecarlo" not in collapse[0]                    # the preprocessor refuses it with gmf


# ------------------------------------------------------------------------------------------ ruled on 30 December 2026
TWICE = "estimation(datafile=bdat, nograph, order=2, mode_compute=0, mh_replic=0, cova_compute=0, filter_algorithm=sis, number_of_particles=300%s);\n"
WIDE = "shocks; var y; stderr .03; var p; stderr .01; end;\n"


def sis(tmp_path, first, second=None, before="", **kw):
    """the likelihood of the last of one or two commands"""
    return filtered(tmp_path, "filter_algorithm=sis, number_of_particles=300" + first, WIDE, before,
                    "" if second is None else TWICE % second, **kw)


def test_the_resampling_option_of_a_command_is_the_one_that_counts(tmp_path):
    none, generic, systematic = (sis(tmp_path, f", resampling={k}, resampling_threshold=0.2")[0] for k in ("none", "generic", "systematic"))
    assert len({none, generic, systematic}) == 3
    for first, second, want in (("none", "systematic", systematic), ("generic", "systematic", systematic), ("none", "generic", generic),
                                ("generic", "none", none), ("systematic", "none", none)):
        value, said = sis(tmp_path, f", resampling={first}, resampling_threshold=0.2", f", resampling={second}")
        assert value == want, (first, second)
        assert any("resampling-systematic-ignored" in t for t in said) == (first != "systematic"), (first, second)
    # without the option the last setting stays
    value, said = sis(tmp_path, ", resampling=none", "")
    assert value == none and not any("resampling-systematic-ignored" in t for t in said)


def test_resampling_flags_written_in_matlab_lines_act_as_written(tmp_path):
    status = "options_.particle.resampling.status."
    systematic = sis(tmp_path, "")[0]
    assert sis(tmp_path, "", before=status + "none = true;\n")[0] == systematic                       # systematic is still on, as in Dynare
    assert sis(tmp_path, "", before=status + "none = true; " + status + "systematic = false;\n")[0] == sis(tmp_path, ", resampling=none")[0]


ONE = """var x y z; varexo e; parameters r; r=0.8; model; x=r*x(-1)+e+0.1*x(-1)^2; y=x+0.2*x^2+0.1*z(+1); z=x-0.1*x^2; end;
steady_state_model; x=0; y=0; z=0; end; shocks; var e; stderr 0.3; var y; stderr 0.3; end;
varobs y; estimated_params; r, 0.8, , , normal_pdf, 0.8, 0.05; end; options_.debug = true;
estimation(datafile=gdat, order=2, mode_compute=0, mh_replic=0, cova_compute=0, nograph, number_of_particles=20000, %s);
"""


@pytest.mark.parametrize("opts", ["filter_algorithm=gf", "filter_algorithm=gf, distribution_approximation=montecarlo", "filter_algorithm=gmf",
                                  "filter_algorithm=nlkf"])
def test_filters_with_one_observed_variable_and_one_state(tmp_path, opts):
    (tmp_path / "gdat.m").write_text((DATA / "fi12a1gf" / "gdat.m").read_text())
    values = [run(tmp_path, "", head=ONE % o, shocks="") for o in (opts, "filter_algorithm=sis")]
    a, b = (float(out.oo_["likelihood_at_initial_parameters"]) for out, _ in values)
    assert a == pytest.approx(b, abs=0.12)                                              # Dynare: 6.57 (gf), 11.2 (gmf), 88.5 (nlkf); 3.2
    assert any("probability2-one-variable" in t for t in values[0][1])


def test_an_estimation_at_order_1_after_one_at_order_2_uses_the_kalman_filter(tmp_path):
    alone = "varobs y p;\n" + NOISE + KA + "options_.debug = true;\n%sestimation(datafile=bdat, nograph, mode_compute=0, mh_replic=0, cova_compute=0, smoother) y;\n"
    want = run(tmp_path, alone % "", head=FREE)[0].oo_
    got, said = run(tmp_path, alone % "estimation(datafile=bdat, nograph, mode_compute=0, mh_replic=0, cova_compute=0, order=2, filter_algorithm=nlkf);\n",
                    head=FREE)
    assert float(got.oo_["likelihood_at_initial_parameters"]) == float(want["likelihood_at_initial_parameters"])
    np.testing.assert_array_equal(num(got.oo_["SmoothedVariables"]["y"]), num(want["SmoothedVariables"]["y"]))
    assert sum("is at order 1 after one at a higher order" in t for t in said) == 1
    with pytest.raises(ResultsError, match="options_.particle.status with order=1"):
        run(tmp_path, alone % "options_.particle.status = true;\n", head=FREE)


def test_curb_retrench_does_not_depend_on_rounding_far_after_the_spell(tmp_path, monkeypatch):
    m = run(tmp_path, "", head=HEAD.replace("relax rn>rlb;", "relax rn-r>1e-14;"))[0].model
    ob, rng, dynare_fails = Occbin(m), np.random.default_rng(1), 0
    for _ in range(80):
        sh = np.vstack([rng.standard_normal(3) * [.03, .01, .01] * rng.choice([1, 2, 3]), rng.standard_normal(3) * [.02, .01, .01]])
        plain, curbed = (ob.simulate(sh, periods=40, curb_retrench=c).piecewise for c in (False, True))
        lcp = ob.simulate(sh, periods=40, obc_method="news").piecewise
        np.testing.assert_allclose(curbed, plain, atol=1e-10)
        np.testing.assert_allclose(curbed, lcp, atol=1e-8)
        with monkeypatch.context() as mp:                                                # the Python code follows the same rule
            mp.setattr(Occbin, "_simulate_compiled", lambda *a, **k: None)
            np.testing.assert_allclose(ob.simulate(sh, periods=40, curb_retrench=True).piecewise, plain, atol=1e-10)
        m._replicate_dynare_bugs = True
        try:
            np.testing.assert_allclose(ob.simulate(sh, periods=40, curb_retrench=True).piecewise, plain, atol=1e-10)
        except pydyn.occbin.OccbinError as exc:
            dynare_fails += exc.error_flag == 310
        m._replicate_dynare_bugs = False
    assert dynare_fails > 0
    with pytest.warns(pydyn.DynareBugWarning, match="occbin-curb-retrench-rounding"):
        case = (DATA / "ob1a" / "ob1a.mod").read_text()
        (tmp_path / "c.mod").write_text(case)
        assert float(pydyn.dynare(str(tmp_path / "c.mod"), quiet=True, nosave=True).oo_["occbin"]["simul"]["error_flag"]) == 0


# ------------------------------------------------------------------------------------------ two regime sequences with the same likelihood
def at_the_floor(tmp_path, seed):
    """An estimation with observations of the rate only where it is at its floor: there the likelihood does not depend on how long the bound is
    expected to bind.  ro is r with rounding errors (1.1*0.7*y - 0.77*y)."""
    head = (HEAD.replace("relax rn>rlb;", "relax rn>rlb+0.003;").replace("rho=0.6", "rho=0.85").replace("rn a u;", "rn a u ro wa;")
            .replace("a=ra*a(-1)+ey;", "a=ra*a(-1)+ey;\nwa=0.7*y;\nro=r+1.1*wa-0.77*y;").replace("u=0; end;", "u=0; ro=0; wa=0; end;"))
    m = run(tmp_path, "", head=head)[0].model
    rng = np.random.default_rng(seed)
    x = Occbin(m).simulate(rng.standard_normal((60, 3)) * [.012, .003, .002], periods=60).piecewise[:60]
    d = {v: x[:, m.endo_names.index(v)].copy() for v in ("y", "ro", "p")}
    low = d["ro"] <= -0.01 + 1e-12
    d["ro"] += rng.standard_normal(60) * 5e-4
    d["y"][low] = d["p"][low] = np.nan
    (tmp_path / "q.m").write_text("".join(f"{v}=[{' '.join('NaN' if z != z else '%.12g' % z for z in w)}]';\n" for v, w in d.items()))
    return run(tmp_path, "shocks; var ro; stderr 0.0005; var y; stderr 0.001; var p; stderr 0.0005; end;\nvarobs y ro p;\n"
               "estimated_params; ka, 0.03, , , normal_pdf, 0.03, 0.005; ra, .8, , , beta_pdf, .8, .05; si, 1.5, , , normal_pdf, 1.5, .1; end;\n"
               "occbin_setup;\nestimation(datafile=q, mode_compute=0, mh_replic=0, cova_compute=0, nograph);\n", head=head)[0].model


@pytest.mark.parametrize("seed", [0, 4])
def test_rounding_does_not_choose_between_regimes_of_the_same_likelihood(tmp_path, seed, monkeypatch):
    from pydyn import occbin_filter, occbin_kernel
    from pydyn.occbin_estimation import OccbinEstimation
    m = at_the_floor(tmp_path, seed)

    def values():
        e, rng = OccbinEstimation(m), np.random.default_rng(0)
        x0 = np.array(e.x0)
        return np.array([e.log_likelihood(x0 * (1 + 1e-10 * rng.standard_normal(3))) for _ in range(20)])
    kept = values()
    assert np.ptp(kept) < 1e-6
    with monkeypatch.context() as mp:                                    # Dynare's comparison: the 15th digit decides
        mp.setattr(occbin_filter, "TIE", 0.0)
        assert np.ptp(values()) > 1e-2
    m._replicate_dynare_bugs = True
    assert np.ptp(values()) > 1e-2
    m._replicate_dynare_bugs = False

    def none(*a, **k):
        raise occbin_kernel.GiveUp("test")
    monkeypatch.setattr(occbin_kernel, "Pkf", none)                       # the Python code
    np.testing.assert_allclose(values()[:5], kept[:5], atol=1e-7)


def test_lowest_of_a_cycle_with_a_tolerance():
    from pydyn.occbin_filter import _first_lowest, _lower
    assert _first_lowest([3.0, 1.0 + 1e-12, 1.0], 1e-9) == 1 and _first_lowest([3.0, 1.0 + 1e-12, 1.0], 0.0) == 2
    assert _first_lowest([np.inf, np.inf], 1e-9) == 0
    assert _lower(1.0, np.inf, 1e-9) and not _lower(np.inf, np.inf, 1e-9) and not _lower(-500.0 - 1e-8, -500.0, 1e-9) and _lower(-500.1, -500.0, 1e-9)


# ------------------------------------------------------------------------------------------ equations of very different size
EQUATIONS = ["y=c+0.3*i+0.1*mc", "c=0.7*c(+1)+0.2*w-0.3*(r-p(+1))+a", "w=1.2*n1+0.8*c", "y=a+0.66*n1+0.34*k(-1)", "mc=w-y+n1", "p=0.99*p(+1)+0.05*mc+u",
             "r=0.7*r(-1)+0.3*(1.6*p+0.1*y)+er", "i=0.4*i(-1)+0.3*q1", "q1=0.9*q1(+1)-(r-p(+1))+0.05*y(+1)", "k=0.97*k(-1)+0.03*i", "a=0.9*a(-1)+ea",
             "u=0.5*u(-1)+eu"]


@pytest.mark.parametrize("compiled", [True, False])
def test_equations_of_very_different_size_lose_no_digits(tmp_path, compiled, monkeypatch):
    from pydyn import perturbation
    if not compiled:
        monkeypatch.setattr(perturbation, "_solve_compiled", lambda *a, **k: None)

    def rules(size, name):
        text = "".join("{0!r}*({1})={0!r}*({2});\n".format(float(s), *e.split("=")) for s, e in zip(size, EQUATIONS))
        (tmp_path / f"{name}.mod").write_text("var y c i w n1 mc p r q1 k a u; varexo ea eu er; model(linear);\n" + text + "end;\n"
                                              "shocks; var ea; stderr 1; var eu; stderr 1; var er; stderr 1; end;\n")
        s = perturbation.first_order(pydyn.dynare(str(tmp_path / f"{name}.mod"), quiet=True, nosave=True).model)
        return np.hstack([s.G, s.H])
    plain = rules(np.ones(12), "plain")
    sizes = 10 ** np.random.default_rng(0).uniform(-4, 5.6, (2, 12))[1]
    np.testing.assert_allclose(rules(sizes, "sized"), plain, atol=1e-11)
    monkeypatch.setattr(perturbation, "UNBALANCED", np.inf)
    assert np.abs(rules(sizes, "lost") - plain).max() > 1e-8                       # without it five digits or more are gone


@pytest.mark.parametrize("regroup", ["1", "0"])
def test_scaling_the_equations_does_not_reject_a_point(tmp_path, regroup, monkeypatch):
    """Growth of exp(8) in the Schorfheide model: Dynare has a likelihood there; the scaled equations fail its test for eigenvalues 0/0."""
    import os
    from pathlib import Path
    ref = Path(os.environ.get("PYDYN_REF", str(Path(__file__).resolve().parent.parent / "reference")))
    for f in ref.iterdir():
        if f.name in ("post_schorfheide.mod", "post_schorfheide_mode0.mat") or f.name.startswith("est_") and f.name.endswith("_data.m"):
            shutil.copy(f, tmp_path)
    from scipy.io import loadmat
    from pydyn import estimation
    mod = "post_schorfheide"
    m = loadmat(ref / f"{mod}_mode.mat")
    e = estimation.Estimation(pydyn.Model(pydyn.run_preprocessor(tmp_path / f"{mod}.mod", extra_args=("-DPOST=1",))))
    monkeypatch.setenv("PYDYN_REGROUP", regroup)
    x, j = np.array(m["xparam1"], float).ravel(), list(e.names).index("gam")
    row = m["check"][0, j] if m["check"].dtype == object else m["check"][j]
    k = np.nanargmax(np.asarray(row)[:, 0])
    x[j] = row[k, 0]
    assert np.isfinite(row[k, 1]) and e.log_likelihood(x) == pytest.approx(row[k, 2], rel=1e-2)
