# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""Second independent review (December 2026), models with a bound and nonlinear filters.  The cases with Dynare's numbers under Octave are in
tests/data/review/bounds (run by tests/test_review_cases.py); here is what Dynare does not have, stops at, or gets wrong."""
import re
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
