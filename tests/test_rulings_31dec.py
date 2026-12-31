# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""The rulings of 31 December 2026 on bugs of Dynare 7.2, with Dynare's results under Octave 8.4."""
import re
import shutil
import types
import warnings
from pathlib import Path

import numpy as np
import pytest
from scipy.io import loadmat

import pydyn
from pydyn import dseries, dynare_bugs, matlab
from pydyn.results import ResultsError

DATA = Path(__file__).parent / "data" / "review"

# ------------------------------------------------------------------------------------------ dates and series are handles
_BASE = "d = dates('2000Q1'); a = dseries((1:8)', d, 'u'); r = d:d+7;\n"
_CASES = [tuple(x.strip() for x in line.split(" @ ")) for line in (DATA / "dates_series_objects.txt").read_text().splitlines()
          if not line.startswith("#")]


def _run(code, replicate, monkeypatch):
    """(the variables, the ids of the DynareBugWarnings) of MATLAB code run for a model"""
    host = types.SimpleNamespace(model=types.SimpleNamespace(_replicate_dynare_bugs=replicate))
    monkeypatch.setattr(dseries, "HOST", host)
    init = matlab.Interpreter.__init__

    def with_host(self, *a, **k):
        init(self, *a, **k)
        self.host = host
    monkeypatch.setattr(matlab.Interpreter, "__init__", with_host)
    with warnings.catch_warnings(record=True) as w, dynare_bugs.run_scope(dynare_bugs.Run()):
        warnings.simplefilter("always")
        out = matlab.run(_BASE + code)
    monkeypatch.undo()
    return out, [str(x.message).split("#dynare-bug-")[1].rstrip(".") for x in w if issubclass(x.category, dynare_bugs.DynareBugWarning)]


def _seen(kind, v):
    def dates(x):
        return " ".join(x.strings())
    if kind == "D":
        return f"{dates(v['d'])}|{dates(v['r'])}|{v['a'].init}|{'.'.join(v['a'].names)}|{dates(v['x'])}"
    return " ".join(f"{n}={'.'.join(v[n].names)}|{'.'.join(v[n].tex)}" for n in "ab")


def test_dates_and_series_as_in_dynare_under_replicate(monkeypatch):
    for kind, code, octave in _CASES:
        assert _seen(kind, _run(code, True, monkeypatch)[0]) == octave, code
    assert len(_CASES) > 110


def test_a_shifted_date_and_an_assigned_series_stay_as_they_are(monkeypatch):
    d, ids = _run("e = d; x = +(+d); y = -d; +a.dates; c = a.dates;", False, monkeypatch)
    assert [d[k].strings() for k in "dexy"] == [["2000Q1"], ["2000Q1"], ["2000Q3"], ["1999Q4"]]
    assert d["c"].strings()[0] == "2000Q1" and ids == ["date-unary-shift-changes-operand"]
    d, ids = _run("c = dseries((11:18)', d, 'c', 'C'); e = c; a.v = c; a{'w'} = c; q = c.c;", False, monkeypatch)
    assert d["a"].names == ["u", "v", "w"] and d["c"].names == d["e"].names == ["c"] and d["c"].tex == ["C"]
    assert ids == ["dseries-assignment-renames-source"]
    np.testing.assert_array_equal(d["a"].data[:, 1], np.arange(11., 19))


@pytest.mark.parametrize("code", ["d = +d;", "x = +dates('2000Q3');", "x = -(d+1);", "x = +r(2);", "x = +a.init;", "x = -a.last;",
                                  "a.v = a.u.log();", "a{'v'} = a{'u'};", "a.v = a + 1;", "c = dseries((1:8)', d, 'v'); a.v = c;"])
def test_no_warning_where_nothing_of_the_user_changes(monkeypatch, code):
    out = {}
    for replicate in (False, True):
        v, ids = _run(code + " c = a;", replicate, monkeypatch)
        assert ids == []
        out[replicate] = v["d"].strings(), v["r"].strings(), v["c"].names, v["c"].data.tolist()
    assert out[False] == out[True]


# ------------------------------------------------------------------------------------------ OccBin models
BOUNDS = DATA / "bounds"


def _dynare(tmp_path, case, change=lambda s: s, replicate=False, name="m"):
    """(the run of tests/data/review/bounds/<case>, changed, and the texts of its warnings)"""
    for f in (BOUNDS / case).iterdir():
        if f.suffix != ".mod" and f.name != "octave.mat":
            shutil.copy(f, tmp_path)
    (tmp_path / f"{name}.mod").write_text(change((BOUNDS / case / f"{case}.mod").read_text()))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = pydyn.dynare(str(tmp_path / f"{name}.mod"), quiet=True, nosave=True, replicate_dynare_bugs=replicate)
    return out, [str(x.message) for x in w]


def _zero_steady_state(s):
    """The same model and data in deviations from the steady state."""
    return s.replace("yc=.05; pc=.02; rc=.03;", "yc=0; pc=0; rc=0;").replace("datafile=cdat", "datafile=ddat")


def test_posterior_forecasts_of_an_occbin_model_start_and_end_in_levels(tmp_path):
    """Dynare's numbers (steady state off at the start and twice at the end, tests/data/review/bounds/pf*) are tested by test_review_cases.py."""
    out, said = _dynare(tmp_path, "pfss")
    assert sum("dynare-bug-occbin-posterior-forecast-horizon" in t for t in said) == 1
    data = (tmp_path / "cdat.m").read_text()
    for v, c in (("y", .05), ("p", .02), ("r", .03), ("rn", .03)):
        x = np.array(re.search(rf"\b{v}=\[(.*?)\]", data).group(1).split(), float) - c
        data = re.sub(rf"\b{v}=\[.*?\]", f"{v}=[{' '.join(f'{t:.15g}' for t in x)}]", data)
    (tmp_path / "ddat.m").write_text(data)
    zero, said = _dynare(tmp_path, "pfss", _zero_steady_state, name="z")
    assert not any("dynare-bug-occbin-posterior-forecast-horizon" in t for t in said)       # nothing goes wrong there: horizon 8, no steady state
    for f in ("MeanForecast", "PointForecast"):
        for stat in ("Mean", "Median", "HPDinf", "HPDsup"):
            for v, c in (("y", .05), ("r", .03)):
                np.testing.assert_allclose(np.ravel(out.oo_[f][stat][v]), np.ravel(zero.oo_[f][stat][v]) + c, atol=1e-9)
    r = np.ravel(out.oo_["MeanForecast"]["Mean"]["r"])
    assert abs(r[0] - .02) < 1e-12 and (r > .02 - 1e-12).all() and r[-1] > .02               # it starts at its floor and leaves it


@pytest.mark.parametrize("horizon", [1, 3, 12])
def test_posterior_forecasts_of_an_occbin_model_have_the_horizon_asked_for(tmp_path, horizon, monkeypatch):
    def change(s):
        return s.replace("forecast=8", f"forecast={horizon}")
    out, said = _dynare(tmp_path, "pfme", change)
    base, _ = _dynare(tmp_path, "pfme", name="b")
    k = min(horizon, 8)
    for f in ("MeanForecast", "PointForecast", "PointForecastME"):
        assert np.size(out.oo_[f]["Mean"]["y"]) == horizon
    np.testing.assert_allclose(np.ravel(out.oo_["MeanForecast"]["Mean"]["y"])[:k], np.ravel(base.oo_["MeanForecast"]["Mean"]["y"])[:k], rtol=1e-9)
    assert any("dynare-bug-occbin-posterior-forecast-horizon" in t for t in said)
    from pydyn.occbin_estimation import OccbinEstimation
    monkeypatch.setattr(OccbinEstimation, "sample", lambda *a, **k: pytest.fail("the chain ran"))
    with pytest.raises(ResultsError, match=rf"nonconformant arguments \(op1 is 9x3, op2 is {horizon + 1}x3\)"):
        _dynare(tmp_path, "pfme", change, replicate=True)


def test_a_draw_without_a_forecast_is_left_out_and_the_chain_is_kept(tmp_path, monkeypatch):
    from pydyn import occbin_forecast
    real, calls = occbin_forecast.posterior_paths, []

    def some(*a, **k):
        calls.append(0)
        return None if len(calls) == 2 or some.none else real(*a, **k)
    some.none = False
    monkeypatch.setattr(occbin_forecast, "posterior_paths", some)
    out, said = _dynare(tmp_path, "pfss")
    assert any("leave out 1 of 4 draws" in t for t in said) and np.isfinite(np.ravel(out.oo_["MeanForecast"]["Mean"]["y"])).all()
    some.none = True
    out, said = _dynare(tmp_path, "pfss")
    assert any("no forecasts from the draws of the chain" in t for t in said)
    assert "MeanForecast" not in out.oo_ and np.isfinite(out.oo_["SmoothedVariables"]["Mean"]["y"]).all()


CF = "conditional_forecast_paths; var y; periods 1,2; values 0.06,0.055; end;\nconditional_forecast(parameter_set=%s,controlled_varexo=(er),periods=5,replic=30);\n"


@pytest.mark.parametrize("replicate", [False, True])
def test_conditional_forecast_from_the_estimates_of_an_occbin_model(tmp_path, replicate):
    """Dynare stops (occbin_(7): out of bound 6).  At the calibration, with the same parameters and starting state, it runs, and pydyn equals it."""
    def at(tail):
        return lambda s: s[:s.rindex("estimation(")] + "estimation(datafile=cdat,mode_compute=0,mode_file=mo2,mh_replic=0,smoother,nograph,nobs=22) y;\n" + tail
    out, said = _dynare(tmp_path, "pfss", at(CF % "posterior_mode"), replicate)
    assert sum("the forecast is linear, as in Dynare 7.2" in t for t in said) == 1
    cal, _ = _dynare(tmp_path, "pfss", at("stoch_simul(irf=0,noprint,order=1);\nsmoother2histval;\n" + CF % "calibration"), replicate, "c")
    a, b = out.oo_["conditional_forecast"], cal.oo_["conditional_forecast"]
    for part in ("cond", "uncond"):
        for v in ("y", "p", "r", "rn", "a", "u"):
            for stat in ("Mean", "ci"):
                np.testing.assert_allclose(a[part][stat][v], b[part][stat][v], rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(np.ravel(a["cond"]["Mean"]["y"])[1:3], [.06, .055], atol=1e-10)
    # Octave 8.4 / Dynare 7.2, the run at the calibration
    np.testing.assert_allclose(np.ravel(a["cond"]["Mean"]["r"])[:3], [0.02, -0.096203, -0.030728], atol=1e-6)


@pytest.mark.parametrize("replicate", [False, True])
def test_occbin_forecast_after_surprises_of_some_shocks(tmp_path, replicate):
    """tests/data/review/bounds/fcps: Dynare with options_.occbin.simul.exo_pos=1:3; without that line it stops."""
    line = "options_.occbin.simul.exo_pos=1:3;\n"
    want = loadmat(BOUNDS / "fcps" / "octave.mat", struct_as_record=True)["oo_"][0, 0]["yf"]
    for change in (lambda s: s.replace(line, ""), lambda s: s.replace(line, "").replace("{{'ey',[-0.05 -.03 0 0 0 0]}}", "[-0.05 -.03 0 0 0 0]")):
        out, _ = _dynare(tmp_path, "fcps", change, replicate)
        np.testing.assert_allclose(np.asarray(out.oo_["yf"], float), want, atol=1e-10)


# ------------------------------------------------------------------------------------------ the window of the bound, a rate observed at its floor
FLOOR = DATA / "occbin_floor"
_MODEL = (BOUNDS / "ob5a" / "ob5a.mod").read_text().split("varobs")[0]


def _floor(tmp_path, tail, obs="y p r", data="floor5", replicate=False, more="", name="f", head=_MODEL):
    shutil.copy(FLOOR / f"{data}.m", tmp_path)
    (tmp_path / f"{name}.mod").write_text(f"{head}{more}varobs {obs};\n{tail}")
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = pydyn.dynare(str(tmp_path / f"{name}.mod"), quiet=True, nosave=True, replicate_dynare_bugs=replicate)
    return out, [str(x.message) for x in w]


def test_a_guess_that_ends_after_the_window_is_used_whole(tmp_path, monkeypatch):
    from pydyn.occbin import Occbin, OccbinHorizonError
    m = _floor(tmp_path, "occbin_setup;\n")[0].model
    ob, shock = Occbin(m), np.array([[-.1, 0, 0]])
    want = ob.simulate(shock, periods=30)
    assert want.regime_history == [[([1, 0], [1, 12])]]
    for python in (False, True):
        if python:
            monkeypatch.setattr(Occbin, "_simulate_compiled", lambda *a, **k: None)
        for n in (1, 5, 10, 20):
            got = ob.simulate(shock, periods=2, check_ahead_periods=n, init_regime=want.regime_history)
            assert got.regime_history == want.regime_history
            np.testing.assert_allclose(got.piecewise[:2], want.piecewise[:2], atol=1e-14)
    m._replicate_dynare_bugs = True
    with pytest.raises(OccbinHorizonError, match="312"):                    # as Dynare
        ob.simulate(shock, periods=2, check_ahead_periods=5, init_regime=want.regime_history)


def test_the_smoother_with_a_short_window(tmp_path):
    """Dynare stops: EIG: matrix contains Inf or NaN values (DSGE_smoother.m, line 238)."""
    want = _dynare(tmp_path, "ob5a", lambda s: s.split("shock_decomposition")[0])[0].oo_
    for replicate, flag in ((False, 0), (True, 322)):
        out, said = _dynare(tmp_path, "ob5a", lambda s: s.split("shock_decomposition")[0].replace(
            "occbin_setup;", "occbin_setup(smoother_check_ahead_periods=3);"), replicate)
        assert float(out.oo_["occbin"]["smoother"]["warning_flag"]) == flag
        assert any("dynare-bug-occbin-window-cuts-guess" in t for t in said) and not any("is short" in t for t in said)
        for v in ("y", "a", "u", "r"):
            np.testing.assert_allclose(out.oo_["SmoothedVariables"][v], want["SmoothedVariables"][v], atol=1e-12)


@pytest.mark.parametrize("n, says", [(1, True), (200, False)])
def test_a_window_too_short_for_the_path_is_said(tmp_path, n, says):
    """The bound binds in the second period after the shock, not before: a window of one period does not see it."""
    est = ("estimated_params; ka, 0.03, , , normal_pdf, 0.03, 0.005; end;\n"
           f"occbin_setup(likelihood_check_ahead_periods={n});\nestimation(datafile=floor2,mode_compute=0,mh_replic=0,nograph) y;\n")
    out, said = _floor(tmp_path, est, obs="y rn p", data="floor2")
    assert sum("likelihood_check_ahead_periods = 1 is short" in t and "at the initial values" in t for t in said) == says


def test_the_smoother_runs_with_the_rate_at_its_floor(tmp_path):
    """Both ended with error 322 and without smoothed variables: rounding chose between two regimes that agree with the path."""
    for obs, data in (("y r", "floor3"), ("y p r", "floor5")):
        out, _ = _floor(tmp_path, f"occbin_setup;\ncalib_smoother(datafile={data}) y;\n", obs, data)
        s = out.oo_["occbin"]["smoother"]
        assert float(s["error_flag"]) == 0
        noisy = _floor(tmp_path, f"occbin_setup;\ncalib_smoother(datafile={data}) y;\n", obs, data, more="shocks; var r; stderr 1e-5; end;\n", name="n")[0]
        if "SmoothedVariables" in noisy.oo_ and obs == "y p r":
            np.testing.assert_allclose(out.oo_["SmoothedVariables"]["a"], noisy.oo_["SmoothedVariables"]["a"], atol=1e-3)


def test_the_likelihood_of_a_rate_at_its_floor_says_what_is_wrong(tmp_path):
    from pydyn.dynare_bugs import run_scope                                              # noqa: F401
    est = ("estimated_params; ka, 0.03, , , normal_pdf, 0.03, 0.005; end;\noccbin_setup;\n"
           "estimation(datafile=floor5,mode_compute=0,mh_replic=0,nograph) y;\n")
    with pytest.warns(UserWarning, match="r is observed at the same lowest or highest value"), \
            pytest.raises(ResultsError, match="There was a problem in obtaining the likelihood"):              # as Dynare
        shutil.copy(FLOOR / "floor5.m", tmp_path)
        (tmp_path / "e.mod").write_text(f"{_MODEL}varobs y p r;\n{est}")
        pydyn.dynare(str(tmp_path / "e.mod"), quiet=True, nosave=True)
    _floor(tmp_path, est, more="shocks; var r; stderr 1e-5; end;\n")


@pytest.mark.parametrize("before", ["", "options_.plot_shock_decomp.q2a=struct('type',1,'islog',0,'GYTREND0',0,'cumfix',1,'plot',1,'aux',0,'qname','y');\n"])
@pytest.mark.parametrize("replicate", [False, True])
def test_occbin_squeeze_runs_without_q2a(tmp_path, before, replicate):
    line = "oo_=occbin.shock_decomposition(oo_,M_,options_);\n%s[oo_,options_]=occbin.squeeze_shock_decomposition(M_,oo_,options_,{'y'});\n"
    out = [_dynare(tmp_path, "ob5a", lambda s: s + line % b, replicate)[0].oo_ for b in (before, "options_.plot_shock_decomp.q2a=0;\n")]
    for path in (("shock_decomposition",), ("occbin", "smoother", "decomp"), ("occbin", "linear_smoother", "decomp")):
        a, b = out
        for k in path:
            a, b = a[k], b[k]
        assert np.shape(a)[0] == 1 and np.array_equal(a, b)
