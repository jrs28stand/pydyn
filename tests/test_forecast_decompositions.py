"""Decompositions that go beyond the sample (docs/FORECAST_DECOMPOSITIONS.md): options_.shock_decomp.forecast_periods, the warning
about a forecast that does not continue the sample, and the one about dated rows of an Excel sheet without numbers."""
import warnings
from pathlib import Path

import numpy as np
import pytest
from scipy.io import loadmat, savemat

import pydyn
from pydyn import smoother
from pydyn.forecast_decomp import ForecastDecompositionWarning, forecast_periods
from pydyn.results import ResultsError
from pydyn.xlsread import DroppedRowsWarning

DATA = Path(__file__).resolve().parent / "data"
TEXT = (DATA / "q2a" / "r0.mod").read_text()
BASE = TEXT[:TEXT.index("shock_decomposition(")]
Q = {k: np.ravel(v).astype(float) for k, v in loadmat(DATA / "q2a" / "q.mat").items() if k[0] != "_"}
N = 8
SET = f"options_.shock_decomp.forecast_periods = {N};\n"
SD = "shock_decomposition(datafile=q, parameter_set=calibration, nograph) y p r;\n"
ICD = "initial_condition_decomposition y;\n"
FORECAST = "shock_decomposition(datafile=q, parameter_set=calibration, forecast_type=unconditional, nograph) y p r a;\n"
CALIB = "calib_smoother(datafile=q) y p r a;\n"


def q3(i):
    return f"{1990 + (i + 2) // 4}Q{(i + 2) % 4 + 1}"                       # from 1990Q3


def run(folder, text, missing=0, future=None, data=None, dates=None, nograph=True, **kw):
    """The run of ``text`` and its warnings: q.mat with ``missing`` rows of NaN at the end, after the rows of ``future``."""
    folder.mkdir(exist_ok=True)
    x = {k: np.r_[v, np.full(0 if future is None else len(future[k]), 0.0) if future is None else future[k], np.full(missing, np.nan)]
         for k, v in (data or Q).items()}
    savemat(folder / "q.mat", {k: v[:, None] for k, v in x.items()})
    if dates is not None:
        lines = ["," + ",".join(x)] + [",".join([dates(i)] + ["" if v[i] != v[i] else repr(float(v[i])) for v in x.values()])
                                       for i in range(len(x["y"]))]
        (folder / "q.csv").write_text("\n".join(lines) + "\n")
        text = text.replace("datafile=q", "datafile='q.csv'")
    (folder / "m.mod").write_text(text)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        return pydyn.dynare(str(folder / "m.mod"), quiet=True, nograph=nograph, **kw), w


def said(w, category):
    return [str(x.message) for x in w if issubclass(x.category, category)]


def ids(w):
    """The Dynare faults that the run names."""
    return [str(x.message).rsplit("#dynare-bug-", 1)[1].rstrip(".") for x in w if issubclass(x.category, pydyn.DynareBugWarning)]


def fd(r, kind="unconditional"):
    return np.asarray(r.oo_["forecast_shock_decomposition"][kind])


def z(r, field="shock_decomposition"):
    return np.asarray(r.oo_[field])


HET = "heteroskedastic_shocks; var ea; periods 5:10, 38:42; values 0.05, 0.03; end;\noptions_.heteroskedastic_filter = true;\n"
CASES = {
    "plain": "", "redux": "options_.smoother_redux = true;\n", "diffuse": "options_.diffuse_filter = true;\n",
    "init_state": "options_.shock_decomp.init_state = 3;\n", "univariate": "options_.kalman_algo = 2;\n",
    "trends": "observation_trends; y (0.001); p (0.002); end;\n", "prefilter": "options_.prefilter = 1;\n",
    "initial": "filter_initial_state; a(0) = 0.05; end;\n", "heteroskedastic": HET,
    "errors": "shocks; var y; stderr 0.003; end;\n",
    "nobs": "options_.first_obs = 5;\n",
}


@pytest.mark.parametrize("exact", [False, True])
@pytest.mark.parametrize("case", CASES)
def test_the_setting_gives_what_missing_rows_give(tmp_path, case, exact):
    text = BASE + CASES[case]
    kw = dict(octave_exact=exact, replicate_dynare_bugs=exact)
    a, w = run(tmp_path / "a", text + SET + SD + ICD, **kw)
    b, _ = run(tmp_path / "b", text + SD + ICD, missing=N, **kw)
    c, _ = run(tmp_path / "c", text + SD + ICD, **kw)
    for f in ("shock_decomposition", "initval_decomposition"):
        T = z(c, f).shape[2]
        assert z(a, f).shape[2] == T + N == z(b, f).shape[2]
        np.testing.assert_allclose(z(a, f), z(b, f), rtol=0, atol=1e-15)
        assert np.array_equal(z(a, f)[:, :, :T], z(c, f))                    # the sample's part does not change
        assert np.abs(z(a, f)[0, -1, T:]).max() > 1e-4
    assert not [x for x in w if "forecast_periods" in str(x.message)]


def test_partly_observed_future(tmp_path):
    """Four quarters in which only p is known, then N periods without data."""
    future = {"y": np.full(4, np.nan), "p": np.array([.001, .002, .003, .004])}
    a, _ = run(tmp_path / "a", BASE + SET + SD, future=future)
    b, _ = run(tmp_path / "b", BASE + SD, future=future, missing=N)
    assert z(a).shape[2] == 44 + N
    np.testing.assert_allclose(z(a), z(b), rtol=0, atol=1e-15)
    np.testing.assert_allclose(z(a)[1, -1, 40:44], future["p"], atol=1e-14)
    # nobs: the periods follow the last row used, whatever the file holds after it
    c, _ = run(tmp_path / "c", BASE + SET + SD.replace("datafile=q", "datafile=q, nobs=40"), future=future)
    d, _ = run(tmp_path / "d", BASE + SET + SD)
    assert np.array_equal(z(c), z(d))


def test_the_recipes_of_the_page(tmp_path):
    """docs/FORECAST_DECOMPOSITIONS.md: a path attributed to one shock, and a conditional forecast."""
    nan = np.full(4, np.nan)
    data = dict(Q, r=np.full(40, np.nan))
    text = BASE.replace("varobs y p;", "varobs y p r;")
    het = ("heteroskedastic_shocks; var ea; periods 41:44; values 0; var ey; periods 41:44; values 0; end;\n"
           "options_.heteroskedastic_filter = true;\n")
    r, _ = run(tmp_path / "a", text + het + "options_.shock_decomp.forecast_periods = 4;\n" + SD, data=data,
               future={"y": nan, "p": nan, "r": np.full(4, .03)})
    x, G = z(r), np.array([.8, .64, .512, .4096])
    np.testing.assert_allclose(x[3, -1, 40:44] + 0.02 / 0.75, 0.03, atol=1e-12)
    np.testing.assert_allclose(x[2, 0, 40:44], x[2, 0, 39] * G, atol=1e-14)                 # no new ea: a = 0.8 a(-1)
    assert x.shape[2] == 48 and np.abs(x[3, 2, 40:44]).max() > 1e-3
    cond = CALIB + ("conditional_forecast_paths; var r; periods 1:4; values 0.03; var y; periods 1:4; values 0.01; var a; periods 1:4; "
                    "values 0.005; end;\nconditional_forecast(parameter_set=calibration, controlled_varexo=(%s), periods=8);\n"
                    ) + FORECAST.replace("unconditional", "conditional")
    _, w = run(tmp_path / "d", BASE + cond % "ep, ey, ea")
    text, = said(w, ForecastDecompositionWarning)
    assert "forecast_type=conditional" in text and "between calib_smoother and conditional_forecast." in text and "forecast_periods" not in text
    c, w = run(tmp_path / "c", BASE + cond.replace("conditional_forecast_paths", "smoother2histval;\nconditional_forecast_paths") % "ep, ey, ea")
    assert not said(w, ForecastDecompositionWarning)
    b = np.asarray(c.oo_["forecast_shock_decomposition"]["conditional"])
    np.testing.assert_allclose(b[[3, 0, 2], -1, 40:44] + np.array([[0.02 / 0.75], [0], [0]]), np.array([[.03], [.01], [.005]]) * np.ones(4), atol=1e-10)
    assert np.abs(b[:, -2, 40:]).max() < 1e-7                                                   # it starts from the sample's end


def test_parameter_set_and_other_commands(tmp_path):
    """Another parameter set, and what calib_smoother stores (also after the decomposition) does not see the setting."""
    est = "estimated_params; stderr ea, 0.02, normal_pdf, 0.02, 0.001; stderr ey, 0.01, normal_pdf, 0.015, 0.001; end;\n"
    text = BASE + est + "%s" + SD.replace("calibration", "prior_mean") + CALIB
    a, _ = run(tmp_path / "a", text % SET)
    b, _ = run(tmp_path / "b", text % "", missing=N)
    c, _ = run(tmp_path / "c", text % "")
    d, _ = run(tmp_path / "d", BASE + SET + SD)
    np.testing.assert_allclose(z(a), z(b), rtol=0, atol=1e-15)
    assert np.abs(z(a) - z(d)).max() > 1e-4
    for f in ("SmoothedVariables", "SmoothedShocks", "UpdatedVariables"):
        for v in c.oo_[f]:
            assert np.array_equal(np.asarray(a.oo_[f][v]), np.asarray(c.oo_[f][v]))


def test_epilogue(tmp_path):
    src = DATA / "epilogue_decomp" / "a"
    text = (src / "a.mod").read_text()
    text = text[:text.index("realtime_shock")].replace("initial_condition_decomposition(with_epilogue)",
                                                       "options_.initial_condition_decomp.with_epilogue=true;\ninitial_condition_decomposition")
    csv = (src / "dat.csv").read_text().rstrip("\n") + "\n"
    out = []
    for name, data, line in (("a", csv, SET), ("b", csv + "NaN,NaN\n" * N, "")):
        (tmp_path / name).mkdir()
        (tmp_path / name / "dat.csv").write_text(data)
        (tmp_path / name / "a.mod").write_text(text.replace("calib_smoother", line + "calib_smoother"))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out.append(pydyn.dynare(str(tmp_path / name / "a.mod"), quiet=True, nograph=True))
    for f in ("shock_decomposition", "initval_decomposition"):
        assert z(out[0], f).shape[0] == 6
        np.testing.assert_allclose(z(out[0], f), z(out[1], f), rtol=1e-12, atol=1e-13)


def test_against_forecast_type(tmp_path):
    a, _ = run(tmp_path / "a", BASE + SET + SD)
    b, w = run(tmp_path / "b", BASE + CALIB + f"smoother2histval;\nforecast(periods={N}, nograph) y p r a;\n" + FORECAST)
    np.testing.assert_allclose(z(a), np.asarray(b.oo_["forecast_shock_decomposition"]["unconditional"]), rtol=0, atol=1e-15)
    assert not said(w, ForecastDecompositionWarning)


@pytest.mark.parametrize("rep", [False, True])
def test_forecast_that_does_not_continue_the_sample(tmp_path, rep):
    fc = f"forecast(periods={N}, nograph) y p r a;\n"
    r, w = run(tmp_path / "a", BASE + CALIB + fc + FORECAST + FORECAST, replicate_dynare_bugs=rep)
    text, = said(w, ForecastDecompositionWarning)                                   # once per run
    assert "smoother2histval;" in text and "forecast_periods = 8;" in text and "Initial values" in text and "period 40" in text
    assert "steady state" in text and "histval or" not in text
    b = np.asarray(r.oo_["forecast_shock_decomposition"]["unconditional"])
    assert np.abs(b[0, -2, 40:]).max() > 1e-3                                         # the gap, in the initial values
    _, w = run(tmp_path / "b", BASE + "histval; a(0) = 0.01; end;\n" + CALIB + fc + FORECAST, dates=q3)
    text, = said(w, ForecastDecompositionWarning)
    assert "values of histval" in text and "2000Q2" in text
    # order 2: the paths differ for another reason too; the starting values decide
    two = "stoch_simul(order=2, irf=0, noprint, nograph);\n"
    _, w = run(tmp_path / "c", BASE + CALIB + two + fc + FORECAST)
    assert len(said(w, ForecastDecompositionWarning)) == 1
    _, w = run(tmp_path / "d", BASE + CALIB + "smoother2histval;\n" + two + fc + FORECAST)
    assert not said(w, ForecastDecompositionWarning)


def test_observation_trends(tmp_path):
    """smoother2histval takes the trends out: the forecast continues the sample.  Dynare's numbers: Octave 8.4, Dynare 7.2."""
    text = BASE + CASES["trends"] + CALIB + f"smoother2histval;\nforecast(periods={N}, nograph) y p r a;\n"
    a, w = run(tmp_path / "a", text + FORECAST)
    assert ids(w) == ["smoother2histval-observation-trends"] and not said(w, ForecastDecompositionWarning)
    s, _ = run(tmp_path / "s", BASE + CASES["trends"] + SET + SD)
    np.testing.assert_allclose(z(s), fd(a), rtol=0, atol=1e-15)
    r, w = run(tmp_path / "b", text + FORECAST, replicate_dynare_bugs=True)
    said_, = said(w, ForecastDecompositionWarning)
    assert "smoother2histval does not help" in said_ and "forecast_periods = 8;" in said_ and "write `smoother2histval;`" not in said_
    assert ids(w) == ["smoother2histval-observation-trends"]
    first = {k: [float(np.ravel(x.oo_["forecast"]["Mean"][v])[0]) for v in "ypar"] for k, x in (("new", a), ("old", r))}
    np.testing.assert_allclose(first["old"], [-3.3329e-02, -1.6704e-02, -2.2507e-02, 3.4197e-03], atol=1e-6)
    np.testing.assert_allclose(first["new"], [-0.053329, -0.070704, -0.022507, -0.023580], atol=1e-6)
    # an outfile, another period, and without trends
    _, w = run(tmp_path / "c", BASE + CASES["trends"] + CALIB + "smoother2histval(period=20, outfile=h);\n")
    assert ids(w) == ["smoother2histval-observation-trends"]
    _, w = run(tmp_path / "d", BASE + CASES["trends"] + CALIB + "smoother2histval(invars=(a));\n" + CALIB)
    assert ids(w) == []
    _, w = run(tmp_path / "e", BASE + CALIB + "smoother2histval;\n")
    assert ids(w) == []


# ---------------------------------------------------------------------------------- the corrected faults of forecast_type
LISTS = [("y p r a", "r", "calibration"), ("r", "r", "calibration"), ("r", "y r", "calibration")]


@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("fc, sd, pset", LISTS)
def test_every_variable_has_its_own_forecast(tmp_path, fc, sd, pset, order):
    two = "stoch_simul(order=2, irf=0, noprint, nograph);\n" if order == 2 else ""
    text = BASE.replace("r = 0.02", "r = 0.1*a(-2) + 0.02") + CALIB + "smoother2histval;\n" + two + "forecast(periods=8, nograph) %s;\n"
    full, _ = run(tmp_path / "full", text % "y p r a" + FORECAST)
    one, w = run(tmp_path / "one", text % fc + FORECAST.replace("y p r a;", sd + ";"))
    assert ids(w).count("forecast-decomposition-list") == 1
    np.testing.assert_allclose(fd(one), fd(full), rtol=0, atol=1e-15)
    assert fd(one).shape[0] == 5 and np.abs(fd(one)[:, -1, 40]).min() > 1e-4                 # the auxiliary variable too
    if fc == sd == "r" or fc != "r":
        old, w = run(tmp_path / "old", text % fc + FORECAST.replace("y p r a;", sd + ";"), replicate_dynare_bugs=True)
        assert "forecast-decomposition-list" in ids(w) and np.all(fd(old)[[0, 1, 2, 4], -1, 40:] == 0)
        assert np.array_equal(fd(old)[3], fd(full)[3])
    else:                                                                                  # Dynare: no field y
        with pytest.raises(ResultsError, match="non-existent field 'y'"):
            run(tmp_path / "old", text % fc + FORECAST.replace("y p r a;", sd + ";"), replicate_dynare_bugs=True)


def test_a_forecast_that_is_not_of_this_run(tmp_path):
    text = BASE + CALIB + "smoother2histval;\nforecast(periods=8, nograph) r;\noo_.forecast.Mean.r = oo_.forecast.Mean.r + 1;\n" + FORECAST.replace("y p r a;", "r;")
    r, w = run(tmp_path, text)
    text = [t for t in said(w, ForecastDecompositionWarning) if "NaN" in t]
    assert len(text) == 1 and "no forecast of y, p, a." in text[0]
    x = fd(r)
    assert np.all(np.isnan(x[[0, 1, 2], -2:, 40:])) and np.all(np.isfinite(x[:, :-2])) and np.all(np.isfinite(x[3])) and np.all(np.isfinite(x[:, :, :40]))


EST = "estimated_params; stderr ea, 0.01, inv_gamma_pdf, 0.01, 0.1; end;\n"


@pytest.mark.parametrize("ml", [True, False])
def test_the_forecasts_of_an_estimation(tmp_path, ml):
    """oo_.forecast after maximum likelihood, oo_.MeanForecast after a Metropolis: also the variables that estimation did not list."""
    est = EST.replace(", inv_gamma_pdf, 0.01, 0.1", ", 0.0001, 1") if ml else EST
    est += "estimation(datafile=q, order=1, mode_compute=4, forecast=8, smoother, nograph, mh_nblocks=1, mh_replic=%d) %%s;\n" % (0 if ml else 200)
    est += FORECAST.replace("calibration", "mle_mode" if ml else "posterior_mean")
    a, _ = run(tmp_path / "a", BASE + est % "y p r a")
    b, w = run(tmp_path / "b", BASE + est.replace("y p r a;", "r;") % "r")
    assert "forecast-decomposition-list" in ids(w) and not [t for t in said(w, ForecastDecompositionWarning) if "NaN" in t]
    np.testing.assert_allclose(fd(b), fd(a), rtol=0, atol=1e-14)
    assert np.abs(fd(b)[0, -1, 40]) > 1e-3


ML = "estimated_params; stderr ea, 0.01, 0.0001, 1; end;\n"
TRENDS = CASES["trends"]


# Dynare's initial values of y in the first forecast period (Octave 8.4, Dynare 7.2)
@pytest.mark.parametrize("trends, options, theirs", [
    (TRENDS, "", 0.041), ("", ", prefilter=1", -0.004169), (TRENDS, ", prefilter=1, first_obs=5", 0.013410)])
@pytest.mark.parametrize("listed", ["y p r a", "r"])
def test_trends_and_means_after_an_estimation(tmp_path, trends, options, theirs, listed):
    first = ", first_obs=5" if "first_obs" in options else ""
    est = f"estimation(datafile=q, order=1, mode_compute=4%s, smoother, nograph{options}) {listed};\n"
    sd = SD.replace("calibration", "mle_mode" + first)
    if listed == "r" and "prefilter" in options:                    # Dynare's forecast needs the observed variables in the list
        listed = "y p"
        est = est.replace(" r;", " y p;")
    text = BASE + trends + ML + est % ", forecast=8"
    a, w = run(tmp_path / "a", text + FORECAST.replace("calibration", "mle_mode" + first).replace("y p r a;", listed + ";"))
    s, _ = run(tmp_path / "s", BASE + trends + ML + est % "" + SET + sd)
    np.testing.assert_allclose(fd(a), z(s), rtol=0, atol=1e-14)
    assert ids(w).count("forecast-decomposition-trend") == (listed != "r")
    if listed == "y p r a":
        b, w = run(tmp_path / "b", text + FORECAST.replace("calibration", "mle_mode" + first), replicate_dynare_bugs=True)
        assert "forecast-decomposition-trend" in ids(w)
        assert fd(b)[0, -2, -8] == pytest.approx(theirs, abs=2e-6)
    # the forecast command after the estimation: no trend in it
    if "prefilter" not in options:
        _, w = run(tmp_path / "c", text + "forecast(periods=8, nograph) y p r a;\n" + FORECAST.replace("calibration", "mle_mode" + first))
        assert "forecast-decomposition-trend" not in ids(w)


def test_trends_and_means_after_a_metropolis(tmp_path):
    est = EST + ("estimation(datafile=q, order=1, mode_compute=4, forecast=8, smoother, nograph, mh_nblocks=1, mh_replic=200%s) y p r a;\n"
                 ) + FORECAST.replace("calibration", "posterior_mean")
    out = {}
    for name, trends, options in (("a", TRENDS, ", prefilter=1"), ("b", TRENDS, "")):
        r, w = run(tmp_path / name, BASE + trends + est % options)
        assert ids(w).count("forecast-decomposition-trend") == 1
        assert np.abs(fd(r)[:, -2, 40:]).max() < 2e-3                                   # the mean of the draws is not the path at their mean
        old, _ = run(tmp_path / (name + "r"), BASE + trends + est % options, replicate_dynare_bugs=True)
        out[name] = fd(old)[0, -2, 40]
    assert out["a"] == pytest.approx(0.0166, abs=2e-3) and out["b"] == pytest.approx(0.041, abs=2e-3)


def test_trends_in_a_conditional_forecast(tmp_path):
    text = BASE + TRENDS + ML + ("estimation(datafile=q, order=1, mode_compute=4, first_obs=1, smoother, nograph) y p r a;\n"
        "conditional_forecast_paths; var r; periods 1:4; values 0.03; var y; periods 1:4; values 0.01; var a; periods 1:4; values 0.005; end;\n"
        "conditional_forecast(parameter_set=mle_mode, controlled_varexo=(ep, ey, ea), periods=8, replic=10);\n"
        ) + FORECAST.replace("unconditional", "conditional").replace("calibration", "mle_mode")
    a, w = run(tmp_path / "a", text)
    assert ids(w) == ["forecast-decomposition-trend"] and np.abs(fd(a, "conditional")[:, -2, 40:]).max() < 1e-6
    np.testing.assert_allclose(fd(a, "conditional")[0, -1, 40:44], 0.01 - 0.001 * np.arange(41, 45), atol=1e-12)
    b, _ = run(tmp_path / "b", text, replicate_dynare_bugs=True)
    assert fd(b, "conditional")[0, -2, 40] == pytest.approx(0.041, abs=1e-6)


@pytest.mark.parametrize("trends", ["", TRENDS])
@pytest.mark.parametrize("log", [False, True])
def test_smoother2histval_with_prefilter(tmp_path, trends, log):
    """The forecast from the starting values continues the sample, and Dynare's starting values (Octave: y -0.021642)."""
    base, data, names = BASE, None, "y p r a"
    if log:
        names = "y p a"
        base = ("var y p a; varexo ea ey ep; model; a = a(-1)^0.8*exp(ea); y = y(-1)^0.5*a*exp(ey); p = p(-1)^0.6*y^0.3*exp(ep); end;\n"
                "initval; a = 1; y = 1; p = 1; end; shocks; var ea; stderr 0.01; var ey; stderr 0.01; var ep; stderr 0.005; end;\n"
                "steady; varobs y p;\noptions_.loglinear = true;\n")
        data = {k: c * np.exp(Q[k]) for k, c in (("y", 1.02), ("p", 1.03))}
    base += trends + "options_.prefilter = 1;\n"
    calib, fc = CALIB.replace("y p r a", names), FORECAST.replace("y p r a", names)
    text = base + calib + f"smoother2histval;\noptions_.prefilter = 0;\nforecast(periods=8, nograph) {names};\noptions_.prefilter = 1;\n"
    a, w = run(tmp_path / "a", text + fc, data=data)
    assert ids(w).count("smoother2histval-prefilter") == 1 and not said(w, ForecastDecompositionWarning)
    text_, = [str(x.message) for x in w if "#dynare-bug-smoother2histval-prefilter" in str(x.message)]
    assert "in the units of the model" in text_ and "at the level of the data" in text_
    s, _ = run(tmp_path / "s", base + SET + SD.replace("y p r", "y p"), data=data)
    np.testing.assert_allclose(fd(a), z(s), rtol=0, atol=1e-14)
    b, w = run(tmp_path / "b", text + fc, data=data, replicate_dynare_bugs=True)
    assert "smoother2histval-prefilter" in ids(w) and "smoother2histval does not help" in said(w, ForecastDecompositionWarning)[0]
    raw = float(np.ravel(b.oo_["SmoothedVariables"]["y"])[-1])
    assert np.ravel(b.M_["endo_histval"])[0] == (np.exp(raw) if log else raw) and (log or raw == pytest.approx(-0.021642, abs=1e-6))
    # an outfile holds the same values; without prefilter nothing changes
    r, w = run(tmp_path / "c", base + calib + "smoother2histval(outfile=h);\n", data=data)
    assert "smoother2histval-prefilter" in ids(w)
    saved = loadmat(next((tmp_path / "c").rglob("h.mat")), simplify_cells=True)
    row = np.concatenate([np.ravel(v) for k, v in saved.items() if k == "DATA__"])
    assert row[0] == np.ravel(a.M_["endo_histval"])[0]


def _logs(tmp_path, log, statements, **kw):
    """The log-linear model of the check in Octave, in levels with loglinear, or written in logs."""
    head = "var y p a; varexo ea ey ep; parameters rho; rho = 0.8;\n"
    model = ("model; a = 2^(1-rho)*a(-1)^rho*exp(ea); y = y(-1)^0.5*a*exp(ey); p = 3*(p(-1)/3)^0.6*(y/4)^0.3*exp(ep); end;\n"
             "initval; a = 2; y = 4; p = 3; end;\n") if not log else (
        "model(linear); a = (1-rho)*log(2)+rho*a(-1)+ea; y = 0.5*y(-1)+a+ey; p = log(3)+0.6*(p(-1)-log(3))+0.3*(y-log(4))+ep; end;\n"
        "initval; a = log(2); y = log(4); p = log(3); end;\n")
    rest = "shocks; var ea; stderr 0.01; var ey; stderr 0.01; var ep; stderr 0.005; end;\nsteady;\nvarobs y p;\n"
    data = {k: np.log(c) + Q[k] - Q[k].mean() for k, c in (("y", 4), ("p", 3))}
    return run(tmp_path, head + model + rest + ("" if log else "options_.loglinear = true;\n") + statements,
               data=data if log else {k: np.exp(v) for k, v in data.items()}, **kw)


@pytest.mark.parametrize("kind", ["unconditional", "conditional"])
def test_loglinear(tmp_path, kind):
    """Dynare (Octave): -2.613705 in the initial values of y, log(4) - 4 more than in the model written in logs."""
    text = "calib_smoother(datafile=q) y p a;\nsmoother2histval;\n"
    text += "forecast(periods=8, nograph) y p a;\n" if kind == "unconditional" else (
        "conditional_forecast_paths; var y; periods 1:2; values 1.4; var p; periods 1:2; values 1.12; var a; periods 1:2; values 0.7; end;\n"
        "conditional_forecast(parameter_set=calibration, controlled_varexo=(ey, ep, ea), periods=8, replic=10);\n")
    text += FORECAST.replace("unconditional", kind).replace("y p r a", "y p a")
    a, w = _logs(tmp_path / "a", False, text)
    assert ids(w) == ["forecast-decomposition-loglinear"] and not said(w, ForecastDecompositionWarning)
    b, w = _logs(tmp_path / "b", True, text)
    assert ids(w) == []
    np.testing.assert_allclose(fd(a, kind), fd(b, kind), rtol=0, atol=1e-13)
    c, w = _logs(tmp_path / "c", False, text, replicate_dynare_bugs=True)
    assert "forecast-decomposition-loglinear" in ids(w)
    np.testing.assert_allclose(fd(c, kind)[0, 3:, 40], [-2.613705, -2.629361 if kind == "unconditional" else -2.6], atol=2e-6)


def test_conditional_forecast_with_one_controlled_shock(tmp_path):
    text = BASE + CALIB + ("smoother2histval;\nconditional_forecast_paths; var r; periods 1:4; values 0.03; end;\nconditional_forecast("
                           "parameter_set=calibration, controlled_varexo=(ep), periods=8);\n") + FORECAST.replace("unconditional", "conditional")
    r, w = run(tmp_path / "a", text)
    assert ids(w) == ["conditional-decomposition-all-shocks"]
    x = fd(r, "conditional")
    np.testing.assert_allclose(x[2, 0, 40:], x[2, 0, 39] * .8 ** np.arange(1, 9), atol=1e-15)          # no new ea
    assert np.abs(x[3, 2, 40:44]).max() > 1e-3 and np.abs(x[:, 3, 40:]).max() < 2e-3                      # what the draws leave
    with pytest.raises(ResultsError, match="non-existent field 'ea'"):
        run(tmp_path / "b", text, replicate_dynare_bugs=True)


@pytest.mark.parametrize("kind", ["unconditional", "conditional"])
@pytest.mark.parametrize("rep", [False, True])
def test_the_red_line(tmp_path, monkeypatch, kind, rep):
    """Octave: 40 observations, line at 41.5 (unconditional) and 40.5 (conditional), also on an axis of dates."""
    from pydyn import gfx
    lines, plot = [], gfx.Gfx.plot
    monkeypatch.setattr(gfx.Gfx, "plot", lambda self, x, y=None, fmt=None, **kw: (lines.append(float(np.ravel(x)[0])) if fmt == "-r" and np.ravel(x)[0] != 1 else None,
                                                                                 plot(self, x, y, fmt, **kw))[1])
    text = BASE + CALIB + "smoother2histval;\n" + (
        "forecast(periods=8) y p r a;\n" if kind == "unconditional" else
        "conditional_forecast_paths; var r; periods 1:4; values 0.03; var y; periods 1:4; values 0.01; var a; periods 1:4; values 0.005; end;\n"
        "conditional_forecast(parameter_set=calibration, controlled_varexo=(ep, ey, ea), periods=8, replic=10);\n")
    text += FORECAST.replace("unconditional", kind).replace(", nograph", "").replace("y p r a;", "y;")
    _, w = run(tmp_path / "a", text, nograph=False, replicate_dynare_bugs=rep)
    assert lines == [41.5 if rep and kind == "unconditional" else 40.5]
    assert ("forecast-decomposition-line" in ids(w)) == (kind == "unconditional")
    lines.clear()
    r, w = run(tmp_path / "b", text, nograph=False, dates=q3, replicate_dynare_bugs=rep)
    assert lines == ([41.5 if kind == "unconditional" else 40.5] if rep else [2000.375]) and "forecast-decomposition-line" in ids(w)
    if not rep:
        for type_, line in (("qoq", 2000.375), ("yoy", 2000.375), ("aoa", 1999.5)):
            lines.clear()
            r.set_options("plot_shock_decomp.type", type_)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                r.fig_shock_decomposition([1], forecast_type=kind)
            assert lines == [line]


def test_refusals(tmp_path):
    with pytest.raises(ResultsError, match="cannot be combined"):
        run(tmp_path, BASE + CALIB + f"smoother2histval;\nforecast(periods={N}, nograph) y p r a;\n" + SET + FORECAST)
    for bad in ("-1", "2.5", "[1 2]", "NaN", "Inf", "'8'", "true"):
        with pytest.raises(ResultsError, match="must be a non-negative integer"):
            run(tmp_path, BASE + f"options_.shock_decomp.forecast_periods = {bad};\n" + SD)
    a, w = run(tmp_path / "a", BASE + "options_.shock_decomp.forecast_periods = [];\n" + SD)
    b, _ = run(tmp_path / "b", BASE + SD)
    assert np.array_equal(z(a), z(b)) and not w
    assert forecast_periods(np.float64(3)) == 3 and forecast_periods(None) == 0


def test_realtime_says_that_it_has_its_own_option(tmp_path):
    rt = "realtime_shock_decomposition(datafile=q, nobs=40, parameter_set=calibration, forecast=2, nograph) y;\n"
    a, w = run(tmp_path / "a", BASE + SET + rt + rt)
    b, _ = run(tmp_path / "b", BASE + rt)
    text, = said(w, ForecastDecompositionWarning)
    assert "realtime_shock_decomposition(forecast=8" in text
    assert np.array_equal(np.asarray(a.oo_["realtime_shock_decomposition"]["pool"]), np.asarray(b.oo_["realtime_shock_decomposition"]["pool"]))


# ---------------------------------------------------------------------------------- the figures
def sheet(folder, name="y"):
    openpyxl = pytest.importorskip("openpyxl")
    f = max((folder / "m" / "Output").glob("*.xlsx"), key=lambda p: p.stat().st_mtime_ns)
    rows = list(openpyxl.load_workbook(f)[name].iter_rows(values_only=True))
    head = next(r for r in rows if r[0] == "Decomposition")
    return head, [r for r in rows if isinstance(r[0], (int, float))]


# data 1990Q3 to 2000Q2: the forecast starts in 2000Q3; the first year with a fourth quarter after the sample is 2000
@pytest.mark.parametrize("options, line, first", [
    ("", 2000.375, 2000.5), ("type=qoq", 2000.375, 2000.5), ("type=yoy", 2000.375, 2000.5), ("type=aoa", 1999.5, 2000),
    ("plot_init_date=1998Q1", 2000.375, 2000.5), ("plot_init_date=2001Q1", None, 2001), ("plot_end_date=1999Q4", None, None),
    ("diff", 2000.375, 2000.5)])
@pytest.mark.parametrize("icd", [False, True])
def test_the_figures_mark_the_start(tmp_path, monkeypatch, options, line, first, icd):
    from pydyn import gfx
    lines, plot = [], gfx.Gfx.plot

    def spy(self, x, y=None, fmt=None, **kw):
        if fmt == "-r":
            lines.append(list(np.ravel(x)))
        return plot(self, x, y, fmt, **kw)
    monkeypatch.setattr(gfx.Gfx, "plot", spy)
    if icd:                    # the statement resets its options, so the figure is drawn again from the run
        r, _ = run(tmp_path, BASE + SET + CALIB + ICD, dates=q3, nograph=False)
        lines.clear()
        for item in [s for s in options.split(",") if s]:
            key, _, value = item.partition("=")
            r.set_options("plot_shock_decomp." + key, value or np.bool_(True))
        r.set_options("plot_shock_decomp.write_xls", np.bool_(True))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r.fig_shock_decomposition([1], init_cond=True)
    else:
        run(tmp_path, BASE + SET + SD + f"plot_shock_decomposition(write_xls{', ' if options else ''}{options}) y;\n", dates=q3, nograph=False)
    assert lines == ([] if line is None else [[line, line]])
    head, rows = sheet(tmp_path)
    marked = [r[0] for r in rows if head[-1] == "Forecast" and r[-1] == 1]
    assert (marked[0] if marked else None) == first and marked == [r[0] for r in rows if first is not None and r[0] >= first]


def test_annual_squeeze_and_first_plot(tmp_path, monkeypatch):
    """q2a (the annual sums), the figure of shock_decomposition itself, and no line without the setting."""
    from pydyn import gfx
    lines, plot = [], gfx.Gfx.plot
    monkeypatch.setattr(gfx.Gfx, "plot", lambda self, x, y=None, fmt=None, **kw: (lines.append(float(np.ravel(x)[0])) if fmt == "-r" else None,
                                                                                 plot(self, x, y, fmt, **kw))[1])
    q2a = ("options_.plot_shock_decomp.q2a.qname='y';\noptions_.plot_shock_decomp.q2a.name='yy';\noptions_.plot_shock_decomp.q2a.plot=2;\n"
           "plot_shock_decomposition(type=aoa) y;\n")
    drawn = SD.replace(", nograph", "").replace("y p r", "y")
    run(tmp_path / "a", BASE + SET + drawn + q2a, dates=q3, nograph=False)
    assert lines == [2000.375, 1999.5]
    lines.clear()
    run(tmp_path / "b", BASE + drawn + q2a, dates=q3, nograph=False)
    assert lines == []
    run(tmp_path / "c", BASE + SET + drawn, nograph=False)                # data without dates: periods 1, 2, ...
    assert lines == [40.5]


def test_a_changed_setting_recomputes_the_initial_conditions(tmp_path):
    r, _ = run(tmp_path, BASE + SET + CALIB + ICD + "options_.shock_decomp.forecast_periods = 2;\n" + ICD)
    assert z(r, "initval_decomposition").shape[2] == 42


# ---------------------------------------------------------------------------------- the Python API
def test_python_api(tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    from pydyn import plotting
    (tmp_path / "m.mod").write_text(BASE)
    m = pydyn.Model(pydyn.run_preprocessor(str(tmp_path / "m.mod")))
    Y = np.column_stack([Q["y"], Q["p"]])
    longer = np.vstack([Y, np.full((N, 2), np.nan)])
    sd, icd = smoother.shock_decomposition(m, Y, forecast_periods=N), smoother.initial_condition_decomposition(m, Y, forecast_periods=N)
    np.testing.assert_allclose(sd.z, smoother.shock_decomposition(m, longer).z, rtol=0, atol=1e-15)
    np.testing.assert_allclose(icd.z, smoother.initial_condition_decomposition(m, longer).z, rtol=0, atol=1e-15)
    res = smoother.smooth(m, Y)
    assert np.array_equal(smoother.shock_decomposition(m, res, forecast_periods=N).z, sd.z) and res.nobs == 40
    grouped = smoother.group_shocks(sd, {"supply": ["ea", "ey"], "prices": ["ep"]})
    for d, kw, at in ((sd, {}, 40.5), (grouped, {}, 40.5), (icd, {}, 40.5), (sd, dict(type="yoy"), 40.5),
                      (sd, dict(type="aoa", first_quarter=3), 10.5), (sd, dict(plot_end_date=30), None),
                      (sd, dict(detail_plot=True), 40.5), (smoother.squeeze_shock_decomposition(sd, ["y"]), {}, 40.5)):
        figs = plotting.plot_shock_decomposition(d, var_list=["y"], **kw)
        axes = [ax for ax in figs[0].axes if ax.get_visible() and ax.has_data()]
        for ax in axes:
            red = [ln.get_xdata()[0] for ln in ax.get_lines() if ln.get_color() == "r"]
            assert red == ([] if at is None else [at])
        matplotlib.pyplot.close("all")
    assert smoother.decomposition_plot_data(smoother.shock_decomposition(m, Y)).forecast_start is None
    with pytest.raises(smoother.SmootherError, match="same forecast_periods"):
        smoother.apply_init2shocks(sd, smoother.initial_condition_decomposition(m, Y), [("y", "ey")])
    with pytest.raises(ValueError, match="non-negative integer"):
        smoother.shock_decomposition(m, Y, forecast_periods=-1)
    with pytest.raises(TypeError, match="use forecast=N"):
        smoother.realtime_shock_decomposition(m, Y, forecast_periods=2)
    (tmp_path / "s.mod").write_text(BASE + SET)                          # the setting of the .mod file is the default
    s = pydyn.Model(pydyn.run_preprocessor(str(tmp_path / "s.mod")))
    assert np.array_equal(smoother.shock_decomposition(s, Y).z, sd.z)
    assert smoother.shock_decomposition(s, Y, forecast_periods=0).z.shape[2] == 40


def test_skewed_shocks(tmp_path):
    """kalman_algo=5: the forecast continues the smoothed state.  Rows of NaN give it up to the error of the pruning (prune_tol)."""
    (tmp_path / "m.mod").write_text(BASE + "shocks; skew ea = 0.6; end;\n")
    m = pydyn.Model(pydyn.run_preprocessor(str(tmp_path / "m.mod")))
    Y = np.column_stack([Q["y"], Q["p"]])[:12]
    longer = np.vstack([Y, np.full((4, 2), np.nan)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        kw = dict(kalman_algo=5, skewed_kalman=dict(prune_tol=0.0))
        a, b = smoother.shock_decomposition(m, Y, forecast_periods=4, **kw), smoother.shock_decomposition(m, longer, **kw)
    np.testing.assert_allclose(a.z, b.z, rtol=0, atol=1e-12)


def test_occbin_is_refused_and_rows_of_nan_work(tmp_path):
    import shutil
    from types import SimpleNamespace
    from test_occbin_estimation import REF, OccbinEstimation, ref
    from pydyn.occbin_filter import occbin_shock_decomposition
    with pytest.raises(NotImplementedError, match="rows of NaN"):
        occbin_shock_decomposition(None, None, None, [], [], forecast_periods=4)
    with pytest.raises(NotImplementedError, match="OccBin"):
        smoother.shock_decomposition(SimpleNamespace(), _occbin_result(), init_state=0, forecast_periods=4)
    text = (REF / "occest_nkm.mod").read_text()
    solo = text[:text.index("\nestimation(")] if "\nestimation(" in text else text
    with pytest.raises(ResultsError, match="not supported in a model with occbin_constraints"):
        run(tmp_path / "r", solo + "\n" + SET + "shock_decomposition(parameter_set=calibration, nograph);\n")
    shutil.copy(REF / "occest_nkm.mod", tmp_path)
    (tmp_path / "s.mod").write_text(text + "\n" + SET)
    theta, data = ref("occest_nkm_smoother")["x0"], np.atleast_2d(ref("occest_nkm_lik")["data"].T).T
    out = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name, d in (("occest_nkm", data), ("occest_nkm", np.vstack([data, np.full((N, data.shape[1]), np.nan)])), ("s", data)):
            m = pydyn.Model(pydyn.run_preprocessor(str(tmp_path / f"{name}.mod")))
            e = OccbinEstimation(m, data={v: d[:, j] for j, v in enumerate(m.varobs)}, nobs=len(d), first_obs=1)
            sm = e.occbin_smoother(theta)
            if name == "s":
                with pytest.raises(NotImplementedError, match="rows of NaN"):
                    e.occbin_shock_decomposition(theta, sm)
            else:
                out.append(e.occbin_shock_decomposition(theta, sm)["decomp"].z)
    T = len(data)
    assert out[1].shape[2] == T + N and np.abs(out[1][:, -1, T:]).max() > 1e-4
    np.testing.assert_allclose(out[1][:, :, :T], out[0], atol=1e-10)


def _occbin_result():
    r = object.__new__(smoother.SmootherResult)
    r.occbin = object()
    return r


# ---------------------------------------------------------------------------------- Excel files
def book(path, rows=48, dates=True, column=None, cell=None, future_p=0):
    openpyxl = pytest.importorskip("openpyxl")
    w = openpyxl.Workbook()
    s = w.active
    s.append(([None] if dates else []) + list(Q) + ([column] if column else []))
    for i in range(rows):
        s.append(([q3(i)] if dates else []) + [float(v[i]) if i < 40 else .001 if k == "p" and i < 40 + future_p else cell for k, v in Q.items()]
                 + ([i + 1] if column else []))
    w.save(path)


XLS = SD.replace("datafile=q", "datafile='d.xlsx'")


def run_xls(folder, text=XLS, line="", **kw):
    folder.mkdir(exist_ok=True)
    book(folder / "d.xlsx", **kw)
    return run(folder, BASE + line + text)


def test_dated_rows_without_numbers(tmp_path):
    r, w = run_xls(tmp_path / "a", XLS + CALIB.replace("datafile=q", "datafile='d.xlsx'") + XLS)
    text, = said(w, DroppedRowsWarning)                                           # once, though several commands read the file
    assert z(r).shape[2] == 40
    for part in ("d.xlsx", "last 8 rows", "2000Q3 to 2002Q2", "forecast_periods = 8;", ".csv", "column of numbers"):
        assert part in text
    _, w = run_xls(tmp_path / "b", rows=41)
    assert "the last row" in said(w, DroppedRowsWarning)[0]
    _, w = run_xls(tmp_path / "f", future_p=4)
    assert "last 4 rows" in said(w, DroppedRowsWarning)[0] and "2001Q3 to 2002Q2" in said(w, DroppedRowsWarning)[0]
    for k, kw in enumerate((dict(rows=40), dict(dates=False), dict(future_p=8))):       # nothing dropped, or empty rows only
        _, w = run_xls(tmp_path / f"c{k}", **kw)
        assert not said(w, DroppedRowsWarning)


def test_the_remedies_work(tmp_path):
    """What the warning advises gives the decomposition over the sample and the 8 periods; what it says does not help does not."""
    want = z(run(tmp_path / "w", BASE + SD, missing=N)[0])
    one, _ = run_xls(tmp_path / "a", line=SET)
    two, w2 = run(tmp_path / "b", BASE + SD, missing=N, dates=q3)                       # the .csv file
    three, w3 = run_xls(tmp_path / "c", column="row")
    for r in (one, two, three):
        np.testing.assert_allclose(z(r), want, rtol=0, atol=1e-15)
    assert not said(w2 + w3, DroppedRowsWarning)
    for name, kw in (("d", dict(cell="NaN")), ("e", {})):
        opt = ", xls_range=A1:C49" if name == "e" else ""
        r, w = run_xls(tmp_path / name, "estimated_params; stderr ea, 0.01, normal_pdf, 0.01, 0.001; end;\n"
                       f"estimation(datafile='d.xlsx', mode_compute=0, order=1, mh_replic=0, nograph, smoother{opt}) y;\n", **kw)
        assert np.size(r.oo_["SmoothedVariables"]["y"]) == 40 and len(said(w, DroppedRowsWarning)) == 1


def test_estimation_class_warns_too(tmp_path):
    from pydyn.estimation import load_data
    book(tmp_path / "d.xlsx")
    for f in (load_data, smoother.load_data):
        with pytest.warns(DroppedRowsWarning, match="2000Q3 to 2002Q2"):
            assert f(str(tmp_path / "d.xlsx"), ["y", "p"]).shape == (40, 2)
