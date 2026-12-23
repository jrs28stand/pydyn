"""Order 2 and cubature of the news-shock OBC method from a mod file (native ``options_.occbin.obc_*`` lines) and from the
``Occbin.simulate`` keywords: the route ``occbin_solver`` -> ``Occbin.run`` -> ``Occbin.simulate`` -> ``HigherOrderNews`` against the
class-level results and against DynareOBC (reference/dynareobc_octave/ref_o2.mat), the refusals, ``HONOURED_MATLAB_OPTIONS`` and the
estimation lines (``obc_horizon_max``, ``obc_formulation``).  Mirrors the options of JDyn (docs/OBC_CUBATURE_FAILURES.md, settings table).
"""
import os
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest
from scipy.io import loadmat

import pydyn
from pydyn import obc_options as op
from pydyn.obc_ho import HigherOrderNews
from pydyn.occbin import Occbin
from pydyn.occbin_estimation import OccbinEstimation
from pydyn.options import HONOURED_MATLAB_OPTIONS, warn_unhonoured_matlab_options

ROOT = Path(__file__).resolve().parent.parent
REF = Path(os.environ.get("PYDYN_REF", str(ROOT / "reference")))
DOBC = REF / "dynareobc_octave"
NSH = 300


@pytest.fixture(scope="module")
def shocks():
    return loadmat(DOBC / "shocks.mat", squeeze_me=True)["ShockSequence"].reshape(-1, 1)


def _nk_text(shocks, lines):
    src = (DOBC / "nk_occ.mod").read_text().replace("occbin_setup;", "")
    return (src + "\nshocks(surprise,overwrite);\nvar e;\nperiods " + ", ".join(str(i) for i in range(1, len(shocks) + 1)) + ";\nvalues "
            + ", ".join(repr(float(x)) for x in shocks[:, 0]) + ";\nend;\n" + lines + f"occbin_setup(simul_periods={len(shocks)});\noccbin_solver;\n")


def _run(tmp, shocks, lines, name="nk_native.mod"):
    p = tmp / name
    p.write_text(_nk_text(shocks, lines))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pydyn.dynare(p)


def _model(tmp, text, name="m.mod"):
    p = tmp / name
    p.write_text(text)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pydyn.Model(pydyn.run_preprocessor(p))


@pytest.fixture(scope="module")
def nk(tmp_path_factory, shocks):
    d = tmp_path_factory.mktemp("nk_native")
    shutil.copy(DOBC / "nk_occ.mod", d)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pydyn.Model(pydyn.run_preprocessor(d / "nk_occ.mod"))


def _ref_o2(m):
    r = loadmat(DOBC / "ref_o2.mat", squeeze_me=True)
    names = [str(n).strip() for n in r["names"]]
    return r["endo"][[names.index(n) for n in m.endo_names]].T


# ------------------------------------------------------------------------------------------------ order 2 from a mod file
def test_native_order_two_reproduces_dynareobc(tmp_path, shocks):
    """``obc_method = 'news'; obc_order = 2;`` + ``occbin_solver`` simulates through HigherOrderNews: DynareOBC's order-2 path (3e-16)."""
    out = _run(tmp_path, shocks, "options_.occbin.obc_method = 'news';\noptions_.occbin.obc_order = 2;\n"
                                 "options_.occbin.obc_horizon = 32;\noptions_.occbin.obc_check_ahead = 32;\n")
    m = out.model
    pw = np.asarray(out.oo_["occbin"]["simul"]["piecewise"])
    lin = np.asarray(out.oo_["occbin"]["simul"]["linear"])
    E = _ref_o2(m)
    np.testing.assert_allclose(pw, E, atol=1e-13)
    assert (E[:, list(m.endo_names).index("R")] < 1 + 1e-9).sum() > 50
    h = HigherOrderNews(m, order=2, horizon=32, check_ahead=32)
    r = h.simulate(shocks)
    np.testing.assert_allclose(pw, r["with_bound"], atol=1e-13)
    np.testing.assert_allclose(lin, r["without_bound"], atol=1e-13)           # `linear`: the pruned path without the bound
    assert np.abs(lin - pw).max() > 1e-3
    assert pydyn.options.warn_unhonoured_matlab_options(m) == []                # every line is honoured: no warning


def test_native_order_two_result_object(nk, shocks):
    """The OccbinResult of the order-2 route: paths, regime history from the wedges, per-period counts in ``news``."""
    ob = Occbin(nk)
    res = ob.simulate(shocks, periods=NSH, obc_method="news", obc_order=2, obc_horizon=32, obc_check_ahead=32)
    r = HigherOrderNews(nk, order=2, horizon=32, check_ahead=32).simulate(shocks)
    np.testing.assert_allclose(res.piecewise, r["with_bound"], rtol=0, atol=1e-13)
    np.testing.assert_allclose(res.linear, r["without_bound"], rtol=0, atol=1e-13)
    nw = res.news
    assert nw["order"] == 2 and nw["cubature"] is False and nw["solver"] == "ho" and nw["formulation"] == "lcp"
    np.testing.assert_allclose(nw["wedges"], r["wedges"], rtol=0, atol=1e-13)
    assert set(("relevant", "dropped", "dropped_a", "dropped_b", "dropped_c", "run_share")) <= set(nw)
    bind = r["wedges"].max(axis=1) > 1e-9
    assert bind.sum() > 10
    assert all((rh[0][0][0] == 1) == b or rh[0][0][0] in (0, 1) for rh, b in zip(res.regime_history, bind))
    first = np.flatnonzero(bind)[0]
    assert res.regime_history[first][0][0][-1] in (0, 1) and 1 in res.regime_history[first][0][0]
    assert res.regime_history[int(np.flatnonzero(~bind)[0])][0] == ([0], [1])


def test_periods_beyond_the_shocks_are_zero_realisations(nk, shocks):
    """Every period is solved: shocks are padded with zero rows up to ``periods`` (not a continuation of the last path)."""
    ob = Occbin(nk)
    short = shocks[:20]
    res = ob.simulate(short, periods=30, obc_method="news", obc_order=2, obc_horizon=32, obc_check_ahead=32)
    assert res.piecewise.shape == (30, nk.n_endo)
    r = HigherOrderNews(nk, order=2, horizon=32, check_ahead=32).simulate(np.vstack([short, np.zeros((10, 1))]))
    np.testing.assert_allclose(res.piecewise, r["with_bound"], rtol=0, atol=1e-13)
    pre = ob.simulate(short, periods=30, obc_method="news", obc_order=2, obc_horizon=32, obc_check_ahead=32,
                      init=np.full(nk.n_endo, 0.0))                              # init = deviations from the steady state
    np.testing.assert_allclose(pre.piecewise, res.piecewise, rtol=0, atol=1e-13)


# ------------------------------------------------------------------------------------------------ cubature
def test_native_cubature_reproduces_class_level(tmp_path, nk, shocks):
    """One cubature case: native lines (one region, level 7, no M diagnostic) equal the class and the keyword route, and counts are stored."""
    lines = ("options_.occbin.obc_method = 'news';\noptions_.occbin.obc_order = 2;\noptions_.occbin.obc_cubature = true;\n"
             "options_.occbin.obc_cubature_regions = 1;\noptions_.occbin.obc_qmc_level = 7;\noptions_.occbin.obc_m_diagnostic = false;\n"
             "options_.occbin.obc_horizon = 32;\noptions_.occbin.obc_check_ahead = 32;\n"
             "options_.occbin.obc_cubature_milp_time_limit = [];\noptions_.occbin.obc_cubature_failure_tolerance = 0;\n"
             "options_.occbin.obc_cubature_undecided_tolerance = 0.005;\noptions_.occbin.obc_cubature_undecided_min_points = 3;\n"
             "options_.occbin.obc_cubature_undecided_period_tolerance = [];\noptions_.occbin.obc_cubature_undecided_run_start = 20000;\n"
             "options_.occbin.obc_periods_of_uncertainty = 16;\n")
    out = _run(tmp_path, shocks, lines, "nk_cub.mod")
    pw = np.asarray(out.oo_["occbin"]["simul"]["piecewise"])
    h = HigherOrderNews(nk, order=2, horizon=32, check_ahead=32, cubature=True, qmc_level=7, regions=1, m_diagnostic=False)
    r = h.simulate(shocks)
    np.testing.assert_allclose(pw, r["with_bound"], atol=1e-13)
    assert np.abs(pw - _ref_o2(nk)).max() > 1e-6                                # cubature changes the path
    kw = Occbin(out.model).mod_options()
    assert kw["obc_cubature"] is True and kw["obc_cubature_regions"] == 1 and kw["obc_qmc_level"] == 7
    assert kw["obc_cubature_milp_time_limit"] is None and kw["obc_m_diagnostic"] is False and kw["obc_horizon"] == 32
    kw.pop("periods", None)
    res = Occbin(nk).simulate(shocks, periods=NSH, **kw)
    np.testing.assert_allclose(res.piecewise, pw, rtol=0, atol=1e-13)
    assert res.news["cubature"] is True and res.news["relevant"].sum() > 0 and res.news["relevant_points"] > 0
    np.testing.assert_array_equal(res.news["relevant"], r["relevant"])
    assert res.news["cubature_points"] == h.stats["cubature_points"] > 0
    assert warn_unhonoured_matlab_options(out.model) == []


def test_cubature_without_order_two_is_order_one_cubature(nk, shocks):
    """``obc_cubature`` alone routes to HigherOrderNews at order 1."""
    res = Occbin(nk).simulate(shocks[:60], periods=60, obc_method="news", obc_cubature=True, obc_cubature_regions=1, obc_qmc_level=5,
                              obc_horizon=32, obc_check_ahead=32, obc_m_diagnostic=False)
    r = HigherOrderNews(nk, order=1, horizon=32, check_ahead=32, cubature=True, qmc_level=5, regions=1,
                        m_diagnostic=False).simulate(shocks[:60])
    np.testing.assert_allclose(res.piecewise, r["with_bound"], rtol=0, atol=1e-13)
    assert res.news["order"] == 1 and res.news["cubature"] is True


def test_regime_formulation_routes_to_higher_order_regime(tmp_path):
    """An approximate-class model (NKM) under 'auto' goes to HigherOrderRegime; obc_formulation='lcp' is the LCP class."""
    shutil.copy(REF / "occest_nkm.mod", tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = pydyn.Model(pydyn.run_preprocessor(tmp_path / "occest_nkm.mod"))
    S = np.random.default_rng(4).normal(size=(40, m.n_exo))
    ob = Occbin(m)
    a = ob.simulate(S, periods=40, obc_method="news", obc_order=2)
    b = ob.simulate(S, periods=40, obc_method="news", obc_order=2, obc_formulation="lcp")
    assert a.news["formulation"] == "regime" and b.news["formulation"] == "lcp"
    from pydyn.obc_regime_ho import HigherOrderRegime
    ref = HigherOrderRegime(m, order=2, horizon=40, check_ahead=40).simulate(S)
    np.testing.assert_allclose(a.piecewise, ref["with_bound"], rtol=0, atol=1e-12)
    with pytest.raises(ValueError, match="hybrid"):
        ob.simulate(S, periods=40, obc_method="news", obc_order=2, obc_formulation="hybrid")


# ------------------------------------------------------------------------------------------------ refusals
def test_refusals(nk, shocks):
    ob = Occbin(nk)
    S = shocks[:5]
    sim = lambda **k: ob.simulate(S, periods=5, **k)            # noqa: E731
    for bad in (0, 4, 1.5, "x", -1, [1, 2]):
        with pytest.raises(ValueError, match="obc_order"):
            sim(obc_method="news", obc_order=bad)
    with pytest.raises(ValueError, match="need obc_method='news'"):
        sim(obc_order=2)                                         # the default method is occbin
    with pytest.raises(ValueError, match="need obc_method='news'"):
        sim(obc_cubature=True)
    with pytest.raises(ValueError, match="obc_selection"):
        sim(obc_method="news", obc_order=2, obc_selection="longest")
    with pytest.raises(ValueError, match="obc_cubature_failure_tolerance > 0 needs obc_cubature"):
        sim(obc_method="news", obc_cubature_failure_tolerance=0.1)
    with pytest.raises(ValueError, match="obc_cubature_failure_tolerance"):
        sim(obc_method="news", obc_cubature=True, obc_cubature_failure_tolerance=1.0)
    with pytest.raises(ValueError, match="obc_cubature_regions"):
        sim(obc_method="news", obc_cubature_regions="most")
    with pytest.raises(ValueError, match="obc_cubature_regions"):
        sim(obc_method="news", obc_cubature_regions=-2)
    with pytest.raises(ValueError, match="obc_qmc_level"):
        sim(obc_method="news", obc_order=2, obc_qmc_level=-1)
    with pytest.raises(ValueError, match="obc_periods_of_uncertainty"):
        sim(obc_method="news", obc_order=2, obc_periods_of_uncertainty=0)
    with pytest.raises(ValueError, match="obc_cubature_undecided_tolerance"):
        sim(obc_method="news", obc_cubature=True, obc_cubature_undecided_tolerance=1.5)
    with pytest.raises(ValueError, match="obc_cubature_undecided_min_points"):
        sim(obc_method="news", obc_cubature=True, obc_cubature_undecided_min_points=-1)
    with pytest.raises(ValueError, match="obc_cubature_milp_time_limit"):
        sim(obc_method="news", obc_cubature=True, obc_cubature_milp_time_limit=-1)
    with pytest.raises(ValueError, match="obc_m_diagnostic"):
        sim(obc_method="news", obc_cubature=True, obc_m_diagnostic="all")
    with pytest.raises(ValueError, match="obc_cubature must be true or false"):
        sim(obc_method="news", obc_cubature="maybe")
    with pytest.raises(ValueError, match="OccBin options"):
        sim(obc_method="news", obc_order=2, curb_retrench=True)
    with pytest.raises(ValueError, match="obc_check_ahead"):
        sim(obc_method="news", obc_order=2, obc_check_ahead=-3)
    with pytest.raises(ValueError, match="columns"):
        ob.simulate(np.zeros((3, 2)), periods=5, obc_method="news", obc_order=2)


def test_native_line_errors_reach_the_user(tmp_path, shocks):
    """Invalid native values are errors of occbin_solver, not silently ignored."""
    for line, msg in (("obc_order = 4;", "obc_order must be 1, 2 or 3"), ("obc_order = 1.5;", "obc_order must be 1, 2 or 3"),
                      ("obc_cubature = 'perhaps';", "obc_cubature must be true or false"),
                      ("obc_qmc_level = -2;", "obc_qmc_level"), ("obc_cubature_regions = 'few';", "obc_cubature_regions"),
                      ("obc_horizon = 0;", "obc_horizon"),
                      ("obc_pruning = 'kim';", "obc_pruning"), ("obc_cubature_undecided_run_start = 2.5;", "obc_cubature_undecided_run_start")):
        with pytest.raises(Exception, match=msg):
            _run(tmp_path, shocks[:20], "options_.occbin.obc_method = 'news';\noptions_.occbin." + line + "\n", "bad.mod")
    with pytest.raises(Exception, match="need obc_method='news'"):                         # order 2 with the default method
        _run(tmp_path, shocks[:20], "options_.occbin.obc_order = 2;\n", "bad2.mod")


def test_honoured_fields_are_registered():
    for f in op.ALL_FIELDS:
        assert f"occbin.{f}" in HONOURED_MATLAB_OPTIONS
    assert {"obc_formulation", "obc_horizon_max", "obc_order", "obc_cubature", "obc_periods_of_uncertainty", "obc_qmc_level", "obc_cubature_regions",
            "obc_cubature_milp_time_limit", "obc_cubature_failure_tolerance", "obc_cubature_undecided_tolerance",
            "obc_cubature_undecided_period_tolerance", "obc_cubature_undecided_min_points", "obc_cubature_undecided_run_start",
            "obc_m_diagnostic"} <= set(op.ALL_FIELDS)


def test_unknown_obc_field_still_warns(tmp_path, shocks):
    p = tmp_path / "w.mod"
    p.write_text(_nk_text(shocks[:5], "options_.occbin.obc_order = 1;\noptions_.occbin.obc_speed = 3;\n"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = pydyn.Model(pydyn.run_preprocessor(p))
    assert warn_unhonoured_matlab_options(m) == ["occbin.obc_speed"]


def test_parsers_accept_what_matlab_writes():
    assert op.parse_flag(np.True_, "f") is True and op.parse_flag(np.float64(0), "f") is False and op.parse_flag("true", "f") is True
    assert op.parse_order(np.float64(2.0)) == 2 and op.parse_order("1") == 1
    assert op.parse_regions("all") == "all" and op.parse_regions(0) == "all" and op.parse_regions(np.float64(4)) == 4
    assert op.parse_mdiag(True) == "s" and op.parse_mdiag(False) is False and op.parse_mdiag("full") == "full"
    assert op.parse_nothing_or(float, np.zeros((0, 0)), "x") is None and op.parse_nothing_or(float, "none", "x") is None
    assert op.parse_horizon_max(np.zeros((0, 0))) is None and op.parse_horizon_max(0) is None and op.parse_horizon_max(np.float64(90)) == 90
    for bad in (-1, 2.5, "x", [1, 2]):
        with pytest.raises(ValueError, match="obc_horizon_max"):
            op.parse_horizon_max(bad)


# ------------------------------------------------------------------------------------------------ estimation
@pytest.fixture(scope="module")
def nkms_data():
    r = loadmat(REF / "occest_nkms_lik.mat", squeeze_me=True)
    return np.atleast_2d(r["data"].T).T


def _est_model(tmp, lines):
    src = (REF / "occest_nkms.mod").read_text()
    return _model(tmp, lines + src, "occest_nkms_nat.mod")


def _est(m, data, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return OccbinEstimation(m, data={v: data[:, j] for j, v in enumerate(m.varobs)}, nobs=data.shape[0], first_obs=1,
                                occbin={"likelihood_inversion_filter": True}, **kw)


def test_estimation_native_horizon_max_and_formulation(tmp_path, nkms_data):
    e0 = _est(_est_model(tmp_path, ""), nkms_data)
    assert e0.obc_horizon_max is None and e0.obc_formulation == "auto"
    m = _est_model(tmp_path, "options_.occbin.obc_method = 'news';\noptions_.occbin.obc_horizon_max = 70;\n"
                             "options_.occbin.obc_formulation = 'regime';\n")
    assert warn_unhonoured_matlab_options(m) == []
    e = _est(m, nkms_data)
    assert (e.obc_method, e.obc_horizon, e.obc_horizon_max, e.obc_formulation) == ("news", 40, 70, "regime")
    sol = e._news_solver(Occbin(m))                                                   # the native lines reach the filter's solver
    assert (sol.horizon, sol.horizon_max) == (40, 70) and sol.formulation == "regime"
    k = _est(m, nkms_data, obc_horizon_max=120, obc_formulation="lcp")                  # the keyword wins
    assert (k.obc_horizon_max, k.obc_formulation) == (120, "lcp")
    assert _est(m, nkms_data, obc_horizon_max=0).obc_horizon_max is None              # 0: off


def test_estimation_native_line_refusals(tmp_path, nkms_data):
    for line in ("obc_horizon_max = -4;", "obc_horizon_max = 2.5;", "obc_horizon_max = 'x';"):
        with pytest.raises(ValueError, match="obc_horizon_max"):
            _est(_est_model(tmp_path, "options_.occbin.obc_method = 'news';\noptions_.occbin." + line + "\n"), nkms_data)
    with pytest.raises(ValueError, match="below obc_horizon"):
        _est(_est_model(tmp_path, "options_.occbin.obc_horizon_max = 10;\n"), nkms_data)
    with pytest.raises(ValueError, match="below obc_horizon"):
        _est(_est_model(tmp_path, ""), nkms_data, obc_horizon=50, obc_horizon_max=45)
    with pytest.raises(ValueError, match="unknown obc_formulation"):
        _est(_est_model(tmp_path, "options_.occbin.obc_formulation = 'fast';\n"), nkms_data)
    with pytest.raises(ValueError, match="simulation options"):
        _est(_est_model(tmp_path, "options_.occbin.obc_method = 'news';\noptions_.occbin.obc_order = 2;\n"), nkms_data)
    with pytest.raises(ValueError, match="simulation options"):
        _est(_est_model(tmp_path, "options_.occbin.obc_method = 'news';\noptions_.occbin.obc_cubature = true;\n"), nkms_data)
    # simulation-only lines are allowed in a file that estimates (it may also simulate), with a warning
    with pytest.warns(UserWarning, match="obc_qmc_level, obc_cubature_regions: used by simulations only"):
        m = _est_model(tmp_path, "options_.occbin.obc_qmc_level = 5;\noptions_.occbin.obc_cubature_regions = 1;\n")
        e = OccbinEstimation(m, data={v: nkms_data[:, j] for j, v in enumerate(m.varobs)}, nobs=nkms_data.shape[0], first_obs=1,
                             occbin={"likelihood_inversion_filter": True})        # not _est, which silences warnings
    assert e.obc_method == "occbin"
    # settings of a filter that is not selected are errors
    for line in ("obc_enkf_members = 50", "obc_pf_particles = 50"):
        with pytest.raises(ValueError, match="not selected"):
            _est(_est_model(tmp_path, f"options_.occbin.{line};\n"), nkms_data)
    # the ensemble filter gets the cubature settings and the solver's limits
    e = _est(_est_model(tmp_path, "options_.occbin.obc_method = 'news';\noptions_.occbin.obc_filter = 'enkf';\noptions_.occbin.obc_cubature = true;\n"
                                  "options_.occbin.obc_qmc_level = 5;\noptions_.occbin.obc_check_ahead = 30;\n"
                                  "options_.occbin.obc_milp_time_limit = 1;\n"), nkms_data)
    assert e.enkf_news_options == dict(cubature=True, qmc_level=5, check_ahead=30) and e.obc_milp_time_limit == 1
