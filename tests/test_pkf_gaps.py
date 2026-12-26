"""The piecewise Kalman filter in periods without data, after a period whose regime search cycles (``pkf-cycle-two-states``, noted, not
corrected; ``filter.periodic_solution_state``; docs/DYNARE_BUGS.md), and what pydyn says about periodic solutions.

tests/data/pkf_gap/octave.npz: Dynare 7.2 under Octave 8.4 on the model of its test occbin/filter/NKM.mod (reference/occest_nkm.mod), simulated
data; only the policy rate is observed in period 76, nothing in periods 77-82.  a0, a1, lik: a copy of missing_observations_kalman_filter.m
that saves them; realtime, updated: oo_.occbin.smoother."""
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest

import pydyn
from pydyn import occbin_filter as of
from pydyn.occbin_estimation import OccbinEstimation

HERE = Path(__file__).resolve().parent
THETA = [100, 2, .5, .8, .8, .8, .005, .005, .002]
LAST, GAP = 75, slice(76, 82)            # 0-based: the last period with data before the gap; the gap


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    d = tmp_path_factory.mktemp("pkf_gap")
    shutil.copy(HERE.parent / "reference" / "occest_nkm.mod", d)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pydyn.Model(pydyn.run_preprocessor(d / "occest_nkm.mod"))


@pytest.fixture(scope="module")
def ref():
    return np.load(HERE / "data" / "pkf_gap" / "octave.npz")


@pytest.fixture(params=["compiled", "compiled exact", "numpy"])
def path(request, monkeypatch):
    monkeypatch.setenv("PYDYN_OCCBIN_KERNEL", str(int(request.param != "numpy")))
    monkeypatch.setenv("PYDYN_REGROUP", str(int(request.param == "compiled")))


LAST_UPDATE = {"filter.periodic_solution_state": "last_update"}


@pytest.fixture(autouse=True)
def not_said_yet(model):
    model.__dict__.pop("_pkf_cycle_said", None)


def said(w):
    return [str(x.message) for x in w if issubclass(x.category, pydyn.PeriodicSolutionWarning)]


def recorded(call):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = call()
    return out, said(w)


def estimation(model, data, **occbin):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return OccbinEstimation(model, data=data, nobs=len(data), first_obs=1, mode_compute=0, mh_replic=0, occbin=occbin)


def spells(regimes):
    return [r[0][1][-1] - 1 for r in regimes]


def without_shocks(res, t, periods):
    """The path of the filter's states from the filtered state of period t (0-based) if no shock arrives."""
    ob, r = res.occbin, res.context.r
    init = np.zeros(ob.n)
    init[r] = res.a0[:, t]
    sim = ob.simulate(np.zeros((1, ob.n_exo)), init=init, periods=periods, maxit=50)
    return (sim.piecewise[:periods, r] - ob.ys[r]).T, sim


def test_default_is_dynare(model, ref, path):
    res = estimation(model, ref["data"]).run_filter(THETA)
    assert np.allclose(res.lik, ref["lik"], rtol=0, atol=1e-8)
    assert np.allclose(res.a0, ref["a0"], rtol=0, atol=1e-10) and np.allclose(res.a1[:, :120], ref["a1"], rtol=0, atol=1e-10)
    assert spells(res.regimes) == ref["spell"].tolist()
    assert spells(res.regimes)[74:83] == [6, 7, 3, 5, 1, 3, 0, 1, 0]
    assert np.abs(res.a0[:, GAP] - without_shocks(res, LAST, 6)[0]).max() > .01      # not the path that the filter's own state implies


def test_last_update_gap(model, ref, path):
    res = estimation(model, ref["data"], **LAST_UPDATE).run_filter(THETA)
    assert spells(res.regimes)[74:83] == [6, 7, 3, 2, 1, 0, 0, 0, 0]
    mean, sim = without_shocks(res, LAST, 7)
    assert np.abs(res.a0[:, GAP] - mean[:, :6]).max() < 1e-12
    # the first period with data after the gap: its likelihood from the state before the gap, carried over the gap in one go
    ctx, P = res.context, res.P0[LAST]
    for rule in range(7):
        T, R, C = ctx.rule(ctx.ob.rules(sim_indicator(sim, rule), ctx.ob.tmax(sim_indicator(sim, rule)))[0]) if sim_indicator(sim, rule).any() \
            else (ctx.T0, ctx.R0, 0)
        P = T @ P @ T.T + R @ ctx.Q @ R.T
    v = (ref["data"][82] - ctx.ob.ys[[model.endo_names.index(x) for x in ("yg", "inom", "pi")]]) - ctx.Z @ mean[:, 6]
    F = ctx.Z @ P @ ctx.Z.T + ctx.H
    assert spells(res.regimes)[82] == 0
    assert np.isclose(res.lik[82], .5 * (np.linalg.slogdet(F)[1] + v @ np.linalg.solve(F, v) + 3 * np.log(2 * np.pi)), rtol=1e-9)


def sim_indicator(sim, shift):
    """Binding indicator from period 1 + shift on, of the regime found in period 1."""
    regime, start = sim.regime_history[0][0]
    ind = of.backward_map_regime(regime, start)[shift:]
    return np.append(ind, False)[:, None]


def test_warning_names_the_periods(model, ref, path):
    est = estimation(model, ref["data"])
    res, texts = recorded(lambda: est.run_filter(THETA))
    periods = res.periodic_periods.tolist()
    assert periods[0] == 76 and len(texts) == 1
    assert f"in period(s) {of.period_names(periods)} (counted from the first observation)" in texts[0]
    for part in ("No regime there agrees with the data", "many log points", "first case", "filter.periodic_solution = false",
                 "Pfeiffer and Ratto 2021", "obc_filter='particle'", "'last_update'"):
        assert part in texts[0], part
    assert recorded(lambda: est.run_filter(THETA))[1] == []                       # once per model
    model.__dict__.pop("_pkf_cycle_said")
    res2, texts = recorded(lambda: estimation(model, ref["data"], **LAST_UPDATE).run_filter(THETA))
    assert len(res2.periodic_periods) and len(texts) == 1 and "You chose" in texts[0]


def test_period_names():
    assert of.period_names([3, 5]) == "3, 5"
    assert of.period_names(list(range(1, 15))) == "1, 2, 3, 4, 5, 6, 7, 8, 9, 10 and 4 more"
    from pydyn.dates import Date
    assert of.period_names([1, 6], Date.parse("2009Q1")) == "2009Q1, 2010Q2"


def test_without_a_cycle(model, ref, path):
    res, texts = recorded(lambda: estimation(model, ref["data"][:75]).run_filter(THETA))
    assert res.periodic_periods.size == 0 and texts == []


def test_replicate_keeps_dynare_and_says_nothing(model, ref, path, monkeypatch):
    monkeypatch.setattr(model, "_replicate_dynare_bugs", True, raising=False)
    res, texts = recorded(lambda: estimation(model, ref["data"]).run_filter(THETA))
    assert np.isclose(res.LIK, ref["lik"].sum(), rtol=0, atol=1e-7) and res.periodic_periods.size and texts == []
    with pytest.raises(ValueError, match="replicate_dynare_bugs"):
        estimation(model, ref["data"], **LAST_UPDATE)


def test_unknown_state_option(model, ref):
    with pytest.raises(ValueError, match="'dynare' or 'last_update'"):
        estimation(model, ref["data"], **{"filter.periodic_solution_state": "latest"})


@pytest.mark.parametrize("cycles", [True, False])
def test_estimation_report(model, ref, cycles):
    est = estimation(model, ref["data"] if cycles else ref["data"][:75])
    _, texts = recorded(lambda: est.mode(x0=np.array(THETA, float), mode_compute=0, compute_hessian=False))
    report = est.periodic_report
    assert report["evaluated"] > 100
    if not cycles:            # one vector on the way had a cycle, the mode has none
        assert report["cycled"] == 1 and report["mode_periods"].size == 0 and len(texts) == 2
        assert f"at 1 of {report['evaluated']} evaluated parameter vectors. The mode itself has none." in texts[1]
        recorded(lambda: est._report_periodic("chains", 10, 0, THETA))
        assert recorded(lambda: est._report_periodic("chains", 10, 0, THETA))[1] == []        # no cycle: nothing
        return
    assert report["cycled"] >= 1 and report["mode_periods"][0] == 76
    assert len(texts) == 2 and "first case" in texts[0]
    assert f"mode search: the regime search cycled (a periodic solution) at {report['cycled']} of {report['evaluated']}" in texts[1]
    assert "The mode itself has one, in period(s) 76" in texts[1]


def test_same_bits_without_a_cycle(model, ref, path, monkeypatch):
    data = ref["data"][:75].copy()                      # no search cycles before period 76
    data[40:43] = np.nan
    data[50:55, [0, 2]] = np.nan
    out = []
    for options in ({}, LAST_UPDATE):
        out.append(estimation(model, data, **options).run_filter(THETA))
    a, b = out
    assert a.regimes == b.regimes and all(np.array_equal(getattr(a, k), getattr(b, k)) for k in ("lik", "a0", "a1", "P0", "P1", "v", "TT"))


def test_periodic_solution_off_rejects(model, ref):
    """With filter.periodic_solution = false a parameter vector whose search cycles is rejected (330)."""
    with pytest.raises(Exception, match="failed in period 76"):
        estimation(model, ref["data"], **{"filter.periodic_solution": False}).run_filter(THETA)


def test_smoother(model, ref, monkeypatch):
    order = [ref["names"].tolist().index(v) for v in model.endo_names]
    sm = estimation(model, ref["data"]).smoother(THETA)
    assert np.allclose(sm.updated + sm.ys, ref["updated"][:, order], rtol=0, atol=1e-9)
    assert spells(sm.realtime_regime_history)[:120] == ref["realtime"][:120].tolist()
    model.__dict__.pop("_pkf_cycle_said", None)
    sm, texts = recorded(lambda: estimation(model, ref["data"], **LAST_UPDATE).smoother(THETA))
    assert sm.periodic_periods[0] == 76 and len(texts) == 1
    assert spells(sm.realtime_regime_history)[74:83] == [6, 7, 3, 2, 1, 0, 0, 0, 0]


def test_dynare_run_reports_the_mode_search_and_the_chains(ref, tmp_path):
    """pydyn.dynare(): the first case, then the counts of the mode search and of the chains, with the dates of the data."""
    rows = ["dates,yg,inom,pi"] + [f"{2000 + i // 4}Q{i % 4 + 1}," + ",".join("NaN" if np.isnan(v) else repr(float(v)) for v in r)
                                   for i, r in enumerate(ref["data"])]
    (tmp_path / "dataobsfile.csv").write_text("\n".join(rows) + "\n")
    text = (HERE.parent / "reference" / "occest_nkm.mod").read_text()
    old = "datafile=dataobsfile, mode_compute=0, nobs=120, first_obs=1, mh_replic=0,"
    assert old in text
    (tmp_path / "t.mod").write_text(text.replace(old, "datafile='dataobsfile.csv', mode_compute=4, mh_replic=20, mh_nblocks=1, "
                                                 "mcmc_jumping_covariance=prior_variance, mh_jscale=0.02,"))
    _, texts = recorded(lambda: pydyn.dynare(tmp_path / "t.mod"))
    assert len(texts) == 3, texts
    assert "in period(s) 2018Q4" in texts[0]
    for text, what in zip(texts[1:], ("mode search", "chains")):
        assert f"{what}: the regime search cycled" in text and "evaluated parameter vectors. The mode itself has one, in period(s) 2018Q4" in text


PPF = {"filter.particle.status": True, "filter.particle.number_of_particles": 100}


def test_particle_filter_warns_once(model, ref, path):
    model.__dict__.pop("_ppf_cycle_said", None)
    est = estimation(model, ref["data"], **PPF)
    res, texts = recorded(lambda: est.run_filter(THETA))
    assert len(texts) == 1 and texts[0].startswith("Dynare's OccBin particle filter (ppf)")
    assert 76 in res.periodic_periods.tolist() and f"in period(s) {of.period_names(res.periodic_periods)}" in texts[0]
    again, texts = recorded(lambda: est.run_filter(THETA))
    assert texts == [] and again.LIK == res.LIK
    model.__dict__.pop("_ppf_cycle_said")


def test_particle_updates_that_cycle_are_counted(model, ref, path, monkeypatch):
    """The periods of the particle updates, apart from those of the filter's own pass (here silenced)."""
    real = of._pkf_forward

    def no_pkf_periods(*a, **k):
        res = real(*a, **k)
        res.periodic_periods = np.zeros(0, int)
        return res
    monkeypatch.setattr(of, "_pkf_forward", no_pkf_periods)
    model.__dict__.pop("_ppf_cycle_said", None)
    res, texts = recorded(lambda: estimation(model, ref["data"], **PPF).run_filter(THETA))
    assert len(res.periodic_periods) and len(texts) == 1
    PARTICLE_PERIODS.setdefault("first", res.periodic_periods.tolist())
    assert res.periodic_periods.tolist() == PARTICLE_PERIODS["first"]            # compiled and numpy count the same periods
    model.__dict__.pop("_ppf_cycle_said")


PARTICLE_PERIODS = {}


def test_undated_data_are_numbered():
    from pydyn.dates import Date
    assert of.data_date(Date.parse("1Y") + 3) is None and of.data_date(None) is None
    assert of.data_date(Date.parse("2009Q1")) == Date.parse("2009Q1")


def dated_model(ref, folder, command, dates=True):
    """occest_nkm with a data file (dated or not) and ``command`` in place of its estimation statement."""
    head = ["dates"] if dates else []
    rows = [",".join(head + ["yg", "inom", "pi"])]
    for i, r in enumerate(ref["data"]):
        rows.append(",".join(([f"{2000 + i // 4}Q{i % 4 + 1}"] if dates else [])
                             + ["NaN" if np.isnan(v) else repr(float(v)) for v in r]))
    (folder / "dataobsfile.csv").write_text("\n".join(rows) + "\n")
    text = (HERE.parent / "reference" / "occest_nkm.mod").read_text()
    a = text.index("estimation(datafile")
    (folder / "t.mod").write_text(text[:a] + command + "\n" + text[text.index("\n", a) + 1:])
    return folder / "t.mod"


@pytest.mark.parametrize("command,dates", [
    ("calib_smoother(datafile='dataobsfile.csv');", True),
    ("calib_smoother(datafile='dataobsfile.csv');", False),
    ("estimation(datafile='dataobsfile.csv', mode_compute=0, mh_replic=0, smoother, nograph, plot_priors=0);", True),
    ("estimation(datafile='dataobsfile.csv', mode_compute=0, mh_replic=0, nograph, plot_priors=0);", True)])
def test_dynare_run_at_a_given_vector(ref, tmp_path, command, dates):
    """The warning speaks of this result, and names the periods by the data's dates where they have them."""
    _, texts = recorded(lambda: pydyn.dynare(dated_model(ref, tmp_path, command, dates)))
    assert len(texts) == 1, texts
    assert "This is the result at the given parameter vector" in texts[0] and "first case" not in texts[0]
    assert ("in period(s) 20" in texts[0] and "Q" in texts[0].split("period(s)")[1][:12]) == dates
    assert ("(counted from the first observation)" in texts[0]) == (not dates)
