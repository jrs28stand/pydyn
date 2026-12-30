# This file is part of pydyn. GPL-3.0-or-later (see LICENSE).
"""Dynare's OccBin particle filter (pydyn/occbin_ppf.py) and occbin.posterior_importance_sampling against Dynare 7.2 under Octave 8.4.

data/occbin_ppf: small models (m1: asset price with a lower bound, no measurement error; the others: a New Keynesian model with a lower bound and
measurement error, m4 with missing data, m5 with two constraints, m7 with a bound that is never reached).  octave.json / octave.npz hold, for every
setting of the filter, the posterior kernel or Dynare's error, and period by period -2 log likelihood and whether the PKF's distribution was kept."""
import json
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest
from scipy.io import loadmat

import pydyn
from pydyn.estimation import EstimationError
from pydyn import occbin_ppf as pf
from pydyn import reflapack as rl
from pydyn.occbin_estimation import OccbinEstimation

DATA = Path(__file__).parent / "data" / "occbin_ppf"
REF = json.loads((DATA / "octave.json").read_text())
NUM = np.load(DATA / "octave.npz")
#: lines of the .mod files that the low-level class does not read
LINES = {"m1": {"likelihood.max_number_of_iterations": 30, "likelihood.periodic_solution": True, "likelihood.check_ahead_periods": 60,
                "likelihood.max_check_ahead_periods": 60, "likelihood.first_period_occbin_update": 1}}
FP = "filter.particle."


@pytest.fixture(scope="module")
def models(tmp_path_factory):
    d, kept = tmp_path_factory.mktemp("ppf"), {}

    def get(case):
        if case not in kept:
            shutil.copy(DATA / f"{case}.mod", d)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m = pydyn.Model(pydyn.run_preprocessor(d / f"{case}.mod"))
            nobs = int(np.ravel(m.options["estimation"]["nobs"])[0])
            f = loadmat(DATA / {"m1": "datafile.mat", "m4": "nkmiss.mat"}.get(case, "nkdat.mat"))
            kept[case] = m, {v: np.asarray(f[v], float).ravel()[:nobs] for v in m.varobs}
        return kept[case]
    return get


@pytest.fixture(params=[True, False], ids=["octave", "default"])
def exact(request):
    with rl.octave_exact(request.param):
        yield request.param


def estimation(models, case, replicate=False, **options):
    """``replicate``: Dynare's behaviour (replicate_dynare_bugs), which every comparison with Octave needs."""
    m, data = models(case)
    m._replicate_dynare_bugs = replicate
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return OccbinEstimation(m, data, occbin={**LINES.get(case, {}), FP + "number_of_particles": REF[case]["particles"], **options})


def run(models, case, replicate=False, **options):
    """``(PKFResult, the ppf bugs warned about)`` at the case's point."""
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        m, _ = models(case)
        m.__dict__.pop("_dynare_bug_seen", None)
        m._dynare_bug_seen = set()
        r = estimation(models, case, replicate, **options)
        warnings.simplefilter("always")
        out = r.run_filter(point(case))
    return out, {str(w.message).split("#dynare-bug-")[1].rstrip(".") for w in seen
                 if issubclass(w.category, pydyn.DynareBugWarning) and "ppf-" in str(w.message)}


def point(case):
    return np.array(REF[case]["xparam1"])


def octave_signs(case):
    """The singular vectors with the signs they had in the Octave run (rounding decides them)."""
    sets = {int(k.rsplit("_", 1)[1]): (NUM[k], NUM[k.replace("_s_", "_u_")]) for k in NUM.files if k.startswith(case + "_s_")}
    if not sets:
        return None

    def signs(U, s):
        k = int(np.sum(s > 1e-13 * max(s[0], 1e-300)))
        S, V = sets.get(k, (np.zeros((0, k)), None))
        off = np.max(np.abs(S - s[:k]) / max(s[0], 1e-300), axis=1) if len(S) else np.zeros(0)
        for j in np.argsort(off):
            c = np.sum(U[:, :k] * V[j], axis=0)
            if off[j] > 1e-6:
                break
            if np.all(np.abs(np.abs(c[s[:k] > 1e-10]) - 1) < 1e-4):
                U = U.copy()
                U[:, :k] *= np.sign(c)
                break
        return U
    return signs


RUNS = [(c, r["name"]) for c in REF for r in REF[c]["runs"] if not (c == "m2" and r["name"].startswith("gauss"))]


@pytest.mark.parametrize("case,name", RUNS, ids=[f"{c}-{n}" for c, n in RUNS])
def test_against_octave(models, exact, monkeypatch, case, name):
    run = next(r for r in REF[case]["runs"] if r["name"] == name)
    if case == "m1" and name.startswith("gauss") and not exact:
        pytest.skip("signs of singular vectors not recorded for this run (see test_against_octave[m3-gauss])")
    monkeypatch.setattr(pf, "SIGNS", octave_signs(case))
    est = estimation(models, case, True, **run["options"])
    if run["error"]:
        if name == "enkf":
            with pytest.raises(pf.ParticleFilterError):
                est.log_posterior(point(case))
        else:                               # where Dynare stops pydyn goes on (noted bugs ppf-*)
            assert np.isfinite(est.log_posterior(point(case)))
        return
    lp = est.log_posterior(point(case))
    if run["minus_inf"]:
        assert lp == -np.inf
        return
    assert lp == pytest.approx(run["fval"], abs=1e-10)
    if run["periods"]:
        res, key = est.last_result, f"{case}_{name}"
        assert len(res.particles) == run["periods"]
        np.testing.assert_allclose([2 * p["ppf"] for p in res.particles], NUM[key + "_liky"], rtol=1e-10, atol=1e-10)
        np.testing.assert_array_equal([p["use_pkf"] for p in res.particles], NUM[key + "_pkf"] == 1)
        np.testing.assert_allclose(res.states.Mean.ravel(order="F"), NUM[key + "_mean"], atol=1e-10)


@pytest.mark.parametrize("case,options", [
    ("m2", {}), ("m2", {FP + "state_importance_sampling.pkf_init": False}), ("m4", {}),
    ("m1", {FP + "state_importance_sampling.slice_override_iteration": 3}), ("m3", {"likelihood.max_number_of_iterations": 1}),
    ("m5", {}), ("m3", {"likelihood.first_period_occbin_update": 5}), ("m7", {})])
@pytest.mark.parametrize("replicate", [False, True], ids=["corrected", "dynare"])
def test_kernel_is_the_python_code(models, monkeypatch, case, options, replicate):
    """The compiled update of the particles and slice sampler against numpy's (default mode)."""
    from pydyn import occbin_kernel as ok
    est = estimation(models, case, replicate, **{FP + "status": True}, **options)
    r1 = est.run_filter(point(case))

    def none(*a):
        raise ok.GiveUp
    monkeypatch.setattr(ok.Particles, "shared", none)
    r2 = est.run_filter(point(case))
    np.testing.assert_allclose([p["ppf"] for p in r1.particles], [p["ppf"] for p in r2.particles], rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("replicate", [False, True], ids=["corrected", "dynare"])
@pytest.mark.parametrize("first", [1, 5, 12])
def test_kalman_filter_when_the_bound_is_not_reached(models, replicate, first):
    """From every start period.  Octave (Dynare 7.2 with ``StateVector=[];`` before the loop, so that a late start runs) gives the Kalman
    filter's value too."""
    o = {"likelihood.first_period_occbin_update": first}
    a = estimation(models, "m7", replicate, **o).run_filter(point("m7")).LIK
    r = estimation(models, "m7", replicate, **o, **{FP + "status": True}).run_filter(point("m7"))
    assert r.LIK == pytest.approx(a, abs=1e-10) and r.use_pkf[first - 1:].all() and len(r.particles) == 40 - first + 1
    x = point("m3")                     # the point of the Octave run
    est = estimation(models, "m7", replicate, **o, **{FP + "status": True})
    assert est.log_posterior(x) == pytest.approx(34.1517882382, abs=1e-9)


#: minus the log posterior of m3 with 127 particles: Octave 8.4, Dynare 7.2 with the one line ``StateVector=[];`` before the loop of
#: missing_observations_kalman_filter.m (without it Dynare stops for a start after period 1)
LATE = {1: -27.3949553953, 2: -27.2801695624, 5: -27.3660969703, 12: -27.3305917073}


@pytest.mark.parametrize("first", LATE)
def test_late_start_is_dynare_with_its_state_initialised(models, exact, first):
    o = {FP + "status": True, FP + "number_of_particles": 127, "likelihood.first_period_occbin_update": first}
    est = estimation(models, "m3", True, **o)
    assert est.log_posterior(point("m3")) == pytest.approx(-LATE[first], abs=1e-9)
    assert [p["period"] for p in est.last_result.particles][0] == first


def test_early_rejection(models):
    """likelihood_base_value: the bound stops the filter, and a value that is not rejected is the full one."""
    est = estimation(models, "m2", **{FP + "status": True})
    th = point("m2")
    full = est.log_posterior(th)
    assert est.rejection_log_posterior(th, full - 50) == pytest.approx(full, abs=1e-9)
    assert est.rejection_log_posterior(th, full + 1e3) < full + 1e3 and est.last_result.rejected_at < 24


# ------------------------------------------------------------------------------------------ the corrected versions
def test_corrected_state_draws_reach_the_kalman_filter(models):
    """ppf-updated-state-is-a-mean: with the particles always kept and no bound, Dynare's particles lose all variance."""
    keep = {FP + "status": True, FP + "use_pkf_updated_state_threshold": 2, FP + "number_of_particles": 2047}
    kalman, _ = run(models, "m7")
    wrong, said = run(models, "m7", True, **keep)
    right, said2 = run(models, "m7", **keep)
    assert said == said2 == {"ppf-updated-state-is-a-mean"}
    tr = np.trace(kalman.P0[-1])
    assert np.trace(np.cov(wrong.states.Draws)) < 1e-6 * tr and abs(wrong.LIK - kalman.LIK) > 0.3
    assert np.trace(np.cov(right.states.Draws)) == pytest.approx(tr, rel=0.1) and abs(right.LIK - kalman.LIK) < 0.25


def test_corrected_harmonic_mean(models):
    o = {FP + "status": True, FP + "state_importance_sampling.logpost_crit_threshold": 1e9}
    truth = run(models, "m1", **o, **{FP + "number_of_particles": 4001})[0].particles[0]["ppf"]
    s = {**o, FP + "number_of_particles": 511, FP + "state_importance_sampling.slice_override_iteration": 3}
    wrong, said = run(models, "m1", True, **s)
    right, said2 = run(models, "m1", **s)
    wrong, right = wrong.particles[0], right.particles[0]
    assert "ppf-harmonic-mean-jacobian" in said & said2
    assert wrong["harmonic_mean"] and abs(wrong["ppf"] - truth) > 8 and abs(right["ppf"] - truth) < 1.5


def test_redrawn_particles_are_reweighted(models):
    o = {FP + "status": True, "likelihood.max_number_of_iterations": 1}
    a, said = run(models, "m3", **o)
    b, said2 = run(models, "m3", True, **o)
    assert "ppf-redraw-keeps-weights" in said & said2 and a.LIK != b.LIK and np.isfinite(a.LIK)


@pytest.mark.parametrize("replicate", [False, True], ids=["corrected", "dynare"])
def test_where_dynare_stops_pydyn_goes_on(models, replicate):
    """Noted bugs ppf-two-constraints-stop and (with no-state-uncertainty and first-period-update, below) the diagnostics stop: both
    modes run."""
    on = {FP + "status": True}
    two = {**on, FP + "number_of_particles": 200}
    a = run(models, "m5", replicate, **two)[0].LIK
    b = run(models, "m5", replicate, **two, **{FP + "state_importance_sampling.pkf_init": False})[0].LIK
    assert abs(a - b) < 0.3


def test_diagnostics_do_not_keep_the_particles_on(models):
    """ppf-diagnostics-never-stop: Dynare keeps the particles on (and stops later: m1); the default switches them off as without
    diagnostics."""
    on = {FP + "status": True}
    plain = run(models, "m1", **on)[0]
    for name in ("diagnostics.status", "empirical_data_density.status"):
        r, said = run(models, "m1", **on, **{FP + name: True})
        assert "ppf-diagnostics-never-stop" in said
        # the particles stop in the same period (the values differ by the random numbers that the diagnostics use)
        assert len(r.particles) == len(plain.particles) and [p["use_pkf"] for p in r.particles] == [p["use_pkf"] for p in plain.particles]
        d, said = run(models, "m1", True, **on, **{FP + name: True})        # Dynare stops in period 3: the same numbers
        assert "ppf-diagnostics-never-stop" in said and d.LIK == pytest.approx(r.LIK, abs=1e-10)


def test_no_state_uncertainty(models, monkeypatch):
    """A state known exactly from the start (no initial uncertainty): Dynare asks for quasi-random numbers of dimension 0."""
    original, seen = pf._Period.filter, []

    def zero(self, S0):
        if S0 is None:
            self.P = np.zeros_like(self.P)
            seen.append(self.t)
        return original(self, S0)
    monkeypatch.setattr(pf._Period, "filter", zero)
    assert np.isfinite(run(models, "m1", **{FP + "status": True})[0].LIK) and seen == [1]


# ------------------------------------------------------------------------------------------ options and messages
def test_conflicts_are_said(models):
    m, data = models("m2")
    with pytest.raises(EstimationError, match="exclude each other"):
        OccbinEstimation(m, data, occbin={FP + "status": True}, obc_filter="particle", obc_method="news")
    with pytest.warns(UserWarning, match="throws them away"):
        OccbinEstimation(m, data, occbin={FP + "status": True, FP + "diagnostics.status": True})
    with pytest.raises(pf.ParticleFilterError, match="obc_filter = 'enkf'"):
        estimation(models, "m2", **{FP + "status": True, FP + "ensemble_kalman_filter": True}).run_filter(point("m2"))


def dynare(tmp_path, text, name="t", **kw):
    for f in ("nkdat.mat", "m6mode.mat"):
        shutil.copy(DATA / f, tmp_path)
    (tmp_path / f"{name}.mod").write_text(text)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        r = pydyn.dynare(tmp_path / f"{name}.mod", **kw)
    return r, [str(w.message) for w in seen]


def test_occbin_setup_copies_the_particle_options(tmp_path):
    """ppf-setup-not-copied: Dynare's occbin.setup does not copy them (Octave: status 0, 127 particles after the statement)."""
    head, tail = (DATA / "m2.mod").read_text().rsplit("estimation(", 1)
    setup = "occbin_setup(particle_filtering, filter_particle_number_of_particles=25);\n"
    ask = "lp = cli.evaluate.posterior_kernel(xx);\n"
    xx = "xx = [" + ";".join(repr(v) for v in REF["m2"]["xparam1"]) + "];\n"
    get = lambda r: float(np.ravel(r.workspace["lp"])[0]) if hasattr(r, "workspace") else float(np.ravel(r.I.base.vars["lp"])[0])   # noqa: E731
    pkf, ppf = (x["fval"] for x in REF["m2"]["runs"][:2])
    lines = "options_.occbin.filter.particle.number_of_particles=25;\noptions_.occbin.filter.particle.status=true;\n"
    r, said = dynare(tmp_path, head + setup + "estimation(" + tail + xx + ask, replicate_dynare_bugs=True)
    assert get(r) == pytest.approx(pkf, abs=1e-9) and any("does not copy it" in s for s in said)
    assert any("#dynare-bug-ppf-setup-not-copied" in s and "REPRODUCING" in s for s in said)
    r, _ = dynare(tmp_path, head + "estimation(" + tail + xx + lines + ask, replicate_dynare_bugs=True)
    assert get(r) == pytest.approx(ppf, abs=1e-9)
    r, said = dynare(tmp_path, head + setup + "estimation(" + tail + xx + ask)
    corrected = get(r)
    assert not any("does not copy it" in s for s in said) and sum("#dynare-bug-ppf-setup-not-copied" in s for s in said) == 1
    r, said = dynare(tmp_path, head + "estimation(" + tail + xx + lines + ask)
    assert get(r) == pytest.approx(corrected, abs=1e-9) and not any("ppf-setup-not-copied" in s for s in said)


def test_figures(models, tmp_path):
    """The QQ plots that Dynare draws under Octave: the plotted numbers, and the files."""
    est = estimation(models, "m8", True, **{FP + "status": True, FP + "diagnostics.status": True, FP + "diagnostics.nograph": False,
                                      FP + "diagnostics.graph_periods": [3, 16, 20]})
    est.run_filter(point("m8"))
    assert sorted(est.ppf_figures) == [(k, t) for k in ("predictive", "state") for t in (3, 16, 20)]
    for (kind, t), d in est.ppf_figures.items():
        np.testing.assert_allclose(np.vstack([d["x"], d["y"]]), NUM[f"fig_{kind}_{t}"], rtol=1e-9, atol=1e-12)
        if kind == "predictive":
            np.testing.assert_allclose(d["data"], NUM[f"fig_data_{t}"], rtol=1e-9)
    pytest.importorskip("matplotlib")
    P = "options_.occbin.filter.particle."
    text = (DATA / "m2.mod").read_text().replace("estimation(", f"options_.TeX=true;\n{P}number_of_particles=15;\n{P}status=true;\n{P}diagnostics.status=true;\n"
                                                 f"{P}diagnostics.nograph=false;\n{P}diagnostics.graph_periods=16;\nestimation(").replace(", nograph", "")
    dynare(tmp_path, text, nograph=False)
    out = tmp_path / "t" / "occbin_ppf_graphs"
    assert {f.name for f in out.glob("*.eps")} == {"t_QQ_plot_state_density_t16.eps", "t_QQ_plot_predictive_density_t16.eps"}
    assert "t_QQ_plot_predictive_density_t16}" in (tmp_path / "t" / "latex" / "t_QQ_plot_predictive_density16.tex").read_text()


# ------------------------------------------------------------------------------------------ posterior importance sampling
def test_posterior_importance_sampling(tmp_path, exact, capsys):
    """25 draws weighted with the piecewise Kalman filter, 25 and then all 60 with the particle filter; Dynare's files, oo_ and table."""
    ref = np.load(DATA / "importance.npz")
    r, _ = dynare(tmp_path, (DATA / "m6.mod").read_text(), "m6", octave_exact=exact,
                  replicate_dynare_bugs=True)                               # Dynare's densities (kernel-density-grid-shift)
    f = loadmat(tmp_path / "m6" / "metropolis" / "m6_occbin_importance_sampling.mat", squeeze_me=True)
    for k in ("params0", "lpost", "lpk", "weights", "resampled_params", "ESS"):
        np.testing.assert_allclose(f[k], ref["all_" + k], rtol=1e-9, err_msg=k)
    f = loadmat(tmp_path / "m6" / "Output" / "m6_mhocc_mode.mat", squeeze_me=True)
    for k in ("fval", "xparam1", "hh"):
        np.testing.assert_allclose(f[k], ref["all_" + k], rtol=1e-7, err_msg=k)
    occ = r.oo_["occbin"]
    for k in ("posterior_mean", "posterior_std", "posterior_median"):
        assert float(occ[k]["parameters"]["phipi"]) == pytest.approx(float(ref[f"all_{k}_phipi"]), rel=1e-9)
    np.testing.assert_allclose(np.asarray(occ["posterior_density"]["shocks_std"]["eg"]), ref["density"], rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(np.ravel(occ["posterior_deciles"]["parameters"]["kappa"]), ref["deciles"], rtol=1e-12)
    assert float(r.oo_["posterior_mean"]["parameters"]["phipi"]) == pytest.approx(float(ref["base_mean"]), rel=1e-12)
    assert float(r.rng.rand()) == float(ref["nxt"])                     # the same random numbers were used
    out = capsys.readouterr().out
    assert "The effective sample size (ESS) is 50.43 for 60 draws" in out
    assert "phipi     ppf             1.600       1.4276      1.3668      1.4896     norm       0.2000" in out


def test_importance_sampling_messages(tmp_path):
    with pytest.raises(pydyn.ResultsError, match="invalid filter name"):
        dynare(tmp_path, (DATA / "m6.mod").read_text().replace("filter='pkf'", "filter='kf'"), "m6")


def test_mat73_reads_what_matlab_wrote_for_chains():
    """Chunked arrays (shuffle and deflate), structs and empty arrays of v7.3 files: Dynare's own chain files, read by Octave alike."""
    from pydyn.mat73 import read_mat73
    d = Path("/home/claude/dl/src72/tests/occbin/ppf/swpkfest/metropolis")
    if not d.is_dir():
        pytest.skip("Dynare's test files are not here")
    x = read_mat73(d / "swpkfest_mh1_blck3.mat")["x2"]
    r = read_mat73(d / "swpkfest_mh_history_2.mat", structs=True)["record"]
    assert x.shape == (300, 31) and r["KeepedDraws"]["FirstLine"] == 151
    np.testing.assert_allclose(x[-1], r["LastParameters"][2], rtol=0)
    b = d.parents[1] / "bf_ppf" / "metropolis" / "bf_ppf_mh_history_0.mat"
    assert read_mat73(b, structs=True)["record"]["ProposalCovariance"].size == 0


@pytest.mark.parametrize("pkf_init", [True, False])
def test_the_kalman_distribution_is_kept_when_the_bound_is_out_of_reach(models, pkf_init):
    """The agreement with the piecewise Kalman filter is tested on the particles' means, before states are drawn (found by JDyn)."""
    r = estimation(models, "m7", **{FP + "status": True, FP + "state_importance_sampling.pkf_init": pkf_init}).run_filter(point("m7"))
    assert np.all(r.use_pkf)
