"""posterior_sampling_method='dime_mcmc' (pydyn.dime) against Dynare 7.2 under Octave 8.4 (tests/data/dime).

d1 has uniform and normal priors, so the whole run is Dynare's from the seed.  d2 has beta, gamma and inverse gamma priors,
whose draws Octave does not seed: they are replayed from the recording rec.txt (docs/REPLAY.md)."""
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest
from scipy.io import loadmat

import pydyn
from pydyn import dime, replay
from pydyn.estimation import Estimation
from pydyn.samplers import SamplerError, sampler_options

DATA = Path(__file__).resolve().parent / "data" / "dime"
pytestmark = pytest.mark.filterwarnings("ignore")


def setup(tmp_path, name, edit=None):
    for f in (DATA / name).iterdir():
        if f.suffix in (".csv", ".mod", ".txt"):
            shutil.copy(f, tmp_path)
    p = tmp_path / f"{name}.mod"
    if edit:
        text = p.read_text()
        for a, b in edit:
            assert a in text
            text = text.replace(a, b)
        p.write_text(text)
    return p


def run(path, **kw):
    kw.setdefault("octave_exact", True)
    kw.setdefault("replicate_dynare_bugs", True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pydyn.dynare(str(path), **kw)


def reached(path, rep, **kw):
    """The run's results and the ids of the Dynare bugs it warned about."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        r = pydyn.dynare(str(path), replicate_dynare_bugs=rep, **kw)
    ws = [str(x.message) for x in w if issubclass(x.category, pydyn.DynareBugWarning)]
    ids = [m.split("#dynare-bug-")[1].rstrip(".") for m in ws]
    assert len(ids) == len(set(ids)) and all(("REPRODUCING" in m) == rep for m in ws)
    return r, set(ids)


DIME_BUGS = {"dime-tune-one-more", "dime-initial-log-posterior", "dime-posterior-mean-divisor", "dime-logpost-index",
             "dime-missing-jacobian"}


def chains(path):
    return loadmat(path, squeeze_me=True)


def test_run_matches_dynare(tmp_path):
    r = run(setup(tmp_path, "d1"))
    a, b = chains(DATA / "d1" / "chains.mat"), chains(tmp_path / "d1" / "dime" / "chains.mat")
    np.testing.assert_array_equal(b["chains"], a["chains"])
    np.testing.assert_array_equal(b["lprobs"], a["lprobs"])
    o = loadmat(DATA / "d1" / "octave.mat", squeeze_me=True, struct_as_record=False)["oo_"]
    np.testing.assert_array_equal(r.oo_["lprob"], o.lprob)
    np.testing.assert_array_equal(np.ravel(r.oo_["posterior"]["metropolis"]["mean"]), o.posterior.metropolis.mean)
    # the wrong divisor touches that field only: oo_.posterior_mean and the smoother and forecast at it are right in Dynare too
    means = a["chains"][-31:].mean(axis=(0, 1))
    k = np.argmin(np.abs(means - o.posterior_mean.parameters.kappa))
    np.testing.assert_allclose(o.posterior_mean.parameters.kappa, means[k], rtol=1e-12)
    np.testing.assert_allclose(o.posterior.metropolis.mean, means * 248 / 3, rtol=1e-12)
    for field in ("posterior_mean", "posterior_median", "posterior_variance", "posterior_mode"):
        got, want = r.oo_[field], getattr(o, field)
        np.testing.assert_allclose(float(got["parameters"]["kappa"]), want.parameters.kappa, rtol=1e-13)
    np.testing.assert_allclose(np.ravel(r.oo_["SmoothedVariables"]["y"]), o.SmoothedVariables.y, rtol=1e-12)
    np.testing.assert_allclose(np.ravel(r.oo_["forecast"]["Mean"]["pi"]), o.forecast.Mean.pi, rtol=1e-12)
    np.testing.assert_allclose(np.ravel(r.oo_["PosteriorIRF"]["dsge"]["Mean"]["y_e"]), o.PosteriorIRF.dsge.Mean.y_e, rtol=1e-12)
    assert (tmp_path / "d1" / "Output" / "d1_mh_mode.mat").exists()
    assert "ModifiedHarmonicMean" not in (r.oo_.get("MarginalDensity") or {})
    assert int(r.options_["prior_trunc"]) == 0 and int(r.options_["mh_replic"]) == 0


def test_priors_replayed_from_a_recording(tmp_path):
    mod = setup(tmp_path, "d2")
    with replay.using(str(tmp_path / "rec.txt")):
        run(mod)
    a, b = chains(DATA / "d2" / "chains.mat"), chains(tmp_path / "d2" / "dime" / "chains.mat")
    np.testing.assert_array_equal(b["chains"], a["chains"])
    np.testing.assert_array_equal(b["lprobs"], a["lprobs"])


def test_corrected_behaviour(tmp_path):
    """The default: starts from the log posterior, keeps tune iterations, divides by the number of draws and gives each
    subsampled draw its own log posterior."""
    r, ids = reached(setup(tmp_path, "d1"), False, octave_exact=True)
    assert ids >= DIME_BUGS
    c = chains(tmp_path / "d1" / "dime" / "chains.mat")
    p = chains(tmp_path / "d1" / "dime" / "particles-1-60.mat")
    kept = c["chains"][-30:].reshape(-1, 3, order="F")
    np.testing.assert_allclose(np.ravel(r.oo_["posterior"]["metropolis"]["mean"]), kept.mean(axis=0), rtol=1e-12)
    np.testing.assert_allclose(np.asarray(r.oo_["posterior"]["metropolis"]["Variance"]),
                               np.cov(kept, rowvar=False, ddof=0), rtol=1e-10)
    assert r.oo_["lprob"].shape == (30, 8)
    unmoved = c["lprobs"][0] == p["loglikelihood"] + p["tlogpostkernel"]
    assert unmoved.any() and not (c["lprobs"][0] == p["loglikelihood"]).any()


def test_both_modes_warn(tmp_path):
    _, ids = reached(setup(tmp_path, "d1"), True, octave_exact=True)
    assert ids >= DIME_BUGS


@pytest.mark.parametrize("rep", [False, True])
def test_logpost_of_the_subsampled_draws(tmp_path, monkeypatch, rep):
    from pydyn.results_est import EstimationMixin
    seen, real = [], EstimationMixin._dime_subsample

    def spy(self, mc, B):
        draws = real(self, mc, B)
        seen.append((mc.dime, draws, self._subsample_logpost))
        return draws

    monkeypatch.setattr(EstimationMixin, "_dime_subsample", spy)
    run(setup(tmp_path, "d1"), replicate_dynare_bugs=rep)
    res, draws, lp = seen[0]
    kept, own = res.kept(), res.lprobs[res.first:].ravel(order="F")
    idx = [int(np.flatnonzero((kept == d).all(axis=1) & (own == v))[0]) if not rep else
           int(np.flatnonzero((kept == d).all(axis=1))[0]) for d, v in zip(draws, lp)]
    assert np.array_equal(own[idx], lp) != rep


@pytest.mark.parametrize("lb, ub", [(0.2, 1.5), (0.2, np.inf), (-np.inf, np.inf)])
def test_log_jacobian(lb, ub):
    x, h = np.array([[-3.0], [0.1], [2.5]]), 1e-6
    lo, hi = np.array([lb]), np.array([ub])
    slope = (dime.ptransform(x + h, lo, hi, False) - dime.ptransform(x - h, lo, hi, False)) / (2 * h)
    np.testing.assert_allclose(dime.log_jacobian(x, lo, hi), np.log(slope[:, 0]), rtol=1e-6, atol=1e-8)
    assert np.all(np.isfinite(dime.log_jacobian(np.array([[800.0], [-800.0]]), lo, hi)))


@pytest.mark.parametrize("rep", [False, True])
def test_draws_follow_the_posterior(tmp_path, rep):
    """One standard deviation with its posterior against the lower bound: the mean of the draws and the mean on a grid."""
    mod = setup(tmp_path, "d1", [("rho, 0.5, 0, 0.99, uniform_pdf, , , 0, 0.99;\nkappa, normal_pdf, 0.2, 0.1;\nstderr e, normal_pdf, 0.6, 0.2;",
                                  "stderr u, 0.3, uniform_pdf, , , 0.05, 1;")])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = pydyn.Model(pydyn.run_preprocessor(mod))
        m._replicate_dynare_bugs = rep
        est = Estimation(m, data=str(tmp_path / "dat.csv"), posterior_sampler_options="'niter',900,'tune',600,'nchain',10")
        draws = est.sample(method="dime_mcmc").kept()[:, 0]
    grid = 0.05 + (np.arange(400) + 0.5) * 0.95 / 400
    lp = np.array([est.log_posterior(np.array([v])) for v in grid])

    def mean_and_sd(weight):
        p = np.exp(lp - lp.max()) * weight
        p = p / p.sum()
        mean = p @ grid
        return mean, np.sqrt(p @ (grid - mean) ** 2)

    exact, sd = mean_and_sd(1.0)
    divided, _ = mean_and_sd(1 / ((grid - 0.04) * (1.01 - grid)))          # (the bounds widened by check_bounds)
    assert abs(exact - divided) > 0.3 * sd
    assert abs(draws.mean() - (divided if rep else exact)) < 0.15 * sd


def test_tune_equal_to_niter_and_zero(tmp_path):
    r = run(setup(tmp_path, "d1", [("'tune',30", "'tune',60")]), replicate_dynare_bugs=False)
    assert r.oo_["lprob"].shape == (60, 8)
    with pytest.raises(pydyn.results.ResultsError, match="at least 1"):
        run(setup(tmp_path, "d1", [("'tune',30", "'tune',0")]), replicate_dynare_bugs=False)


def test_as_dynare_starts_from_the_likelihood(tmp_path):
    run(setup(tmp_path, "d1"))
    c = chains(tmp_path / "d1" / "dime" / "chains.mat")
    p = chains(tmp_path / "d1" / "dime" / "particles-1-60.mat")
    assert (c["lprobs"][0] == p["loglikelihood"]).any()


@pytest.mark.parametrize("edit, message", [
    (("'nchain',8", "'nchain',5"), "at least 6"),
    (("'nchain',8", "'nchain',6"), "IMIN <= IMAX"),
    (("'tune',30", "'tune',61"), "exceeds number of iterations"),
    (("'tune',30", "'tune',60"), "index out of bound"),
])
def test_errors(tmp_path, edit, message):
    with pytest.raises(pydyn.results.ResultsError, match=message):
        run(setup(tmp_path, "d1", [edit]))


def test_options():
    with pytest.warns(UserWarning, match=r"dime: Unknown option \(colour\)"):
        o = sampler_options("dime_mcmc", "'niter',7,'gamma',0.5,'colour',1")
    assert o["niter"] == 7 and o["gamma"] == 0.5 and o["aimh_prob"] == 0.1 and o["rho"] == 0.999 and o["tune"] is None


def test_matlab_lines_figure_and_default_mode(tmp_path):
    pytest.importorskip("matplotlib")
    mod = setup(tmp_path, "d1", [("('niter',60,'tune',30,'nchain',8)", "('tune',10,'nchain',8)"),
                                 ("estimation(order=1,", "options_.posterior_sampler_options.dime.niter=20;\nestimation(order=1,"),
                                 ("nograph, ", "")])
    r = run(mod, nograph=False, octave_exact=False, replicate_dynare_bugs=False)
    assert chains(tmp_path / "d1" / "dime" / "chains.mat")["chains"].shape == (20, 8, 3)
    assert r.oo_["lprob"].shape == (10, 8)
    assert list((tmp_path / "d1" / "graphs").glob("d1_trace_lprob.eps"))
