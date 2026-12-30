"""The posterior analyses after the SMC samplers hssmc and dsmh against Dynare 7.2 under Octave 8.4 (tests/data/smc_post).

The priors are uniform and normal, so the runs are Dynare's from the seed."""
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest

import pydyn
from pydyn import results, results_est

DATA = Path(__file__).resolve().parent / "data" / "smc_post"
pytestmark = pytest.mark.filterwarnings("ignore")


def run(tmp_path, name, edit=(), **kw):
    for f in ("simdata.mat", name + ".mod"):
        shutil.copy(DATA / name / f, tmp_path)
    mod = tmp_path / f"{name}.mod"
    text = mod.read_text()
    for a, b in edit:
        assert a in text
        text = text.replace(a, b)
    mod.write_text(text)
    kw.setdefault("octave_exact", True)
    kw.setdefault("replicate_dynare_bugs", True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pydyn.dynare(str(mod), quiet=True, **kw)


def get(oo, path):
    for key in path.split("."):
        oo = oo[key]
    return np.squeeze(np.asarray(oo))


def particles_of(monkeypatch):
    """Records the sampler's result and the Estimation object of the run."""
    seen = {}
    original = results_est.EstimationMixin._posterior_statistics

    def record(self, est, mc, *a, **k):
        seen.update(est=est, mc=mc)
        return original(self, est, mc, *a, **k)
    monkeypatch.setattr(results_est.EstimationMixin, "_posterior_statistics", record)
    return seen


def averaged(seen, thetas, name):
    """The mean over ``thetas`` of the smoothed shock ``name``, computed with the smoother at each vector."""
    from pydyn.smoother import smooth
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.mean([smooth(seen["est"].model, estimation=seen["est"], theta=t).SmoothedShocks[name] for t in thetas], axis=0)


@pytest.mark.parametrize("name", ["h", "d"])
def test_analyses_match_dynare(tmp_path, name):
    """h: hssmc with smoother, forecasts, filtered variables, bayesian_irf and moments_varendo; d: dsmh with the smoother."""
    res = run(tmp_path, name)
    ref = np.load(DATA / name / "octave.npz")
    assert any(k.startswith("FilteredVariables.") or k.startswith("Filtered_Variables") for k in ref.files)
    for key in ref.files:
        if ref[key].size:
            np.testing.assert_allclose(get(res.oo_, key), np.squeeze(ref[key]), rtol=1e-10, atol=1e-12, err_msg=key)


SMALL = ("'H',15,'N',10", "'H',15,'N',10")


@pytest.mark.parametrize("replicate", [False, True], ids=["default", "dynare"])
def test_dsmh_draws_from_its_particles(tmp_path, monkeypatch, replicate):
    """dsmh-no-subsample: Dynare stops; pydyn draws the sub-sample from the final particles (equally weighted), in both modes."""
    seen, draws = particles_of(monkeypatch), []
    original = results_est.EstimationMixin._dynare_subsample

    def record(self, *a, **k):
        out = original(self, *a, **k)
        draws.append(out)
        return out
    monkeypatch.setattr(results_est.EstimationMixin, "_dynare_subsample", record)
    res = run(tmp_path, "d", edit=[SMALL, ("smoother,", "smoother, sub_draws=30, moments_varendo, bayesian_irf, irf=4,")],
              replicate_dynare_bugs=replicate, octave_exact=False)
    particles = seen["mc"].particles
    assert len(draws) == 3 and all(len(d) == 30 for d in draws)
    for d in draws:
        assert all((particles == row).all(axis=1).any() for row in d)
    assert "ConditionalVarianceDecomposition" in res.oo_ or "PosteriorTheoreticalMoments" in res.oo_
    smoothed = res.oo_["SmoothedShocks"]
    if not replicate:           # (reproduced, smc-smoother-overwritten: the classical smoother's series replaces the average)
        np.testing.assert_allclose(np.ravel(smoothed["Mean"]["e_u"]), averaged(seen, draws[-1], "e_u"), rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("name,replicate", [("h", False), ("d", False), ("d", True)])
def test_posterior_function_after_smc(tmp_path, monkeypatch, name, replicate):
    """hssmc-posterior-function-stops: Dynare reads Metropolis-Hastings files the SMC samplers do not write; pydyn draws from the
    particles, with replacement (more draws than particles is fine)."""
    seen = particles_of(monkeypatch)
    (tmp_path / "myfun.m").write_text("function out = myfun(x, M_, o, oo, e, b, d, di)\nout = {x'};\nend\n")
    small = [("'particles',300", "'particles',40")] if name == "h" else [SMALL]
    extra = [(" bayesian_irf, irf=6, moments_varendo,", "")] if name == "h" else []
    n = 100 if name == "h" else 200
    res = run(tmp_path, name, edit=small + extra + [(") y pi;", f") y pi;\nposterior_function(function='myfun', sampling_draws={n});")],
              replicate_dynare_bugs=replicate, octave_exact=False)
    particles = seen["mc"].particles
    drawn = np.vstack([np.ravel(x) for x in res.oo_["posterior_function_results"].items])
    assert drawn.shape == (n, particles.shape[1])
    assert all((particles == row).all(axis=1).any() for row in drawn) and len(np.unique(drawn, axis=0)) > 3
    # the average over the draws is that of the particles up to the sampling error
    assert np.all(np.abs(drawn.mean(axis=0) - particles.mean(axis=0)) <= 5 * particles.std(axis=0) / np.sqrt(n))


def test_smoother_keeps_the_posterior_averages(tmp_path, monkeypatch):
    """smc-smoother-overwritten: by default the averages over the posterior stay in oo_.  With as many sub-draws as particles every
    particle is taken once, so they are the plain averages of the smoother at the particles."""
    seen = particles_of(monkeypatch)
    edit = [("sub_draws=30,", "sub_draws=300,"), (" bayesian_irf, irf=6, moments_varendo,", "")]
    res = run(tmp_path, "h", edit=edit, replicate_dynare_bugs=False, octave_exact=False)
    assert seen["mc"].particles.shape[0] == 300
    mean = np.ravel(res.oo_["SmoothedShocks"]["Mean"]["e_u"])
    np.testing.assert_allclose(mean, averaged(seen, seen["mc"].particles, "e_u"), rtol=1e-9, atol=1e-12)
    assert "forecast" not in res.oo_ and "MeanForecast" in res.oo_
    old = run(tmp_path, "h", edit=edit, octave_exact=False)                  # reproduced: one series, the classical smoother's
    assert np.ravel(old.oo_["SmoothedShocks"]["e_u"]).shape == mean.shape and "forecast" in old.oo_
    assert np.max(np.abs(np.ravel(old.oo_["SmoothedShocks"]["e_u"]) - mean)) > 1e-8        # (a tight posterior)


def test_smc_smoother_warns(tmp_path):
    (tmp_path / "w").mkdir()
    for f in ("simdata.mat", "d.mod"):
        shutil.copy(DATA / "d" / f, tmp_path / "w")
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        pydyn.dynare(str(tmp_path / "w" / "d.mod"), quiet=True)
    assert sum("#dynare-bug-smc-smoother-overwritten" in str(x.message) for x in w) == 1



def test_weights_of_a_long_sample_do_not_underflow(monkeypatch):
    """hssmc: with few steps and a long sample every weight exp((phi_i - phi_(i-1))*ll) is below the smallest double; the marginal density is right."""
    from types import SimpleNamespace
    from pydyn import samplers as S
    c = -3000.0                                       # the likelihood of one point: a normal density times exp(c)
    npar = 2
    prior = SimpleNamespace(bounds=lambda t: (np.full(npar, -50.0), np.full(npar, 50.0)), density=lambda x: float(-0.5 * x @ x - np.log(2 * np.pi)))
    est = SimpleNamespace(n=npar, names=["a", "b"], prior=prior, options={"prior_trunc": 0, "posterior_sampler_options": None}, support=prior.bounds(0),
                          lb=np.full(npar, -50.0), ub=np.full(npar, 50.0), model=SimpleNamespace(), parallel_workers=1,
                          log_posterior=lambda x, bounds=None: c - 0.5 * float(x @ x) + prior.density(x))
    X = np.random.default_rng(0).normal(size=(4000, npar))
    r = S.hssmc(est, S.sampler_options("hssmc", {"particles": 4000, "steps": 3}), rng=None, initial=X)
    # integral of exp(c) * exp(-x'x/2) over the prior N(0, I): exp(c) / 2 in two dimensions
    assert r.log_marginal_density == pytest.approx(c - np.log(2), abs=0.05)
