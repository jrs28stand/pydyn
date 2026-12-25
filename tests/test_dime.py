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


def test_corrected_behaviour(tmp_path, monkeypatch):
    """With the keys taken out of dime.AS_DYNARE the default mode: starts from the log posterior, keeps tune iterations and
    divides by the number of draws."""
    monkeypatch.setattr(dime, "AS_DYNARE", set())
    r = run(setup(tmp_path, "d1"), replicate_dynare_bugs=False)
    c = chains(tmp_path / "d1" / "dime" / "chains.mat")
    p = chains(tmp_path / "d1" / "dime" / "particles-1-60.mat")
    kept = c["chains"][-30:].reshape(-1, 3, order="F")
    np.testing.assert_allclose(np.ravel(r.oo_["posterior"]["metropolis"]["mean"]), kept.mean(axis=0), rtol=1e-12)
    assert r.oo_["lprob"].shape == (30, 8)
    unmoved = c["lprobs"][0] == p["loglikelihood"] + p["tlogpostkernel"]
    assert unmoved.any() and not (c["lprobs"][0] == p["loglikelihood"]).any()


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
    assert r.oo_["lprob"].shape == (11, 8)
    assert list((tmp_path / "d1" / "graphs").glob("d1_trace_lprob.eps"))
