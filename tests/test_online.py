"""posterior_sampling_method='online' (the Liu & West filter, pydyn.online) against Dynare 7.2 under Octave 8.4
(tests/data/online: l1 order 1; l3 order 2 with pruning and second_resampling; l4 order 3; uniform priors, so that every
random number is Dynare's)."""
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest
from scipy.io import loadmat

import pydyn
from pydyn import online
from pydyn.estimation import Estimation
from pydyn.samplers import sampler_options

DATA = Path(__file__).resolve().parent / "data" / "online"
pytestmark = pytest.mark.filterwarnings("ignore")


def setup(tmp_path, name, edit=()):
    for f in ("dat.csv", f"{name}.mod"):
        shutil.copy(DATA / name / f, tmp_path)
    p = tmp_path / f"{name}.mod"
    text = p.read_text()
    for a, b in edit:
        assert a in text, a
        text = text.replace(a, b)
    p.write_text(text)
    return p


def run(path, **kw):
    kw.setdefault("octave_exact", True)
    kw.setdefault("replicate_dynare_bugs", True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pydyn.dynare(str(path), **kw)


def particles(folder, name="parameters_particles_final", var="param"):
    return loadmat(Path(folder) / f"{name}.mat")[var]


@pytest.mark.parametrize("name", ["l1", "l3", "l4"])
def test_matches_dynare(tmp_path, name):
    r = run(setup(tmp_path, name))
    out = tmp_path / name / "online"
    # order 3: the k-order solver's tensors differ from Dynare's in the last bits (docs/HIGHER_ORDER.md, "Rounding")
    same = np.testing.assert_array_equal if name != "l4" else lambda a, b: np.testing.assert_allclose(a, b, rtol=1e-12)
    same(particles(out), particles(DATA / name))
    same(particles(out, "parameters_particles-30", "xparam"), particles(DATA / name, "parameters_particles-30", "xparam"))
    mean = particles(DATA / name).mean(axis=1)
    np.testing.assert_allclose(np.ravel(r.oo_["posterior"]["metropolis"]["mean"]), mean, rtol=1e-12)
    assert "posterior_mode" not in r.oo_
    assert int(r.options_["mh_replic"]) == 0


def test_corrected_pruned_states_move(tmp_path, monkeypatch):
    """With the key removed the pruned states go forward with their particle, and the result differs from Dynare's."""
    monkeypatch.setattr(online, "AS_DYNARE", online.AS_DYNARE - {"online_pruning_state_not_updated"})
    run(setup(tmp_path, "l3"), replicate_dynare_bugs=False)
    got = particles(tmp_path / "l3" / "online")
    assert got.shape == particles(DATA / "l3").shape
    assert not np.array_equal(got, particles(DATA / "l3"))


@pytest.mark.parametrize("key", ["online_student_weights", "online_neff_sample_size"])
def test_corrected_variants_run(tmp_path, monkeypatch, key):
    monkeypatch.setattr(online, "AS_DYNARE", online.AS_DYNARE - {key})
    run(setup(tmp_path, "l1"), replicate_dynare_bugs=False)
    got = particles(tmp_path / "l1" / "online")
    assert got.shape == particles(DATA / "l1").shape
    if key == "online_student_weights":         # on this case the resampling threshold is never the deciding one
        assert not np.array_equal(got, particles(DATA / "l1"))


def test_percentile_index(tmp_path, monkeypatch):
    edit = [("'particles',120", "'particles',101,'second_resampling',1"), ("sub_draws=120", "sub_draws=101")]
    with pytest.raises(pydyn.results.ResultsError, match="multiple of 40"):
        run(setup(tmp_path, "l1", edit))
    monkeypatch.setattr(online, "AS_DYNARE", online.AS_DYNARE - {"online_percentile_index"})
    run(tmp_path / "l1.mod", replicate_dynare_bugs=False)


def test_subplot_grid(tmp_path, monkeypatch):
    edit = [("stderr u, 0.3, uniform_pdf, , , 0.05, 1;\n", "")]
    with pytest.raises(pydyn.results.ResultsError, match="grid"):
        run(setup(tmp_path, "l1", edit))
    pytest.importorskip("matplotlib")
    monkeypatch.setattr(online, "AS_DYNARE", online.AS_DYNARE - {"online_subplot_grid"})
    run(setup(tmp_path, "l1", edit + [("nograph, ", "")]), replicate_dynare_bugs=False, nograph=False)
    assert list((tmp_path / "l1" / "online").glob("*.eps"))


def test_posterior_analyses_stop_as_dynare(tmp_path):
    edit = [("smoother, forecast=4, sub_draws=120)", "bayesian_irf, sub_draws=60)")]
    with pytest.raises(pydyn.results.ResultsError, match="pdraws"):
        run(setup(tmp_path, "l1", edit))


def test_tries_exhausted(tmp_path):
    edit = [("'particles',120", "'particles',120,'liu_west_max_resampling_tries',1")]
    with pytest.raises(pydyn.results.ResultsError, match="unable to solve the model in 1 tries"):
        run(setup(tmp_path, "l1", edit))


def test_options():
    with pytest.warns(UserWarning, match=r"online: Unknown option \(colour\)"):
        o = sampler_options("online", "'particles',80,'colour',1")
    assert o["particles"] == 80 and o["liu_west_delta"] == 0.99 and o["second_resampling"] is False


def test_native_api(tmp_path):
    path = setup(tmp_path, "l1")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = pydyn.Model(pydyn.run_preprocessor(path))
        res = Estimation(m, data=str(tmp_path / "dat.csv"),
                               posterior_sampler_options="'particles',80").sample()
    assert res.particles.shape == (80, 4) and res.mean_trajectory.shape == (4, 30)
    assert np.all(res.lower_trajectory <= res.upper_trajectory)
