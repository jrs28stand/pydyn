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


def reached(path, rep, **kw):
    """The ids of the Dynare bugs a run warns about."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        pydyn.dynare(str(path), replicate_dynare_bugs=rep, octave_exact=True, **kw)
    ws = [str(x.message) for x in w if issubclass(x.category, pydyn.DynareBugWarning)]
    ids = [m.split("#dynare-bug-")[1].rstrip(".") for m in ws]
    assert len(ids) == len(set(ids)) and all(("REPRODUCING" in m) == rep for m in ws)
    return {i for i in ids if i.startswith("online-")}


@pytest.mark.parametrize("rep", [False, True])
def test_pruned_states(tmp_path, monkeypatch, rep):
    """The pruned states the filter starts a period from: those drawn before the first observation (Dynare), or new ones."""
    seen, real = [], online._move

    def spy(rf, x, x_, eps, pruning):
        seen.append(x_.tobytes())
        return real(rf, x, x_, eps, pruning)

    monkeypatch.setattr(online, "_move", spy)
    edit = [] if rep else [(",'second_resampling',1", "")]     # 120 particles resampled twice collapse when never frozen
    assert "online-pruning-states-stuck" in reached(setup(tmp_path, "l3", edit), rep)
    n = 2 * 120                                             # two moves of each particle a period
    first, later = set(seen[:n]), set(seen[-n:])
    assert (later <= first) == rep
    got = particles(tmp_path / "l3" / "online")
    if rep:
        np.testing.assert_array_equal(got, particles(DATA / "l3"))


@pytest.mark.parametrize("rep", [False, True])
def test_student_weights(tmp_path, rep):
    assert "online-student-weights" in reached(setup(tmp_path, "l1"), rep)
    assert np.array_equal(particles(tmp_path / "l1" / "online"), particles(DATA / "l1")) == rep


@pytest.mark.parametrize("rep", [False, True])
def test_the_kernel_variance_is_never_frozen(tmp_path, monkeypatch, rep):
    seen, real = [], online._chol_lower

    def spy(A, what):
        if "parameter particles" in what:
            seen.append(what)
        return real(A, what)

    monkeypatch.setattr(online, "_chol_lower", spy)
    assert "online-resampling-threshold" in reached(setup(tmp_path, "l1"), rep)
    assert (len(seen) < 30) == rep                                            # recomputed in each of the 30 periods, or not


def test_collapsed_particles_say_what_to_do(tmp_path, monkeypatch):
    real = online._chol_lower

    def fail(A, what):
        return real(-np.eye(len(A)) if "parameter particles" in what else A, what)

    monkeypatch.setattr(online, "_chol_lower", fail)
    with pytest.raises(pydyn.results.ResultsError, match="positive definite.*collapsed"):
        run(setup(tmp_path, "l1"), replicate_dynare_bugs=False)


def test_percentile_index(tmp_path):
    edit = [("'particles',120", "'particles',101,'second_resampling',1"), ("sub_draws=120", "sub_draws=101")]
    with pytest.raises(pydyn.results.ResultsError, match="multiple of 40"):
        run(setup(tmp_path, "l1", edit))
    edit = [("'particles',120", "'particles',2001,'second_resampling',1"), ("sub_draws=120", "sub_draws=2001")]
    assert "online-percentile-index" in reached(setup(tmp_path, "l1", edit), False)


def test_subplot_grid(tmp_path):
    edit = [("stderr u, 0.3, uniform_pdf, , , 0.05, 1;\n", "")]
    with pytest.raises(pydyn.results.ResultsError, match="grid"):
        run(setup(tmp_path, "l1", edit))
    assert "online-subplot-grid" in reached(setup(tmp_path, "l1", edit), False)          # also with nograph
    pytest.importorskip("matplotlib")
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


def test_order_1_by_the_solver_of_the_estimation(tmp_path, monkeypatch):
    """The default mode takes the solution and the rows it needs in one step at order 1: the particles of the general code but for the last digits."""
    m = pydyn.Model(pydyn.run_preprocessor(setup(tmp_path, "l1")))
    out = []
    for quick in (False, True):
        est = Estimation(m)
        with monkeypatch.context() as mp:
            if not quick:
                init = online._Solver.__init__

                def general(self, *a):
                    init(self, *a)
                    self.quick = False
                mp.setattr(online._Solver, "__init__", general)
            out.append(online.online_filter(est, est.x0, dict(particles=80)))
    np.testing.assert_allclose(out[1].particles, out[0].particles, rtol=1e-6)
    np.testing.assert_allclose(out[1].weights, out[0].weights, rtol=1e-5)


def test_singular_initial_variance(tmp_path):
    """States that obey an exact relation (fs2000's): the variance of the initial states is singular; chol would stop or not by its last digit."""
    ref = Path(__file__).resolve().parent.parent / "reference" / "oo"
    lines = (ref / "est_conv.mod").read_text().split("\n")
    i = next(k for k, l in enumerate(lines) if l.startswith("estimation("))
    shutil.copy(ref / "fsdat_simul.m", tmp_path)
    (tmp_path / "t.mod").write_text("\n".join(lines[:i]) + "\nshocks; var gp_obs; stderr .02; var gy_obs; stderr .02; end;\n"
                                    "estimation(datafile=fsdat_simul,first_obs=1,nobs=5);\n")
    est = Estimation(pydyn.Model(pydyn.run_preprocessor(tmp_path / "t.mod")))
    assert np.isfinite(online.online_filter(est, est.x0, dict(particles=300)).particles).all()
