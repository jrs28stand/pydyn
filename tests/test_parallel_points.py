"""The particle samplers that evaluate the points of a step in several processes (pydyn._parallel.Points, speculate): same bits, same random numbers."""
import shutil
from pathlib import Path

import numpy as np
import pytest

import pydyn
from pydyn import _parallel, online, samplers
from pydyn.estimation import Estimation
from pydyn.octave_rng import NumpyRandom, OctaveRandom

DATA = Path(__file__).resolve().parent / "data" / "online" / "l1"
pytestmark = [pytest.mark.filterwarnings("ignore"), pytest.mark.skipif(not _parallel.available(), reason="no worker processes here")]


@pytest.fixture(autouse=True)
def two_cores(monkeypatch):
    monkeypatch.setattr(_parallel, "cpu_count", lambda: 2)


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    d = tmp_path_factory.mktemp("points")
    for f in ("dat.csv", "l1.mod"):
        shutil.copy(DATA / f, d)
    return pydyn.Model(pydyn.run_preprocessor(d / "l1.mod"))


def _estimation(model, workers, failing=0, **kw):
    e = Estimation(model, prior_trunc=0, **kw)
    e.parallel_workers = workers
    if failing:                                       # points without a solution, chosen by their bytes
        f = e.log_posterior
        e.log_posterior = lambda x, bounds=None: -np.inf if np.asarray(x).tobytes()[0] % failing == 1 else f(x, bounds=bounds)
    return e


def _state(r):
    return r.get_state() if isinstance(r, OctaveRandom) else r.rng.bit_generator.state["state"]


@pytest.mark.parametrize("failing", [0, 5, 40])
@pytest.mark.parametrize("rng", ["octave", None])
def test_hssmc(model, rng, failing):
    out = []
    for w in (1, 2):
        e = _estimation(model, w, failing)
        out.append(samplers.hssmc(e, samplers.sampler_options("hssmc", {"particles": 60, "steps": 5}, e), rng=rng))
    a, b = out
    for k in ("particles", "log_posterior", "log_likelihood", "weights", "acceptance"):
        np.testing.assert_array_equal(getattr(a, k), getattr(b, k))
    assert a.log_marginal_density == b.log_marginal_density
    np.testing.assert_equal(_state(a.final_rng), _state(b.final_rng))


def test_dime(model):
    out = [samplers.sample(_estimation(model, w, 9), "dime_mcmc", rng="octave", sampler_options={"niter": 12, "tune": 5, "nchain": 14}) for w in (1, 2)]
    np.testing.assert_array_equal(out[0].chains, out[1].chains)
    np.testing.assert_array_equal(out[0].lprobs, out[1].lprobs)


def test_online(model, monkeypatch):
    ran, orig = [], _parallel.Points.map

    def spy(self, points):
        v = orig(self, points)
        ran.append(self.evaluated)
        return v
    monkeypatch.setattr(_parallel.Points, "map", spy)
    out = []
    for w in (1, 2):
        e = _estimation(model, w, nobs=8)
        r = OctaveRandom(5)
        out.append((online.online_filter(e, e.x0, dict(particles=70), rng=r), r.get_state()))
        assert (ran[-1] > 0) == (w == 2)
    np.testing.assert_array_equal(out[0][0].particles, out[1][0].particles)
    np.testing.assert_array_equal(out[0][0].weights, out[1][0].weights)
    np.testing.assert_equal(out[0][1], out[1][1])


@pytest.mark.parametrize("make", [OctaveRandom, NumpyRandom])
@pytest.mark.parametrize("share", [0.0, 0.03, 0.5])
def test_speculate(make, share):
    """Steps that take one more number when their value is valid, and steps without a point."""
    def value(x):
        return None if (abs(x[0]) * 1e6) % 1 < share else float(np.sin(x).sum())
    out = []
    for w in (1, 2):
        r, got = make(3), np.full(300, np.nan)

        def draw(i):
            x = r.randn(2)
            return (None, None) if x[1] > 1.5 else ((x,), r.rand())

        def accept(i, u, v):
            if v is not None:
                got[i] = u + v

        def one(i):
            x = r.randn(2)
            if x[1] <= 1.5:
                v = value(x)
                if v is not None:
                    got[i] = r.rand() + v
        with _parallel.Points(lambda p: value(*p), w) as points:
            if w > 1:
                points.cost = 0.1                    # (as if an evaluation were slow: looking ahead pays)
                _parallel.speculate(300, r, points, draw, lambda v: v is not None, accept, one)
                assert points.evaluated or share == 0.5
            else:
                for i in range(300):
                    one(i)
        out.append((got, _state(r)))
    np.testing.assert_array_equal(out[0][0], out[1][0])
    np.testing.assert_equal(out[0][1], out[1][1])


def test_few_evaluations_stay_in_this_process(model):
    e = _estimation(model, None)
    assert samplers._point_workers(e, 4000, OctaveRandom(0)) == 1 and samplers._point_workers(e, 6000, OctaveRandom(0)) == 2
    e.parallel_workers = 1
    assert samplers._point_workers(e, 10 ** 6, OctaveRandom(0)) == 1
    assert samplers._point_workers(_estimation(model, 2), 10, object()) == 1
