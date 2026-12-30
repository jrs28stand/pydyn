"""Chains in worker processes: one after the other where a chain's numbers depend on the chains before it, and the workers' warnings reach
the caller."""
import os
import warnings

import numpy as np
import pytest

import pydyn
from pydyn import _parallel, stopped_chains
from pydyn.dynare_bugs import warn_outer
from pydyn.estimation import Estimation
from test_stopped_chains import problem  # noqa: F401 - fixture

pytestmark = [pytest.mark.skipif(not _parallel.available(), reason="no forked processes here"),
              pytest.mark.filterwarnings("ignore:Estimation does not act", "ignore:statements not handled", "ignore:MATLAB code")]

METHODS = [None, "independent_metropolis_hastings", "tailored_random_block_metropolis_hastings", "slice"]


def _sample(est, x, V, method, workers, **kw):
    est.parallel_workers = workers
    args = dict(mode=x, cov=V, nblocks=2, seed=3, replic=3 if method and method.startswith(("tail", "slice")) else 12)
    if method:
        args["method"] = method
    return est.sample(**dict(args, **kw))


def _spy(monkeypatch):
    calls, real = [], stopped_chains.map_forked
    monkeypatch.setattr(stopped_chains, "map_forked", lambda f, jobs, w: calls.append(w) or real(f, jobs, w))
    return calls


@pytest.mark.parametrize("method", METHODS)
def test_a_likelihood_with_state_runs_one_chain_after_the_other(problem, monkeypatch, method):
    """lyapunov=fixed_point starts every solution from the previous one."""
    m, _, x, V = problem
    calls = _spy(monkeypatch)
    out = []
    for workers in (1, 2):
        est = Estimation(pydyn.Model(m.json_dir) if hasattr(m, "json_dir") else m, lyapunov_fp=True)
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            out.append(_sample(est, x, V, method, workers))
        said = any(isinstance(w.message, _parallel.ParallelFallbackWarning) for w in seen)
        assert said == (workers == 2)
    assert not calls
    np.testing.assert_array_equal(out[0].draws, out[1].draws)


@pytest.mark.parametrize("method", METHODS)
def test_warnings_of_the_workers_reach_the_caller(problem, monkeypatch, method):
    m, _, x, V = problem
    main = os.getpid()
    real_lp, real_obj = Estimation.log_posterior, Estimation.objective

    def noisy(real):
        def f(self, *a, **k):
            if os.getpid() != main:                        # only what is said in a worker
                warnings.warn("from inside a worker", RuntimeWarning)
                warn_outer("said once per run, inside a worker", UserWarning)
            return real(self, *a, **k)
        return f
    monkeypatch.setattr(Estimation, "log_posterior", noisy(real_lp))
    monkeypatch.setattr(Estimation, "objective", noisy(real_obj))
    calls = _spy(monkeypatch)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        _sample(Estimation(m), x, V, method, 2, x0=np.array([x, x]))
    assert calls == [2]
    texts = [str(w.message) for w in seen]
    assert texts.count("from inside a worker") >= 1 and "said once per run, inside a worker" in texts


@pytest.mark.skipif(not pydyn.korder.have_mex(), reason="k-order library with Dynare's MEX files not built")
@pytest.mark.parametrize("rng", [None, "octave"])
def test_particle_initialization_2(tmp_path, monkeypatch, rng):
    """The initial particles come from one random stream that every evaluation moves on (nonlinear_filter_initialization=2): without
    rng='octave' the chains run one after the other; with it each chain has its own stream and processes give the same numbers."""
    from test_higher_order import _particle_model
    mod = _particle_model(tmp_path, 2, ",filter_algorithm=sis,nonlinear_filter_initialization=2")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        est = pydyn.dynare(mod)._est_ctx["est"]
    x = np.array(est.x0, float)
    V = np.diag((0.02 * np.abs(x) + 1e-3) ** 2)
    calls = _spy(monkeypatch)
    out = []
    for workers in (1, 2):
        est.global_rng = None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out.append(_sample(est, x, V, None, workers, x0=np.array([x, x]), **({} if rng is None else {"rng": rng})))
    assert bool(calls) == (rng == "octave")
    np.testing.assert_array_equal(out[0].draws, out[1].draws)
    np.testing.assert_array_equal(out[0].log_posterior, out[1].log_posterior)


@pytest.mark.parametrize("method", [None, "slice"])
def test_a_python_steady_state_does_not_stop_processes(problem, monkeypatch, method):
    m, _, x, V = problem
    monkeypatch.setattr(m, "functions", {"helper": abs}, raising=False)
    est = Estimation(m)
    assert est._parallel_blocker() is not None and stopped_chains.carried_between_chains(est) is None
    calls = _spy(monkeypatch)
    out = [_sample(est, x, V, method, w, x0=np.array([x, x])) for w in (1, 2)]
    assert calls == [2]
    np.testing.assert_array_equal(out[0].draws, out[1].draws)


def test_a_steady_state_file_with_state_is_found(tmp_path):
    class M:
        steady_state_model = steady_state_fn = None
        steady_state_file = tmp_path / "a_steadystate.m"
    (tmp_path / "other.m").write_text("x = rand(1);")
    (tmp_path / "helper.m").write_text("function y = helper(x)\npersistent z\ny = x;")
    M.steady_state_file.write_text("ys = load('p.mat'); % rand persistent helper")
    assert not stopped_chains._steady_state_file_keeps_state(M)
    M.steady_state_file.write_text("ys = helper(1);")
    assert stopped_chains._steady_state_file_keeps_state(M)
