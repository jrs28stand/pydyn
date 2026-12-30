"""The slice sampler called from Python: mode= as the starting point, cov= for the rotated slice, prior_trunc=0, arguments without
effect, and chains in worker processes (the numbers are those of a serial run)."""
import os
import warnings

import numpy as np
import pytest
from scipy.io import loadmat

from pydyn import _parallel, samplers, stopped_chains
from pydyn.estimation import Estimation
from test_init_state_draw import MODELS, _states
from test_stopped_chains import _killer, _mod, problem, two  # noqa: F401 - fixtures

pytestmark = pytest.mark.filterwarnings("ignore:Estimation does not act", "ignore:statements not handled", "ignore:MATLAB code")


def _new(problem, workers=1):
    m, names, x, V = problem
    est = Estimation(m)
    est.parallel_workers = workers
    return est, x, V


def _run(est, **kw):
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        mc = est.sample(method="slice", **kw)
    return mc, " | ".join(str(w.message) for w in seen if str(w.message).startswith(("slice:", "sample()", "tune_jscale")))


def _same(a, b):
    for k in ("draws", "log_posterior", "neval", "initial_log_posterior", "x0"):
        assert np.array_equal(getattr(a, k), getattr(b, k)), k


def test_mode_is_the_starting_point(problem):
    est, x, V = _new(problem)
    mc, said = _run(est, mode=x, replic=2, nblocks=1)
    np.testing.assert_array_equal(mc.x0[0], x)
    assert "chains start" not in said and "mode=" not in said
    mc, said = _run(est, mode=x, cov=V, replic=1, nblocks=2)
    ref, _ = _run(est, mode=x, cov=V, replic=1, nblocks=2, sampler_options={"slice_initialize_with_mode": 1})
    _same(mc, ref)                                            # several chains: as slice_initialize_with_mode
    with pytest.raises(samplers.SamplerError, match="need a covariance.*cov=.*x0="):
        est.sample(method="slice", mode=x, replic=1, nblocks=2)
    mc, _ = _run(est, mode=x, jumping_covariance=np.diag(np.diag(V)), replic=1, nblocks=2)
    assert not np.array_equal(mc.x0[0], mc.x0[1])


def test_without_mode_dynares_start_is_said(problem):
    est, x, V = _new(problem)
    mc, said = _run(est, replic=1, nblocks=1)
    assert "start from the prior mode" in said and "mode=est.mode()" in said and f"{mc.initial_log_posterior[0]:.6g}" in said
    mc, said = _run(est, replic=1, nblocks=2)
    assert "draws from the priors" in said
    mc0, said = _run(est, mode=x, cov=V, replic=1, nblocks=2, sampler_options={"slice_initialize_with_mode": 0})
    _same(mc0, mc)
    assert "mode= is not the starting point" in said and "slice_initialize_with_mode 0" in said


@pytest.mark.parametrize("kw", [dict(rng="octave"), dict(dynare_start=True)])
def test_dynares_start_is_kept(problem, kw):
    est, x, V = _new(problem)
    a, said = _run(est, mode=x, replic=2, nblocks=1, **kw)
    b, quiet = _run(est, replic=2, nblocks=1, **kw)
    _same(a, b)
    assert not np.array_equal(a.x0[0], x)
    if "rng" in kw:
        assert "mode= is not the starting point" in said
    else:
        assert said == "" and quiet == ""


def test_rotated_takes_cov_or_the_modes_hessian(problem):
    est, x, V = _new(problem)
    opt = {"rotated": 1}
    want = samplers.rotation_from_covariance(V)
    mc, said = _run(est, cov=V, replic=1, nblocks=1, sampler_options=opt)          # without a mode
    np.testing.assert_array_equal(mc.rotation, want[0])
    np.testing.assert_array_equal(mc.rotation_widths, want[1])
    assert "cov=" not in said

    class Mode:
        pass
    mode = Mode()
    mode.x, mode.inv_hessian = x, V
    for extra in ({}, {"sampler_options": {"rotated": 1, "slice_initialize_with_mode": 0}}):
        mc, said = _run(est, mode=mode, replic=1, nblocks=1, **dict({"sampler_options": opt}, **extra))
        np.testing.assert_array_equal(mc.rotation, want[0])
    with pytest.raises(samplers.SamplerError, match="Rotated slice cannot start"):    # a run that reproduces Dynare
        est.sample(method="slice", mode=mode, replic=1, nblocks=1, sampler_options=opt, dynare_start=True)
    with pytest.raises(samplers.SamplerError, match="Rotated slice cannot start.*cov="):
        est.sample(method="slice", mode=x, replic=1, nblocks=1, sampler_options=opt)


def test_prior_trunc_zero(problem):
    est, x, V = _new(problem)
    assert est.options["prior_trunc"] == 0 or est.options["prior_trunc"] == 1e-10
    est.options["prior_trunc"] = 0
    lb, ub = est.lb.copy(), est.ub.copy()
    with pytest.warns(UserWarning, match="prior_trunc=1e-10 is used for this call"):
        mc = est.sample(method="slice", mode=x, replic=2, nblocks=1)
    assert est.options["prior_trunc"] == 0 and np.array_equal(est.lb, lb) and np.array_equal(est.ub, ub)
    assert np.all(np.isfinite(mc.draws))


def test_arguments_without_effect_are_named(problem):
    est, x, V = _new(problem)
    _, said = _run(est, x0=x[None], cov=V, mode=x, jscale=0.3, init_scale_factor=2, jumping_covariance="prior_variance",
                   tune_jscale=0.3, uniform_stream=True, rotation=(np.eye(x.size), None), optimizer=print, states=[None],
                   replic=1, nblocks=1)
    for name in ("mode=", "cov=", "jscale=", "init_scale_factor=", "jumping_covariance=", "tune_jscale=", "uniform_stream", "rotation=",
                 "optimizer=", "states="):
        assert name in said, name
    _, said = _run(est, mode=x, cov=V, jscale=0.3, init_scale_factor=2, replic=1, nblocks=2)     # all of them used
    assert said == ""


forked = pytest.mark.skipif(not _parallel.available(), reason="no forked processes here")


@forked
@pytest.mark.parametrize("kw", [{}, {"rng": "octave"}, {"sampler_options": {"rotated": 1}}, {"rng": "octave", "sampler_options": {"rotated": 1}},
                                {"sampler_options": {"use_prior_draws": 1}}, {"rng": "octave", "sampler_options": {"use_prior_draws": 1}}])
def test_processes_give_the_serial_numbers(problem, monkeypatch, kw):
    calls = []
    real = stopped_chains.map_forked
    monkeypatch.setattr(stopped_chains, "map_forked", lambda f, jobs, w: calls.append(w) or real(f, jobs, w))
    est, x, V = _new(problem)
    args = dict(dict(mode=x, cov=V, replic=4, nblocks=2, seed=2), **kw)
    a, _ = _run(est, **args)
    assert not calls
    est, _, _ = _new(problem, 2)
    b, _ = _run(est, **args)
    _same(a, b)
    assert np.array_equal(a.accepted, b.accepted)
    # one generator for the priors of all chains and prior draws from the start: one after the other
    assert bool(calls) == (kw != {"rng": "octave", "sampler_options": {"use_prior_draws": 1}})


@forked
@pytest.mark.parametrize("octave", [False, True])
def test_a_stuck_chain_draws_from_the_priors(problem, monkeypatch, octave):
    """A chain whose current point has no posterior takes a prior draw, which uses the gamma, beta, ... generator."""
    real = Estimation.log_posterior
    est, x, V = _new(problem)
    starts = np.array([x, x * 1.001])
    args = dict(x0=starts, replic=3, nblocks=2, seed=2, **({"rng": "octave"} if octave else {}))
    seen = []

    def bad_after_the_start(self, theta, bounds=None):
        if np.array_equal(theta, starts[0]):
            seen.append(1)
            if len(seen) > 1:
                return -np.inf
        return real(self, theta, bounds=bounds)
    monkeypatch.setattr(Estimation, "log_posterior", bad_after_the_start)
    a, _ = _run(est, **args)
    assert not np.array_equal(a.draws[0, 0], starts[0])
    seen.clear()
    est.parallel_workers = 2
    b, _ = _run(est, **args)
    _same(a, b)


@forked
@pytest.mark.parametrize("kw", [{}, {"rng": "octave"}, {"sampler_options": {"rotated": 1}}, {"sampler_options": {"use_prior_draws": 1}}])
def test_stopped_slice_chains_go_on(problem, two, monkeypatch, tmp_path, kw):
    monkeypatch.chdir(tmp_path)
    est, x, V = _new(problem, None)
    args = dict(dict(mode=x, cov=V, replic=8, nblocks=2, seed=2), **kw)
    whole, _ = _run(est, **args)
    undo = _killer(monkeypatch, 200)
    with pytest.raises(stopped_chains.ChainsStopped) as e:
        _run(est, **args)
    undo()
    assert 0 < est.stopped_chains.done[1] < 8
    again, _, _ = _new(problem, None)
    more, _ = _run(again, recover=e.value.path, **args)
    _same(more, whole)


@forked
@pytest.mark.parametrize("name", ["free", "tied"])
def test_estimated_initial_states_in_processes(tmp_path, name):
    free = MODELS["loglinear"]
    tied = free.replace("var y x;", "var y x w;").replace("rho*log(y(-1))", "rho*log(w(-1))/1.5").replace(
        "; end;\ninitval; y=exp(0.5);", "; w=y^1.5; end;\ninitval; y=exp(0.5); w=exp(0.75);")
    out = []
    for workers in (1, 2):
        sub = tmp_path / str(workers)
        sub.mkdir()
        est = _states(sub, tied if name == "tied" else free, True)[0]
        est.parallel_workers = workers
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out.append(samplers.sample(est, replic=4, nblocks=2, seed=1))
    _same(*out)


@forked
def test_mod_file_run_in_processes(tmp_path, monkeypatch):
    """A .mod run keeps Dynare's start, and its chains in processes give the files of a serial run."""
    command = ("estimation(order=1, datafile='fsdat_simul', nobs=192, mode_compute=0, mode_file='mode_in', loglinear, mh_replic=6, "
               "mh_nblocks=2, posterior_sampling_method='slice', nodiagnostic, nograph);\n")
    monkeypatch.setenv("PYDYN_PARALLEL", "0")
    a = _mod(tmp_path / "a", command)._est_ctx["mc"]
    monkeypatch.setenv("PYDYN_PARALLEL", "1")
    monkeypatch.setattr(Estimation, "_parallel_workers", lambda self, nchains, replic: 2)
    calls = []
    real = stopped_chains.map_forked
    monkeypatch.setattr(stopped_chains, "map_forked", lambda f, jobs, w: calls.append(w) or real(f, jobs, w))
    b = _mod(tmp_path / "b", command)._est_ctx["mc"]
    assert calls == [2]
    _same(a, b)


@forked
def test_mh_recover_of_a_slice_run(two, monkeypatch, tmp_path):  # noqa: F811
    """The files of a stopped and recovered slice run are those of the run without a stop."""
    text = ("estimation(order=1, datafile='fsdat_simul', nobs=192, mode_compute=0, mode_file='mode_in', loglinear, %s mh_replic=8, "
            "mh_nblocks=2, posterior_sampling_method='slice', nodiagnostic, nograph);\n")
    a, b = tmp_path / "a", tmp_path / "b"
    _mod(a, text % "")
    undo = _killer(monkeypatch, 200)
    with pytest.raises(Exception, match="mh_recover"):
        _mod(b, text % "")
    undo()
    assert (b / "mhf" / "metropolis" / "mhf_stopped_chains.mat").is_file()
    _mod(b, text % "mh_recover,")
    names = sorted(p.name for p in (a / "mhf" / "metropolis").iterdir() if "_blck" in p.name)
    assert names and sorted(p.name for p in (b / "mhf" / "metropolis").iterdir() if "_blck" in p.name) == names
    for n in names:
        x, y = loadmat(a / "mhf" / "metropolis" / n), loadmat(b / "mhf" / "metropolis" / n)
        for k in ("x2", "logpo2", "neval_this_chain", "feval_this_chain"):
            if k in x:
                assert np.array_equal(x[k], y[k]), (n, k)
        assert repr(x["LastSeeds"]) == repr(y["LastSeeds"])


@forked
def test_warnings_of_worker_chains_reach_the_caller(problem, monkeypatch):
    real = Estimation.log_posterior

    def noisy(self, theta, bounds=None):
        warnings.warn("from inside the likelihood", RuntimeWarning)
        return real(self, theta, bounds=bounds)
    monkeypatch.setattr(Estimation, "log_posterior", noisy)
    est, x, V = _new(problem, 2)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        est.sample(method="slice", x0=np.array([x, x]), replic=1, nblocks=2)
    assert any("from inside the likelihood" in str(w.message) for w in seen)
