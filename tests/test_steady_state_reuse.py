"""Estimation's reuse of the steady state and first-order solution (pydyn extension, ``steady_state_reuse``): the
objective, the mode, the Hessian and the Laplace approximation are bit for bit those of recomputing at every
evaluation, as Dynare does."""
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest

import pydyn
from pydyn import estimation, kalman

REF = Path(__file__).resolve().parent.parent / "reference"


def _model(tmp_path, mod, data, args=()):
    for f in (mod, data):
        shutil.copy(REF / f, tmp_path)
    return pydyn.Model(pydyn.run_preprocessor(tmp_path / mod, extra_args=args))


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def test_reuse_plan_and_exact_objective(tmp_path):
    m = _model(tmp_path, "post_nk.mod", "est_nk_data.m", ("-DPOST=0",))
    on, off = estimation.Estimation(m), estimation.Estimation(m, steady_state_reuse=False)
    assert off._reuse_plan() is None
    deps, written = on._reuse_plan()
    assert "phipi" in [m.param_names[i] for i in deps]          # in the static model: conservative but exact
    rng = np.random.default_rng(0)
    x0 = on.x0.copy()
    for _ in range(40):
        x = x0.copy()
        j = rng.integers(on.n)
        x[j] *= 1 + 0.01 * rng.normal()
        for y in (x0, x):
            assert on.objective(y)[0] == off.objective(y)[0]
    assert on.solve_cache_stats["solution"] > 0                  # stderr / corr moves reused the solution
    assert off.solve_cache_stats == {"solution": 0, "steady_state": 0, "computed": 0}


def test_mode_and_hessian_identical(tmp_path):
    m = _model(tmp_path, "post_nk.mod", "est_nk_data.m", ("-DPOST=0",))
    kalman._SCHUR_CACHE.clear()
    a = estimation.Estimation(m, steady_state_reuse=False).mode(mode_compute=5)
    kalman._SCHUR_CACHE.clear()
    b = estimation.Estimation(m).mode(mode_compute=5)
    for k in ("x", "hessian", "inv_hessian", "laplace", "log_posterior"):
        np.testing.assert_array_equal(np.asarray(getattr(b, k)), np.asarray(getattr(a, k)), err_msg=k)


def test_steady_state_only_reuse(tmp_path):
    """The steady state alone is reused when only parameters it does not read change; the decision rules are then
    recomputed. post_nk's steady state does not depend on phipi (the reuse plan keeps it, conservatively, because it
    appears in the static model), so dropping it from the plan exercises the mechanism without changing results."""
    m = _model(tmp_path, "post_nk.mod", "est_nk_data.m", ("-DPOST=0",))
    est, ref = estimation.Estimation(m), estimation.Estimation(m, steady_state_reuse=False)
    deps, written = est._reuse_plan()
    iphi = m.param_names.index("phipi")
    est._reuse_plan_ = (deps[deps != iphi], written)
    x = est.x0.copy()
    est.solve(x)
    x[est.names.index("phipi")] *= 1.05
    for a, b in zip(est.solve(x), ref.solve(x)):
        np.testing.assert_array_equal(a, b)
    assert est.solve_cache_stats["steady_state"] == 1


def test_steady_state_file_with_random_numbers_is_not_reused(tmp_path):
    m = _model(tmp_path, "post_nk.mod", "est_nk_data.m", ("-DPOST=0",))
    m.steady_state_model, m.steady_state_file = None, tmp_path / "post_nk_steadystate.m"
    m.steady_state_file.write_text("function [ys, params, check] = post_nk_steadystate(ys, exo, M_, options_)\n"
                                   "check = 0; x = rand; ys = zeros(size(ys)); params = M_.params;\nend\n")
    assert estimation._steady_state_reuse_plan(m) is None
    m.steady_state_file.write_text("function [ys, params, check] = post_nk_steadystate(ys, exo, M_, options_)\n"
                                   "check = 0; ys = zeros(size(ys)); params = M_.params; % rand in a comment\nend\n")
    plan = estimation._steady_state_reuse_plan(m)
    assert plan is not None and plan[0] is None            # whole-solution reuse only


def test_parallel_workers_identical(tmp_path):
    """Independent chains in forked processes give the draws of running them one after the other (RWMH, and the
    samplers module with Octave's generators, whose final state must also carry over)."""
    from pydyn import _parallel, samplers
    if not _parallel.available() or _parallel.cpu_count() < 2:
        pytest.skip("no fork-based parallelism here")
    m = _model(tmp_path, "post_nk.mod", "est_nk_data.m", ("-DPOST=0",))
    est = estimation.Estimation(m)
    mode = est.mode(mode_compute=4)
    out = {}
    for w in (1, 2):
        est.parallel_workers = w
        out[w] = est.sample(replic=300, nblocks=2, mode=mode, seed=3)
    for k in ("draws", "log_posterior", "accepted"):
        np.testing.assert_array_equal(getattr(out[1], k), getattr(out[2], k))
    for method in (samplers.RWMH, samplers.IMH):
        res = {}
        for w in (1, 2):
            est.parallel_workers = w
            res[w] = samplers.sample(est, method, replic=200, nblocks=2, mode=mode, seed=4, rng="octave")
        np.testing.assert_array_equal(res[1].draws, res[2].draws)
        np.testing.assert_array_equal(res[1].log_posterior, res[2].log_posterior)
        assert res[1].final_rng.__dict__.keys() == res[2].final_rng.__dict__.keys()
        a, b = res[1].final_rng.rand(), res[2].final_rng.rand()
        assert a == b                                            # the stream continues identically


def test_m_data_cache_follows_file_contents(tmp_path):
    f = tmp_path / "d.m"
    f.write_text("y = [1; 2; 3];\nz = [4; 5; 6];\n")
    a = estimation.read_m_data(f)
    a["y"][0] = 99.0                                            # callers get copies
    np.testing.assert_array_equal(estimation.read_m_data(f)["y"], [1, 2, 3])
    f.write_text("y = [7; 8; 9];\nz = [4; 5; 6];\n")
    np.testing.assert_array_equal(estimation.read_m_data(f)["y"], [7, 8, 9])
