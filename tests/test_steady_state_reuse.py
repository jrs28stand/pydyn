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
