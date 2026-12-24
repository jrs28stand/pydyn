"""The short way through steady state, Jacobian, first-order solution and scaling (pydyn._quick_solution) and the diagonal Sigma_e: bit for bit what
the general functions give, and nothing where those have something to decide."""
import os
import shutil
from pathlib import Path

import numpy as np
import pytest

import pydyn
from pydyn import _ckernel, estimation
from pydyn._quick_solution import quick

ROOT = Path(__file__).resolve().parent.parent
REF = Path(os.environ.get("PYDYN_REF", str(ROOT / "reference")))
pytestmark = [pytest.mark.filterwarnings("ignore"), pytest.mark.skipif(not _ckernel.quick_ready(), reason="no compiled kernels")]


@pytest.fixture(scope="module", params=[("est_schorfheide", "-DVARIANT=0"), ("est_nk", "-DVARIANT=0"), ("est_ur", "-DVARIANT=0"),
                                        ("smp_schorfheide", "-DCASE=11")], ids=lambda p: p[0])
def est(request, tmp_path_factory):
    d = tmp_path_factory.mktemp("quick")
    for f in REF.iterdir():
        if f.name.startswith(("est_", "smp_", "post_")) and f.suffix in (".mod", ".m", ".csv", ".mat"):
            shutil.copy(f, d)
    return estimation.Estimation(pydyn.Model(pydyn.run_preprocessor(d / f"{request.param[0]}.mod", extra_args=(request.param[1],))))


def outcome(e, x):
    """(what a call gives, the solution)"""
    e._solve_cache.clear(), e._ss_cache.clear()
    v = e.log_posterior(x)
    info = e.last_code, e.last_penalty
    try:
        s = e.solve(x)
    except Exception as exc:  # noqa: BLE001
        s = type(exc).__name__, str(exc)
    return v, info, s, e._covariances(x)


def test_solution_bit_for_bit(est, monkeypatch):
    rng = np.random.default_rng(2)
    est.log_posterior(est.x0)                          # the options of the steady state are worked out
    used = solved = 0
    for i in range(300):
        x = est.x0 * (1 + rng.choice([1e-3, 0.05, 0.5]) * rng.normal(size=est.n))
        if i % 50 == 49:
            x[rng.integers(est.n)] = np.nan if i % 100 == 99 else 1e160
        with np.errstate(all="ignore"):
            q = quick(est)
            a = None if q is None else q.steady(est.model, est.model_params(x))
            try:
                b = None if a is None else q.solution(*a)
            except pydyn.perturbation.BlanchardKahnError:                    # compared with the general solver's error below
                b = None
            used += b is not None
            out = []
            for g in "10":
                monkeypatch.setenv("PYDYN_REGROUP", g)
                if g == "0":                           # the same kernels, the general functions
                    monkeypatch.setenv("PYDYN_REGROUP", "1")
                    monkeypatch.setattr(estimation, "_quick", lambda e: None)
                try:
                    out.append(outcome(est, x))
                except (OverflowError, ValueError) as exc:
                    out.append(str(exc))
            monkeypatch.undo()
        if isinstance(out[0], str) or isinstance(out[1], str):
            assert out[0] == out[1]
            continue
        (v1, i1, s1, c1), (v0, i0, s0, c0) = out
        assert v1 == v0 and (i1 == i0 or np.isnan(i1[1]) and np.isnan(i0[1]))
        if isinstance(s0[0], str):
            assert s1 == s0
            continue
        solved += 1
        for p, q_ in zip((*s1, *c1), (*s0, *c0)):
            assert np.array_equal(p, q_, equal_nan=True)
    assert solved > 60
    assert used == pytest.approx(solved, abs=8)


def test_changes_are_noticed(est, monkeypatch):
    """a method replaced on the model, another option, another initial value: no stale numbers"""
    est.log_posterior(est.x0)
    assert quick(est) is not None
    calls = []
    real = est.model.dynamic_jac
    est.model.dynamic_jac = lambda *a, **k: (calls.append(1), real(*a, **k))[1]
    est._solve_cache.clear(), est._ss_cache.clear()
    est.log_posterior(est.x0)
    del est.model.dynamic_jac
    assert calls and quick(est) is not None
    old = est.options["qz_criterium"]
    est.options["qz_criterium"] = 0.2                     # nearly every root unstable: rejected
    est._solve_cache.clear()
    assert est.log_posterior(est.x0) == -np.inf and est.last_code == 3
    est.options["qz_criterium"] = old
    est._solve_cache.clear()
    assert np.isfinite(est.log_posterior(est.x0))


def test_plain_likelihood_against_the_steps_in_python(est, monkeypatch):
    """the one call after the solution against the same kernels called one after the other: densities, options, a state to start from"""
    rng = np.random.default_rng(7)
    real, used = est._plain_likelihood, 0
    names = {k: est.options[k] for k in ("presample", "lik_init", "riccati_tol")}
    a0 = 0.01 * rng.normal(size=est.model.n_endo)
    try:
        for i in range(60):
            est.options.update(presample=i % 5, riccati_tol=[1e-6, 1e-12][i % 2])
            if names["lik_init"] in (1, 2):
                est.options["lik_init"] = 1 + i % 2
            if i % 3 == 0:
                monkeypatch.setattr(est.model.declared, "initial_state", [])
                monkeypatch.setattr(est, "_filter_initial_state", lambda ys, params: a0)
            x = est.x0 * (1 + 0.02 * rng.normal(size=est.n))
            out = []
            for plain in (real, lambda: None):
                monkeypatch.setattr(est, "_plain_likelihood", plain)
                try:
                    with np.errstate(all="ignore"):
                        out.append(est._minus_loglik(x, return_lik=True))
                except estimation._Rejected as exc:
                    out.append(exc.code)
            monkeypatch.undo()
            used += real() is not None
            if isinstance(out[1], int):
                assert out[0] == out[1]
                continue
            assert abs(out[0][0] - out[1][0]) <= 1e-9 * abs(out[1][0])
            assert np.allclose(out[0][1], out[1][1], rtol=1e-8, atol=1e-9)
    finally:
        est.options.update(names)
    if est.model.json_dir.parents[1].name.startswith(("est_schorfheide", "smp_schorfheide")):
        assert used == 60


def test_first_order_with_the_short_steady_state(est, monkeypatch):
    """perturbation.first_order: every field the same bits with and without the short way to the steady state and the Jacobian"""
    from pydyn import _quick_solution as qs, perturbation as pt
    rng, used = np.random.default_rng(3), 0
    pt.first_order(est.model)
    real = qs.steady_and_jacobian
    for i in range(60):
        p = est.model_params(est.x0 * (1 + 0.05 * rng.normal(size=est.n)))
        out = []
        for f in (real, lambda *a: None):
            monkeypatch.setattr(qs, "steady_and_jacobian", f)
            try:
                s = pt.first_order(est.model, params=p, loglinear=False)
                out.append([s.ys, s.G, s.H, s.order_var, s.state_var, s.eigenvalues, s.jacobian, s.params, s.steady_state, s.gx])
            except Exception as exc:  # noqa: BLE001
                out.append((type(exc), str(exc)))
        used += real(est.model, p) is not None
        if isinstance(out[1], tuple):
            assert out[0] == out[1]
            continue
        for a, b in zip(*out):
            assert np.array_equal(a, b, equal_nan=True) if a is not None else b is None
    assert used > 30
