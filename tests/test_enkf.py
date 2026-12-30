"""The ensemble Kalman filter (pydyn.enkf, docs/OBC_ENKF.md).

* linear model: equal to pydyn's exact Kalman filter and smoother (orthogonal draws, any ensemble size), with missing
  data and with and without measurement error;
* the same numbers as Boehl and Strobel's TEnKF (econsieve) given the same draws, against a copy of its update written
  out below, and against econsieve itself when PYDYN_ECONSIEVE points to its tenkf.py;
* OccBin models: both solvers, smoother, options, failures;
* second-order models without constraints, with missing data.
"""
import importlib.util
import os
import shutil
import sys
import types
import warnings
from pathlib import Path

import numpy as np
import pytest
from scipy.io import loadmat
from scipy.stats import multivariate_normal

import pydyn
from pydyn import enkf as en
from pydyn import estimation, kalman
from pydyn.nonlinear_estimation import NonlinearEstimation
from pydyn.occbin_estimation import OccbinEstimation

ROOT = Path(__file__).resolve().parent.parent
REF = Path(os.environ.get("PYDYN_REF", str(ROOT / "reference")))
ECONSIEVE = Path(os.environ.get("PYDYN_ECONSIEVE", "/nonexistent/tenkf.py"))

pytestmark = pytest.mark.filterwarnings("ignore")


def _load(tmp, name):
    shutil.copy(REF / name, tmp / name)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pydyn.Model(pydyn.run_preprocessor(tmp / name))


# ------------------------------------------------------------------------------------------------------- linear
@pytest.fixture(scope="module")
def linear(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("enkf_lin")
    m = _load(tmp, "est_nk.mod")
    shutil.copy(REF / "est_nk_data.m", tmp)
    table = estimation.read_m_data(tmp / "est_nk_data.m")
    Y = np.column_stack([table[v] for v in m.varobs]).astype(float)[:60]
    return m, Y


def _pattern(Y, name):
    Y = Y.copy()
    rng = np.random.default_rng(5)
    if name == "gaps":
        Y[rng.random(Y.shape) < 0.3] = np.nan
    elif name == "whole":
        Y[10:18] = np.nan
    elif name == "quarter":
        Y[np.arange(len(Y)) % 4 != 3, 1] = np.nan
    return Y


def _linear_problem(m, Y, me):
    e = estimation.Estimation(m, data={v: Y[:, j] for j, v in enumerate(m.varobs)}, nobs=len(Y), first_obs=1)
    th = np.array(e.x0)
    th[list(e.names).index("stderr yobs")] = 0.25 if me else 0.0
    ss = e.state_space(th)
    G, R, Q = ss["G"], ss["Hfull"], ss["Q"]
    P0 = kalman.lyapunov_symm(G, R @ Q @ R.T, e.options["qz_criterium"], e.options["lyapunov_complex_threshold"])
    tr = en.LinearTransition(G, R, P0, e._obs_decl)
    return e, th, ss, tr, (Y - ss["constant"]).T


@pytest.mark.parametrize("pattern", ["full", "gaps", "whole", "quarter"])
@pytest.mark.parametrize("me", [True, False])
def test_linear_equals_kalman_filter_and_smoother(linear, pattern, me):
    m, Y0 = linear
    e, th, ss, tr, Yd = _linear_problem(m, _pattern(Y0, pattern), me)
    exact = e.log_likelihood(th)
    sm = e.smoother(th)
    V = np.column_stack([sm["variables"][v] for v in m.endo_names]) - ss["ys"]
    U = np.column_stack([sm["shocks"][v] for v in m.exo_names])
    for update in en.UPDATES:
        res = en.enkf_filter(tr, Yd, ss["H"], ss["Q"], en.settings(dict(members=30, update=update), ""), store=True)
        assert res.log_likelihood == pytest.approx(exact, abs=1e-6)                  # measured: 1e-8
        Xs, Us, _ = en.enkf_smoother(res)
        np.testing.assert_allclose(Xs.mean(axis=2), V, atol=1e-7)                    # measured: 4e-10
        np.testing.assert_allclose(Us.mean(axis=2), U, atol=1e-7)                    # measured: 1e-9


def test_linear_without_orthogonal_draws_converges(linear):
    m, Y0 = linear
    e, th, ss, tr, Yd = _linear_problem(m, _pattern(Y0, "gaps"), True)
    exact = e.log_likelihood(th)

    def rmse(N):
        d = [en.enkf_filter(tr, Yd, ss["H"], ss["Q"], en.settings(dict(members=N, orthogonal=False, seed=k), "")).log_likelihood
             - exact for k in range(3)]
        return float(np.sqrt(np.mean(np.square(d))))
    small, large = rmse(100), rmse(4000)
    assert large < 0.6 * small and large < 1.0


def test_missing_period_adds_nothing(linear):
    m, Y0 = linear
    Y = Y0.copy()
    Y[20] = np.nan
    e, th, ss, tr, Yd = _linear_problem(m, Y, True)
    res = en.enkf_filter(tr, Yd, ss["H"], ss["Q"], en.settings(dict(members=30), ""))
    assert res.lik[20] == 0.0 and np.all(res.filtered[20] == res.predicted[20])


def test_guided_particle_filter_agrees_with_kalman(linear):
    m, Y0 = linear
    e, th, ss, tr, Yd = _linear_problem(m, _pattern(Y0[:30], "gaps"), True)
    H = ss["H"] + 0.01 * np.eye(3)
    exact = en.enkf_filter(tr, Yd, H, ss["Q"], en.settings(dict(members=30), "")).log_likelihood
    ll, _, ess = en.particle_filter(tr, Yd, H, ss["Q"], particles=4000, proposal="guided")
    assert ll == pytest.approx(exact, abs=0.5) and ess > 100
    imp = en.enkf_filter(tr, Yd, H, ss["Q"], en.settings(dict(members=1000, density="importance"), "")).log_likelihood
    assert imp == pytest.approx(exact, abs=0.5)


def test_singular_and_options():
    tr = en.LinearTransition(0.5 * np.eye(2), np.array([[1.0], [1.0]]), np.ones((2, 2)), [0, 1])
    Y = np.zeros((2, 5))
    with pytest.raises(en.EnKFError) as err:                      # two observables, one shock, no measurement error
        en.enkf_filter(tr, Y, np.zeros((2, 2)), np.eye(1), en.settings({}, ""))
    assert err.value.cause == "singular"
    assert np.isfinite(en.enkf_filter(tr, Y, 0.1 * np.eye(2), np.eye(1), en.settings({}, "")).LIK)
    for bad in (dict(members=1), dict(update="x"), dict(draws="x"), dict(density="x"), dict(nothing=1), dict(max_failures=2)):
        with pytest.raises(ValueError):
            en.settings(bad, "")


# ------------------------------------------------------------------------------------- Boehl and Strobel's update
def _tenkf_reference(f, X, Y, H, shocks, pert, rows):
    """econsieve's ``TEnKF.batch_filter`` (MIT, (c) Gregor Boehl), written out member by member."""
    N = X.shape[1]
    I2 = np.eye(N) - np.ones((N, N)) / N
    ll, X = 0.0, X.copy()
    for t in range(len(Y)):
        for i in range(N):
            X[:, i] = f(X[:, i], shocks[t, i])
        Z = X[rows]
        S = np.cov(Z) + H
        ll += multivariate_normal.logpdf(Y[t] - Z.mean(axis=1), np.zeros(len(rows)), S)
        X += (X @ I2) @ (Z @ I2).T @ np.linalg.inv((N - 1) * S) @ (Y[t][:, None] - Z - pert[t].T)
    return ll, X


def test_same_draws_as_boehl_strobel(linear):
    m, Y0 = linear
    e, th, ss, tr, Yd = _linear_problem(m, Y0[:30], True)
    H = ss["H"] + 0.01 * np.eye(3)
    rng = np.random.default_rng(0)
    N, T = 50, Yd.shape[1]
    X0 = tr.initial(en.Draws(en.settings(dict(members=N), "")))
    shocks = rng.standard_normal((T, N, 3)) @ en.cov_root(ss["Q"]).T
    pert = rng.standard_normal((T, N, 3)) @ en.cov_root(H).T
    ll, X = _tenkf_reference(lambda x, u: tr.T @ x + tr.R @ u, X0, Yd.T, H, shocks, pert, tr.obs_rows)
    res = en.enkf_filter(tr, Yd, H, ss["Q"], en.settings(dict(members=N, update="perturbed"), ""), store=True,
                         injected=dict(initial=X0, shocks=shocks.transpose(0, 2, 1), perturbations=pert.transpose(0, 2, 1)))
    assert res.log_likelihood == pytest.approx(ll, abs=1e-9)
    np.testing.assert_allclose(res.store["post"][-1], X, atol=1e-10)


def _econsieve():
    """econsieve's TEnKF without its package (numba, grgrlib): the two helpers it imports are stood in for."""
    grg, lin = types.ModuleType("grgrlib"), types.ModuleType("grgrlib.linalg")
    lin.tinv, lin.nearest_psd, grg.linalg = (lambda a: np.linalg.pinv(a, rcond=1e-10)), (lambda a: a), lin
    pkg, st = types.ModuleType("econ_ref"), types.ModuleType("econ_ref.stats")
    pkg.__path__ = []
    st.logpdf = lambda x, mean, cov: multivariate_normal.logpdf(x, mean, cov)
    saved = {k: sys.modules.get(k) for k in ("grgrlib", "grgrlib.linalg", "econ_ref", "econ_ref.stats")}
    sys.modules.update({"grgrlib": grg, "grgrlib.linalg": lin, "econ_ref": pkg, "econ_ref.stats": st})
    try:
        spec = importlib.util.spec_from_file_location("econ_ref.tenkf", ECONSIEVE)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        for k, v in saved.items():
            sys.modules.pop(k, None) if v is None else sys.modules.__setitem__(k, v)
    return mod.TEnKF


@pytest.mark.skipif(not ECONSIEVE.exists(), reason="PYDYN_ECONSIEVE (econsieve's tenkf.py) not set")
def test_same_numbers_as_econsieve(linear):
    m, Y0 = linear
    e, th, ss, tr, Yd = _linear_problem(m, Y0, True)
    H, Q, N, T = ss["H"] + 0.01 * np.eye(3), ss["Q"], 100, Yd.shape[1]
    f = _econsieve()(N=N, dim_x=tr.dim, dim_z=3, seed=0, fx=lambda x, u: (tr.T @ x + tr.R @ u, False),
                     hx=lambda X: X[:, tr.obs_rows])
    f.R, f.Q = H.copy(), Q.copy()
    X0 = tr.initial(en.Draws(en.settings(dict(members=N), "")))
    draw = f.multivariate
    f.multivariate = lambda mean, cov, size: X0.T.copy() if size == N else np.real(draw(mean=mean, cov=cov, size=size))
    pert = np.real(draw(mean=np.zeros(3), cov=f.R, size=(T, N)))
    shocks = np.real(draw(mean=np.zeros(3), cov=f.Q, size=(T, N)))
    ll = f.batch_filter(Yd.T.copy(), calc_ll=True, store=True)
    res = en.enkf_filter(tr, Yd, H, Q, en.settings(dict(members=N, update="perturbed"), ""), store=True,
                         injected=dict(initial=X0, shocks=shocks.transpose(0, 2, 1), perturbations=pert.transpose(0, 2, 1)))
    assert res.log_likelihood == pytest.approx(ll, abs=1e-9)
    f.rts_smoother()
    np.testing.assert_allclose(en.enkf_smoother(res)[0].mean(axis=2), f.Ss.mean(axis=2), atol=1e-8)


# ------------------------------------------------------------------------------------------------------- OccBin
@pytest.fixture(scope="module")
def nkm(tmp_path_factory):
    m = _load(tmp_path_factory.mktemp("enkf_nkm"), "occest_nkm.mod")
    r = loadmat(REF / "occest_nkm_lik.mat", squeeze_me=True)
    X = np.atleast_2d(r["X"])
    return m, np.atleast_2d(r["data"].T).T, X


def _est(nkm, nobs=120, data=None, **kw):
    m, d, X = nkm
    d = d if data is None else data
    e = OccbinEstimation(m, data={v: d[:, j] for j, v in enumerate(m.varobs)}, nobs=nobs, first_obs=1, **kw)
    return e, (X[:, 0] if X.shape[0] == e.n else X[0])


ENKF = dict(obc_filter="enkf", obc_method="news")


def test_occbin_likelihood_is_deterministic_and_close_to_the_pkf(nkm):
    e, th = _est(nkm, **ENKF)
    a = e.log_likelihood(th)
    assert a == e.log_likelihood(th) and e.last_filter == "ensemble Kalman filter"
    assert e.last_result.failed_members == 0 and 0.1 < e.last_result.binding_share.mean() < 0.5
    p, _ = _est(nkm)
    assert abs(a - p.log_likelihood(th)) < 15                        # measured: 9 (the tails of two periods)
    # differences across parameter vectors converge quickly in the number of members
    b, th2 = _est(nkm, obc_enkf_members=1500, **ENKF)
    t2 = th * 1.03
    assert (e.log_likelihood(t2) - a) == pytest.approx(b.log_likelihood(t2) - b.log_likelihood(th2), abs=0.5)
    assert e.log_posterior(th) == pytest.approx(a + e.log_prior(th))
    lik = e.log_likelihood_contributions(th)
    assert lik.sum() == pytest.approx(a)


def test_occbin_far_from_the_bound_equals_the_kalman_filter(nkm):
    m, d, X = nkm
    # the bound does not bind in the first 30 periods, but some members (5% or so in the worst period) reach it: over 20 seeds the gap is -0.10 (sd 0.05)
    p, th = _est(nkm, nobs=30)
    gaps = []
    for seed in range(5):
        e, _ = _est(nkm, nobs=30, obc_enkf_seed=seed, **ENKF)
        gaps.append(e.log_likelihood(th) - p.log_likelihood(th))
        assert e.last_result.binding_share.max() < 0.1
    assert max(np.abs(gaps)) < 0.3 and abs(np.mean(gaps) + 0.10) < 0.1, gaps


def test_occbin_solver_members_equal_news(nkm):
    a, th = _est(nkm, nobs=45, obc_filter="enkf", obc_enkf_members=40)
    b, _ = _est(nkm, nobs=45, obc_enkf_members=40, **ENKF)
    assert a.obc_method == "occbin"
    assert a.log_likelihood(th) == pytest.approx(b.log_likelihood(th), abs=1e-6)
    assert a.last_result.binding_share.sum() > 0


def test_occbin_missing_data_and_smoother(nkm):
    m, d, X = nkm
    data = d.copy()
    data[::4, 0] = np.nan
    data[50:53] = np.nan
    e, th = _est(nkm, data=data, obc_enkf_members=200, **ENKF)
    assert np.isfinite(e.log_likelihood(th))
    sm = e.smoother(th)
    obs = np.array([m._ie[v] for v in m.varobs])
    miss = np.isnan(data)
    assert np.abs((data - sm.ys[obs] - sm.smoothed[:, obs])[~miss]).max() < 1e-6       # no measurement error
    assert np.all(sm.smoothed_std[:, obs][miss] > 0)
    assert sm.shocks.shape == (120, 3) and sm.piecewise.shape == sm.smoothed.shape
    assert np.abs(sm.piecewise - sm.ys - sm.smoothed).max() < 0.1


def test_occbin_order2_and_updates(nkm):
    for kw in (dict(obc_order=2), dict(obc_order=2, obc_formulation="lcp", obc_enkf_update="perturbed"),
               dict(obc_enkf_rotation=True), dict(obc_enkf_burnin=10)):
        e, th = _est(nkm, nobs=60, obc_enkf_members=100, **ENKF, **kw)
        assert np.isfinite(e.log_likelihood(th)), (kw, e.last_info)


def test_occbin_options_and_refusals(nkm, tmp_path):
    with pytest.raises(ValueError):
        _est(nkm, obc_enkf_members=100)
    with pytest.raises(ValueError):
        _est(nkm, obc_order=2)
    with pytest.raises(NotImplementedError):
        _est(nkm, obc_order=3, **ENKF)
    with pytest.raises(ValueError):
        _est(nkm, obc_filter="other")
    e, th = _est(nkm, obc_filter="piecewise_kalman")
    assert e.uses_piecewise_kalman_filter()
    e, th = _est(nkm, obc_filter="inversion")
    assert e.uses_inversion_filter()
    src = (REF / "occest_nkm.mod").read_text().replace(
        "estimation(datafile", "options_.occbin.obc_filter = 'enkf';\noptions_.occbin.obc_method = 'news';\n"
        "options_.occbin.obc_enkf_members = 64;\noptions_.occbin.obc_order = 2;\nestimation(datafile")
    (tmp_path / "nat.mod").write_text(src)
    m = pydyn.Model(pydyn.run_preprocessor(tmp_path / "nat.mod"))
    n, th = _est((m, nkm[1], nkm[2]))
    assert n.obc_filter == "enkf" and n.enkf_options["members"] == 64 and n.obc_order == 2
    ll = n.log_likelihood(th)
    assert np.isfinite(ll), (ll, n.last_info, list(th))


def test_occbin_failed_members_reject_the_point(nkm):
    e, th = _est(nkm, nobs=60, obc_enkf_members=50, **ENKF)
    from pydyn import enkf_estimation as ee
    tr, Y, H, Q, ob = ee.occbin_problem(e, th)
    from pydyn.obc import OBCError
    real = tr._advance

    def flaky(X, U):
        if np.any(U[0] > 2.0):
            raise OBCError("test failure", "no_solution")
        return real(X, U)
    tr._advance = flaky
    with pytest.raises(en.EnKFError) as err:
        en.enkf_filter(tr, Y, H, Q, en.settings(dict(members=50, max_failures=0.0), ""), obs_rows=tr.obs_rows_of(e._obs_decl))
    assert err.value.cause == "solve_failure"
    res = en.enkf_filter(tr, Y, H, Q, en.settings(dict(members=50, max_failures=0.5), ""),
                         obs_rows=tr.obs_rows_of(e._obs_decl))
    assert res.failed_members > 0 and np.isfinite(res.LIK)


# ------------------------------------------------------------------------------------- second order, no constraint
needs_korder = pytest.mark.skipif(not (ROOT / "korder" / "libpydyn_korder.so").exists()
                                  and not os.environ.get("PYDYN_KORDER_LIB"), reason="k-order library not built")


@needs_korder
def test_second_order_smooth_model(tmp_path):
    m = _load(tmp_path, "nl_rbc.mod")
    shutil.copy(REF / "nl_rbc_data.m", tmp_path)
    table = estimation.read_m_data(tmp_path / "nl_rbc_data.m")
    Y = np.column_stack([table[v] for v in m.varobs]).astype(float)[:50]
    data = {v: Y[:, j] for j, v in enumerate(m.varobs)}
    e = NonlinearEstimation(m, data=data, nobs=50, first_obs=1, filter_algorithm="enkf")
    th = np.array(e.x0)
    for v in m.varobs:
        th[list(e.names).index(f"stderr {v}")] = 0.01
    # data simulated from the model (the file's data have periods in the far tail, where particle filters do not converge)
    from pydyn import enkf_estimation as ee
    tr, _, H, Q, ys = ee.smooth_problem(e, th)
    obs = np.array([m._ie[v] for v in m.varobs])
    rng = np.random.default_rng(0)
    x = tr.initial(en.Draws(en.settings(dict(members=20), "")))[:, :1]
    Y = np.empty((50, 3))
    for t in range(50):
        x, _ = tr.step(x, en.cov_root(Q) @ rng.standard_normal((1, 1)))
        Y[t] = tr.total(x)[obs, 0] + ys[obs] + 0.01 * rng.standard_normal(3)
    data = {v: Y[:, j] for j, v in enumerate(m.varobs)}
    e = NonlinearEstimation(m, data=data, nobs=50, first_obs=1, filter_algorithm="enkf")
    a = e.log_likelihood(th)
    assert a == e.log_likelihood(th)
    # reference: a guided particle filter on the same transition (not Dynare's nlkf / gf, which are inaccurate with
    # measurement error of this size)
    tr, Yd, H, Q, _ = ee.smooth_problem(e, th)
    ref, _, ess = en.particle_filter(tr, Yd, H, Q, particles=4000, proposal="guided")
    assert a == pytest.approx(ref, abs=5.0), (a, ref, ess)          # measured: 3 at 4,000 particles
    sm = e.smoother(th)
    assert sm.smoothed.shape == (50, m.n_endo) and np.abs(sm.measurement_errors).max() < 0.1
    miss = Y.copy()
    miss[::3, 1] = np.nan
    miss[7] = np.nan
    f = NonlinearEstimation(m, data={v: miss[:, j] for j, v in enumerate(m.varobs)}, nobs=50, first_obs=1,
                            filter_algorithm="enkf", enkf_members=100)
    assert np.isfinite(f.log_likelihood(th)) and f.log_likelihood_contributions(th)[7] == 0
    g = NonlinearEstimation(m, data={v: miss[:, j] for j, v in enumerate(m.varobs)}, nobs=50, first_obs=1,
                            filter_algorithm="nlkf")             # pydyn's other filters accept gaps too
    assert np.isfinite(g.log_likelihood(th))
    with pytest.raises(ValueError):
        NonlinearEstimation(m, data=data, nobs=50, first_obs=1, enkf_members=10)


@pytest.mark.parametrize("order", [1, 2])
def test_occbin_likelihood_is_continuous_in_the_parameters(nkm, order):
    """The orthogonal draws must not magnify rounding: at order 2 an orthogonalisation against every carried row once
    gave likelihoods that differed by 1 between processes at the same parameters."""
    e, th = _est(nkm, obc_enkf_members=64, obc_order=order, obc_enkf_max_failures=0.5, **ENKF)
    a = e.log_likelihood(th)
    assert abs(e.log_likelihood(th * (1 + 1e-9)) - a) < 1e-4


def test_occbin_clip_leaves_ordinary_ensembles_alone(nkm):
    e, th = _est(nkm, nobs=60, obc_enkf_members=100, **ENKF)
    f, _ = _est(nkm, nobs=60, obc_enkf_members=100, obc_enkf_clip=50.0, **ENKF)
    assert f.log_likelihood(th) == pytest.approx(e.log_likelihood(th), rel=1e-10)         # (with clip: the Python loop, whose sums have another order)
    g, _ = _est(nkm, nobs=60, obc_enkf_members=100, obc_enkf_clip=3.0, **ENKF)
    assert np.isfinite(g.log_likelihood(th))


def test_smoother_option_with_smooth_enkf_warns(tmp_path):
    """dynare() has no route for the ensemble smoother: the option must not be dropped silently."""
    import re
    from pydyn.results import dynare
    src = (REF / "nl_rbc.mod").read_text()
    src = re.sub(r"\n\s*estimation\s*\(.*?\).*?;", "", src, flags=re.S)
    (tmp_path / "s.mod").write_text(src + "\nestimation(order=2,datafile=nl_rbc_data,first_obs=1,nobs=10,filter_algorithm=enkf,smoother,"
                                          "mode_compute=0,cova_compute=0,mh_replic=0,nograph);\n")
    shutil.copy(REF / "nl_rbc_data.m", tmp_path)
    with pytest.warns(UserWarning, match="smoother option does nothing with filter_algorithm=enkf"):
        dynare(tmp_path / "s.mod")


@pytest.mark.parametrize("update", ["sqrt", "perturbed"])
def test_second_order_likelihood_only(tmp_path, update):
    """The likelihood alone carries the states and the observed variables: the densities, and the means asked for later, are those of the full run."""
    rng = np.random.default_rng(4)
    n, ns, ne, p = 9, 4, 3, 2
    gx = rng.normal(size=(n, ns)) * 0.3
    A = [rng.normal(size=(n, k)) * 0.05 for k in (ns * ns, ns * ne, ne * ne)]
    A[0] = (A[0].reshape(n, ns, ns) + A[0].reshape(n, ns, ns).transpose(0, 2, 1)).reshape(n, -1)
    A[1][:, [1, 5]] = 0
    ist = np.array([2, 3, 4, 5])
    P0 = np.eye(ns)
    for _ in range(200):
        P0 = gx[ist] @ P0 @ gx[ist].T + 0.1 * np.eye(ns)
    t = en.SecondOrderTransition(gx, rng.normal(size=(n, ne)), A[0], A[1], A[2], 0.01 * np.ones(n), ist, rng.permutation(n), np.eye(ne), [7, 1], P0, burnin=20)
    Y = rng.normal(size=(p, 30))
    Y[0, 4] = Y[1, 9] = np.nan
    Y[:, 12] = np.nan
    s = en.settings({"enkf_members": 60, "enkf_update": update, "enkf_rotation": update == "sqrt"}, "enkf_")
    for path in (None, [(t, np.eye(ne) * (1 + k % 3)) for k in range(30)]):
        a = en.enkf_filter(t, Y, 0.1 * np.eye(p), np.eye(ne), s, path=path)
        b = en.enkf_filter(t, Y, 0.1 * np.eye(p), np.eye(ne), s, path=path, means=False)
        assert (type(b) is en._Lean) == (update == "sqrt")          # (the perturbations are orthogonal to every carried row)
        np.testing.assert_allclose(b.lik, a.lik, rtol=1e-9)
        np.testing.assert_array_equal(b.filtered, a.filtered)


def test_cov_root_does_not_depend_on_the_units():
    """A singular covariance matrix, some variables in units 1e6 times smaller: the draws are those of the first units, times the factor."""
    rng = np.random.default_rng(4)
    A = rng.normal(size=(7, 4)) * np.array([1, 1, 1, 1, 0.1, 10, 1])[:, None]
    S, by = A @ A.T, np.array([1, 1e6, 1, 1e-6, 1, 1e5, 1])
    R, Rs = en.cov_root(S), en.cov_root(S * np.outer(by, by))
    np.testing.assert_allclose(R @ R.T, S, atol=1e-12 * np.abs(S).max())
    np.testing.assert_allclose(Rs / by[:, None], R, atol=1e-6 * np.abs(R).max())       # (singular: the root of a rounding error)
    z = rng.standard_normal((7, 50))
    np.testing.assert_allclose((Rs @ z) / by[:, None], R @ z, atol=1e-5 * np.abs(R).max())
    S[2] = S[:, 2] = 0
    assert np.isfinite(en.cov_root(S)).all() and not en.cov_root(S)[2].any()
