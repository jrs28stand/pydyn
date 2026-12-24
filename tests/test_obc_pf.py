"""The particle filter with a regime-by-regime proposal (pydyn.obc_pf, docs/OBC_PARTICLE.md).

The reference is exact: in ``nk_occ.mod`` (one shock) the observables are a function of the exogenous state alone, so the
likelihood at orders 1 and 2 with the bound is a sequence of one-dimensional integrals, computed here on a grid.
"""
import os
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest
from scipy.io import loadmat

import pydyn
from pydyn import enkf as en
from pydyn.estimation import EstimationError
from pydyn.obc import OBCError
from pydyn.obc_irf import build_engine
from pydyn.obc_pf import _Local, regime_particle_filter
from pydyn.occbin import Occbin
from pydyn.occbin_estimation import OccbinEstimation

ROOT = Path(__file__).resolve().parent.parent
REF = Path(os.environ.get("PYDYN_REF", str(ROOT / "reference")))
pytestmark = pytest.mark.filterwarnings("ignore")
RHO, Q1 = 0.8, np.eye(1)


def _load(tmp, path):
    shutil.copy(path, tmp / Path(path).name)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pydyn.Model(pydyn.run_preprocessor(tmp / Path(path).name))


@pytest.fixture(scope="module")
def nk(tmp_path_factory):
    m = _load(tmp_path_factory.mktemp("pf_nk"), REF / "dynareobc_octave" / "nk_occ.mod")
    p0, names = np.array(Occbin(m).params, float), list(m.param_names)

    def make(sig=0.006, order=2, form="auto", obs=("c", "pi")):
        p = p0.copy()
        p[names.index("sig")] = sig
        tr = en.EngineTransition(build_engine(Occbin(m, p), dict(obc_method="news", obc_order=order, obc_formulation=form)))
        return tr, tr.obs_rows_of([m._ie[v] for v in obs])
    return make


def _simulate(tr, rows, seed, T, me, burn=50):
    rng = np.random.default_rng(seed)
    X, Y, B = np.zeros((tr.dim, 1)), [], []
    for t in range(burn + T):
        X, _ = tr.step(X, rng.standard_normal((1, 1)))
        if t >= burn:
            Y.append(X[rows, 0])
            B.append(tr.binding[0, 0])
    Y = np.array(Y).T
    R = np.diag(me * Y.var(axis=1))
    return Y + np.sqrt(np.diag(R))[:, None] * rng.standard_normal(Y.shape), R, np.array(B)


def _exact(tr, rows, Y, R, sig, G=2001, width=8):
    sda = sig / np.sqrt(1 - RHO ** 2)
    a = np.linspace(-width, width, G) * sda
    d = a[1] - a[0]
    g = tr.step(np.zeros((tr.dim, G)), (a / sig)[None])[0][rows]                 # observables as a function of a_t
    f = np.exp(-0.5 * (a / sda) ** 2) / sda / np.sqrt(2 * np.pi)
    K = np.exp(-0.5 * ((a[:, None] - RHO * a[None]) / sig) ** 2) / sig / np.sqrt(2 * np.pi) * d
    ll = 0.0
    for y in Y.T:
        f, o = K @ f, np.isfinite(y)
        if o.any():
            v = np.diag(R)[o]
            lp = -0.5 * ((y[o][:, None] - g[o]) ** 2 / v[:, None]).sum(axis=0) - 0.5 * np.log(2 * np.pi * v).sum()
            mx = lp.max()
            f = f * np.exp(lp - mx)
            z = f.sum() * d
            f, ll = f / z, ll + mx + np.log(z)
    return ll


@pytest.mark.parametrize("order,form", [(1, "lcp"), (2, "lcp"), (2, "regime")])
def test_derivatives_of_the_active_set(nk, order, form):
    tr, rows = nk(order=order, form=form, obs=("c", "pi", "R"))
    rng = np.random.default_rng(0)
    X = tr.step(np.zeros((tr.dim, 200)), 2 * rng.standard_normal((1, 200)))[0]
    loc = _Local(tr, rows, Q1)
    loc.prepare(X)
    z, ix, e = 1.5 * rng.standard_normal((1, 200)), np.arange(200), 1e-6
    h, J, fl, c, b, ok = loc(ix, z)
    np.testing.assert_allclose(h, tr.step(X, z)[0][rows], atol=1e-14)
    assert ok.all() and (c > 0).all() and 0.1 < fl.mean() < 0.9
    up, dn = loc(ix, z + e), loc(ix, z - e)
    same = (up[2] == fl) & (dn[2] == fl)
    err = np.abs((up[0] - dn[0]) / (2 * e) - J[:, :, 0].T).max(axis=0)[same]
    assert np.median(err) < 1e-9 and np.mean(err < 1e-7) > 0.95                 # the rest straddle a change of spell length
    err = np.abs((up[3] - dn[3]) / (2 * e) - b[:, 0])[same]
    assert np.mean(err < 1e-7) > 0.95


@pytest.mark.parametrize("order", [1, 2])
def test_equals_the_exact_likelihood_with_the_bound(nk, order):
    tr, rows = nk(order=order)
    Y, R, B = _simulate(tr, rows, 4, 80, 0.01)
    assert 0.1 < B.mean() < 0.6
    L = _exact(tr, rows, Y, R, 0.006)
    r = [regime_particle_filter(tr, Y, R, Q1, 500, s, obs_rows=rows) for s in range(4)]
    assert np.abs(np.mean([a.log_likelihood for a in r]) - L) < 0.4             # sd of one run about 0.2
    assert min(a.ess.min() for a in r) > 250
    Z = Y.copy()
    Z[np.random.default_rng(1).random(Y.shape) < 0.3] = np.nan
    Z[:, 20:24] = np.nan
    L = _exact(tr, rows, Z, R, 0.006)
    r = [regime_particle_filter(tr, Z, R, Q1, 500, s, obs_rows=rows) for s in range(4)]
    assert np.abs(np.mean([a.log_likelihood for a in r]) - L) < 0.5
    assert np.all(r[0].lik[20:24] == 0)


def test_unbiased_with_few_particles(nk):
    tr, rows = nk()
    Y, R, B = _simulate(tr, rows, 4, 80, 0.01)
    t0 = max(int(np.flatnonzero(B)[0]) - 1, 0)
    Y = Y[:, t0:t0 + 4]
    L = _exact(tr, rows, Y, R, 0.006)
    r = np.exp([regime_particle_filter(tr, Y, R, Q1, 20, s, obs_rows=rows).log_likelihood - L for s in range(200)])
    assert abs(r.mean() - 1) < 4 * r.std() / np.sqrt(200) and r.std() < 0.6


def test_optimal_proposal_without_the_bound(nk):
    """Order 1, never binding: the Gaussian proposal is the conditionally optimal one, so every weight is equal."""
    tr, rows = nk(sig=0.0004, order=1)
    Y, R, B = _simulate(tr, rows, 1, 60, 0.05)
    assert not B.any()
    r = regime_particle_filter(tr, Y, R, Q1, 400, 0, obs_rows=rows, dof=np.inf, scale=1.0, defensive=0.0, blind=0.0)
    np.testing.assert_allclose(r.ess, 400, rtol=1e-6)
    h = tr.h
    inv = np.argsort(h.ov)[rows - 2 * tr.n]
    F, G, Z, Zu, P, a, ll = h.ghxs, h.ghus, h.ghx[inv], h.ghu[inv], tr.P0s, np.zeros(1), 0.0
    for y in Y.T:                                                                # exact Kalman filter
        S, C, v = Z @ P @ Z.T + Zu @ Zu.T + R, F @ P @ Z.T + G @ Zu.T, y - Z @ a
        ll += -0.5 * (v @ np.linalg.solve(S, v) + np.linalg.slogdet(2 * np.pi * S)[1])
        a, P = F @ a + C @ np.linalg.solve(S, v), F @ P @ F.T + G @ G.T - C @ np.linalg.solve(S, C.T)
    assert r.log_likelihood == pytest.approx(ll, abs=0.3)


def test_draws_without_a_solution_have_weight_zero(nk, monkeypatch):
    tr, rows = nk()
    Y, R, B = _simulate(tr, rows, 4, 20, 0.05)
    real = tr.eng.solve

    def flaky(y1, y2, y3, o, prev, U, *a):
        if np.any(U[0] < -0.5):
            raise OBCError("test failure", "no_solution")
        return real(y1, y2, y3, o, prev, U, *a)
    monkeypatch.setattr(tr.eng, "solve", flaky)
    r = regime_particle_filter(tr, Y, R, Q1, 200, 0, obs_rows=rows)
    assert r.failed_members > 0 and r.failed_periods and np.isfinite(r.log_likelihood)


# ------------------------------------------------------------------------------------------------ OccbinEstimation
@pytest.fixture(scope="module")
def nkm(tmp_path_factory):
    m = _load(tmp_path_factory.mktemp("pf_nkm"), REF / "occest_nkm.mod")
    r = loadmat(REF / "occest_nkm_lik.mat", squeeze_me=True)
    return m, np.atleast_2d(r["data"].T).T, np.atleast_2d(r["X"])


def _est(nkm, nobs=60, data=None, me=0.05, model=None, **kw):
    m, d, X = nkm
    d = d if data is None else data
    e = OccbinEstimation(model or m, data={v: d[:, j] for j, v in enumerate(m.varobs)}, nobs=nobs, first_obs=1, **kw)
    e._H0 = np.diag(me * np.nanvar(d, axis=0))
    return e, (X[:, 0] if X.shape[0] == e.n else X[0])


PF = dict(obc_filter="particle", obc_method="news", obc_pf_particles=200)


def test_estimation_likelihood(nkm):
    e, th = _est(nkm, obc_order=2, **PF)
    a = e.log_likelihood(th)
    assert a == e.log_likelihood(th) and e.last_filter == "particle filter"
    assert e.last_result.ess.min() > 80 and e.last_result.binding_share.max() > 0.9
    assert e.log_likelihood_contributions(th).sum() == pytest.approx(a)
    b, _ = _est(nkm, obc_order=2, **dict(PF, obc_pf_particles=800, obc_pf_seed=3))
    assert b.log_likelihood(th) == pytest.approx(a, abs=2.0)
    d = nkm[1].copy()
    d[::4, 0] = np.nan
    d[30:33] = np.nan
    g, _ = _est(nkm, data=d, obc_order=2, obc_formulation="lcp", **PF)
    assert np.isfinite(g.log_likelihood(th)) and np.all(g.last_result.lik[30:33] == 0)


def test_options_and_refusals(nkm, tmp_path):
    e, th = _est(nkm, me=0.0, **PF)
    with pytest.raises(EstimationError, match="measurement error"):
        e.log_likelihood(th)
    with pytest.raises(NotImplementedError, match="smoother"):
        e.smoother(th)
    for kw, exc in ((dict(obc_method="occbin"), ValueError), (dict(obc_order=3), NotImplementedError),
                    (dict(obc_pf_nothing=1), ValueError), (dict(obc_pf_particles=0), ValueError),
                    (dict(obc_enkf_members=10), ValueError)):
        with pytest.raises(exc):
            _est(nkm, **dict(PF, **kw))
    with pytest.raises(ValueError):
        _est(nkm, obc_pf_particles=100)
    src = (REF / "occest_nkm.mod").read_text().replace(
        "estimation(datafile", "options_.occbin.obc_filter = 'particle';\noptions_.occbin.obc_method = 'news';\n"
        "options_.occbin.obc_pf_particles = 64;\noptions_.occbin.obc_order = 2;\nestimation(datafile")
    (tmp_path / "nat.mod").write_text(src)
    m = pydyn.Model(pydyn.run_preprocessor(tmp_path / "nat.mod"))
    n, th = _est(nkm, model=m)
    assert n.obc_filter == "particle" and n.pf_options["particles"] == 64 and n.obc_order == 2
    assert np.isfinite(n.log_likelihood(th)), n.last_info
    m.occbin_constraints.append(m.occbin_constraints[0])
    with pytest.raises(NotImplementedError, match="one occasionally binding"):
        _est(nkm, model=m)


def test_search_starts_closer_when_its_start_has_no_solution(nkm):
    """NKM, bound binding often (data simulated in soak/recovery): in period 19 the shocks that fit the data without the bound
    have no model solution. The search gave up there, and the likelihood had a standard deviation of 3 over seeds."""
    from pydyn.enkf_estimation import occbin_problem
    f = loadmat(Path(__file__).parent / "data" / "pf_guide_nkm.mat")
    e, _ = _est(nkm, obc_order=1, obc_formulation="lcp", **PF)
    tr, _Y, _H, Q, _ob = occbin_problem(e, f["theta"].ravel())
    r = [regime_particle_filter(tr, f["Y"], f["R"], Q, 400, s, obs_rows=tr.obs_rows_of(e._obs_decl)) for s in range(4)]
    assert max(x.unguided.max() for x in r) == 0 and min(x.ess.min() for x in r) > 0.3 * 400
    assert np.std([x.log_likelihood for x in r]) < 0.6


def test_average_of_independent_filters(nk):
    from pydyn.obc_pf import average_filters, filter_seeds
    tr, rows = nk()
    Y, R, B = _simulate(tr, rows, 4, 30, 0.05)
    Y[:, 10] = np.nan
    rs = [regime_particle_filter(tr, Y, R, Q1, 100, s, obs_rows=rows) for s in filter_seeds(3, 4)]
    ll = np.array([r.log_likelihood for r in rs])
    a = average_filters(rs)
    assert a.log_likelihood == pytest.approx(np.log(np.mean(np.exp(ll - ll.max()))) + ll.max(), abs=1e-10)
    np.testing.assert_allclose(a.filters, ll)
    first = [r.lik[0] for r in rs]
    assert a.lik[0] == pytest.approx(np.log(np.mean(np.exp(first))), abs=1e-10)        # the density of period 1: the plain mean
    one = average_filters(rs[:1])
    np.testing.assert_allclose(one.lik, rs[0].lik, atol=1e-10)
    np.testing.assert_allclose(one.filtered, rs[0].filtered, atol=1e-10)
    np.testing.assert_allclose(one.ess, rs[0].ess, rtol=1e-10)
    # a filter without a value counts as zero, a collapsed one as nothing
    b = average_filters(rs + [None])
    assert b.log_likelihood == pytest.approx(a.log_likelihood + np.log(4 / 5), abs=1e-10)
    # the presample is left out of the sum but not of the weights
    assert average_filters(rs, presample=5).log_likelihood == pytest.approx(a.lik[5:].sum(), abs=1e-10)


def test_filters_option_in_the_estimation(nkm):
    from pydyn.obc_pf import filter_seeds
    e, th = _est(nkm, nobs=40, obc_order=2, obc_pf_filters=3, **PF)
    a = e.log_likelihood(th)
    assert a == e.log_likelihood(th) and e.last_result.filters.size == 3
    each = [_est(nkm, nobs=40, obc_order=2, obc_pf_seed=s, **PF)[0].log_likelihood(th) for s in filter_seeds(0, 3)]
    np.testing.assert_allclose(e.last_result.filters, each)
    assert a == pytest.approx(np.log(np.mean(np.exp(np.array(each) - max(each)))) + max(each), abs=1e-9)
    assert e.log_likelihood_contributions(th).sum() == pytest.approx(a)
    with pytest.raises(ValueError, match="obc_pf_filters"):
        _est(nkm, obc_order=2, obc_pf_filters=0, **PF)


def test_warning_when_the_filter_has_lost_the_state(nk):
    from pydyn.obc_pf import lost_from
    tr, rows = nk()
    Y, R, B = _simulate(tr, rows, 4, 40, 0.05)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        r = regime_particle_filter(tr, Y, R, Q1, 200, 0, obs_rows=rows)
    assert lost_from(r) is None and 0.3 < r.shock_size.mean() < 2
    bad = Y.copy()
    bad[:, 15:30] += 0.02 * (-1.0) ** np.arange(15)                                   # far outside what the model can do
    with pytest.warns(RuntimeWarning, match="lost the state"):
        r = regime_particle_filter(tr, bad, R, Q1, 200, 0, obs_rows=rows)
    assert 6 <= lost_from(r) <= 31
