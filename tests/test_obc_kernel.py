"""``_ckernels/obc.c`` (pydyn.obc_kernel, default mode) against the Python code (``PYDYN_REGROUP=0``): the linear complementarity problems and
regime guesses of many columns, the search of the particle filter and its likelihood, the ensemble filter, simulations at orders 1 and 2.
The iterations are the same, so are the regimes and failures; the results agree to rounding."""
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest
from scipy.io import loadmat

import pydyn
from pydyn import _ckernel as _ck
from pydyn import enkf as en
from pydyn import enkf_estimation as ee
from pydyn import obc_kernel as ok
from pydyn import obc_pf
from pydyn.obc import solve_active_set, solve_active_set_batch
from pydyn.obc_ho import HigherOrderNews
from pydyn.occbin import Occbin
from pydyn.occbin_estimation import OccbinEstimation

REF = Path(__file__).resolve().parent.parent / "reference"
pytestmark = pytest.mark.skipif(_ck.lib() is None, reason="no compiled kernels")


@pytest.fixture
def regroup(monkeypatch):
    return lambda on: monkeypatch.setenv("PYDYN_REGROUP", str(int(on)))


@pytest.fixture(scope="module")
def nkm(tmp_path_factory):
    d = tmp_path_factory.mktemp("obc_kernel")
    shutil.copy(REF / "occest_nkm.mod", d)
    m = pydyn.Model(pydyn.run_preprocessor(d / "occest_nkm.mod", extra_args=("output=third",)))
    r = loadmat(REF / "occest_nkm_lik.mat", squeeze_me=True)
    X = np.atleast_2d(r["X"])
    return m, r["data"], (X if X.shape[0] == 9 else X.T)[:, 0]


def _transition(nkm, order, form):
    m, data, th = nkm
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        e = OccbinEstimation(m, data={v: data[:, j] for j, v in enumerate(m.varobs)}, nobs=len(data), first_obs=1, obc_filter="enkf",
                             obc_method="news", obc_formulation=form, obc_order=order)
        tr, Y, _H, Q, _ob = ee.occbin_problem(e, th)
    return tr, Y, np.diag(.01 * Y.var(axis=1)), Q, tr.obs_rows_of(e._obs_decl)


def test_complementarity_problems(regroup):
    """Random problems of one and two words of wedges: the solutions, and the failures, of the scalar routine."""
    regroup(True)
    if ok.library() is None:
        pytest.skip("no compiled kernels")
    rng = np.random.default_rng(0)
    n_ok = n_bad = 0
    for n, extra, shift in ((6, 3, 1.0), (40, 40, 1.0), (40, 0, .3), (90, 20, 1.0)):
        A = rng.standard_normal((n + extra, n)) / np.sqrt(n)
        M = .6 * A
        M[:n] += shift * np.eye(n)
        M[2:4, :n // 2] = M[1:2, :n // 2] if shift < 1 else M[2:4, :n // 2]          # nearly dependent rows: singular blocks
        Q = rng.standard_normal((n + extra, 300)) + rng.choice([.5, 1.5, 3.0], 300)
        Q[:, 0], Q[0, 1] = np.abs(Q[:, 0]), np.nan
        Y, good = solve_active_set_batch(M, Q, n, cache={})
        for j in range(Q.shape[1]):
            y = solve_active_set(M, Q[:, j], n) if np.isfinite(Q[:, j]).all() else None
            assert good[j] == (y is not None), (n, j)
            if good[j]:
                np.testing.assert_allclose(Y[:, j], y, atol=1e-9 * max(1, np.abs(y).max()))
        n_ok += good.sum()
        n_bad += (~good).sum()
    assert n_ok > 300 and n_bad > 10


def test_regime_guesses(nkm, regroup):
    h = HigherOrderNews(nkm[0], order=2, obc_formulation="regime")
    rng, N, k = np.random.default_rng(1), h.N, len(h.rb._cv)
    pa = .02 * rng.standard_normal((200, 1)) * .8 ** np.arange(h.nws) + .003
    pY = .02 * rng.standard_normal((200, 1, k)) * (.8 ** np.arange(N))[None, :, None]
    regroup(False)
    W0, ok0 = h._guess_verify_many(pa, pY)
    regroup(True)
    if ok.regime(h.rb) is None:
        pytest.skip("no compiled kernels")
    W1, ok1 = h._guess_verify_many(pa, pY)
    assert np.array_equal(ok0, ok1) and ok0.any() and (W0[ok0] != 0).any()
    np.testing.assert_allclose(W1[ok0], W0[ok0], atol=1e-10 * max(1, np.abs(W0[ok0]).max()))


@pytest.mark.parametrize("order,form", [(1, "lcp"), (2, "lcp"), (2, "regime")])
def test_search_of_the_particle_filter(nkm, regroup, order, form):
    """The evidence, mean and covariance of both sides for particles near the bound, and the shocks drawn from them."""
    tr, Y, H, Q, rows = _transition(nkm, order, form)
    N = 150
    B = en._shock_basis(np.diag(np.sqrt(np.diag(Q))))
    X = tr.initial(en.Draws(en.settings(dict(members=N, draws="random", moment_matching=False), "")))
    Li = np.linalg.inv(np.linalg.cholesky(H))
    out = []
    for g in (False, True):
        regroup(g)
        loc = obc_pf._Local(tr, rows, B)
        loc.prepare(X)
        assert (loc.search is not None) == g or ok.library() is None
        got = [obc_pf._sides(loc, Y[:, t], Li, 10, N=N) for t in (3, 40, 90)]
        out.append((got, loc.nsolve))
    assert out[0][1] == out[1][1]                                  # as many model solutions
    both = 0
    for (z0, m0, c0), (z1, m1, c1) in zip(out[0][0], out[1][0]):
        assert np.array_equal(np.isfinite(z0), np.isfinite(z1))
        f = np.isfinite(z0)
        both += f.all(axis=1).sum()
        np.testing.assert_allclose(z1[f], z0[f], rtol=1e-8, atol=1e-7)
        np.testing.assert_allclose(m1[f], m0[f], atol=1e-7)
        np.testing.assert_allclose(c1[f], c0[f], atol=1e-7)
    assert both > 0
    z, mean, cov = out[0][0][1]
    rng = np.random.default_rng(3)
    mix = rng.dirichlet(np.ones(3), N)
    mix[0] = (0, 0, 1)
    args = (rng.integers(0, N, N), rng.integers(0, 3, N), mean, cov, mix, 1.1)
    eta, chi = rng.standard_normal((B.shape[1], N)), rng.chisquare(8, N) / 8
    for dof in (8.0, np.inf):
        want = obc_pf._draw(*args, dof, eta, chi)
        for a, b in zip(ok.draw(*args, dof, eta, chi), want):
            np.testing.assert_allclose(a, b, rtol=1e-11, atol=1e-11)


@pytest.mark.parametrize("order,form", [(1, "lcp"), (2, "lcp"), (2, "regime")])
def test_likelihood_of_the_simulated_filters(nkm, regroup, order, form):
    tr, Y, H, Q, rows = _transition(nkm, order, form)
    Y = Y[:, :60].copy()
    Y[0, 5:9] = Y[:, 20] = np.nan
    run = dict(particle=lambda: obc_pf.regime_particle_filter(tr, Y, H, Q, 150, 2, obs_rows=rows),
               **{d: (lambda d=d: en.enkf_filter(tr, Y, H, Q, en.settings(dict(members=100, density=d), ""), obs_rows=rows)) for d in en.DENSITIES})
    for name, f in run.items():
        got = []
        for g in (False, True):
            regroup(g)
            got.append(f())
        a, b = got
        assert abs(a.log_likelihood - b.log_likelihood) < 1e-8, name        # finite differences over a step of 1e-4 with 'importance'
        assert a.failed_members == b.failed_members and np.array_equal(a.failed_periods, b.failed_periods)
        np.testing.assert_allclose(a.filtered, b.filtered, atol=1e-9)
        np.testing.assert_allclose(a.binding_share, b.binding_share, atol=1e-9)


@pytest.mark.parametrize("order", [1, 2, 3])
@pytest.mark.parametrize("form", ["lcp", "regime"])
def test_simulation(nkm, regroup, order, form):
    m = nkm[0]
    ob = Occbin(m)
    sh = np.random.default_rng(5).standard_normal((300, m.n_exo)) * np.sqrt(np.diag(m.Sigma_e)) * 1.5
    got = []
    for g in (False, True):
        regroup(g)
        ob.__dict__.pop("_news_ho", None)
        h = HigherOrderNews(m, order=order, obc_formulation=form, params=ob.params)
        got.append((h.simulate(sh), ob.simulate(sh, periods=300, obc_method="news", obc_order=max(order, 2), obc_formulation=form)))
    (a, ra), (b, rb) = got
    assert (a["wedges"] != 0).any(axis=1).sum() > 30
    for k in ("with_bound", "without_bound", "wedges"):
        np.testing.assert_allclose(a[k], b[k], atol=1e-10, err_msg=k)
    if form == "regime":
        assert a["solver"] == b["solver"] and all(np.array_equal(x, y) for x, y in zip(a["regimes"], b["regimes"]))
    assert ra.regime_history == rb.regime_history
    np.testing.assert_allclose(ra.piecewise, rb.piecewise, atol=1e-10)


@pytest.mark.parametrize("form", ["lcp", "regime"])
def test_inversion_filter_with_the_news_solver(nkm, regroup, form):
    m, data, th = nkm
    data = np.array(data, float)
    data[7, 1] = data[30, :2] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        e = OccbinEstimation(m, data={v: data[:, j] for j, v in enumerate(m.varobs)}, nobs=len(data), first_obs=1, obc_method="news",
                             obc_formulation=form, occbin={"likelihood_inversion_filter": True})
    rng, done = np.random.default_rng(1), 0
    for i in range(8):
        x = th * (1 + (.03 if i % 2 else .25) * rng.standard_normal(th.size))
        got = []
        for g in (False, True):
            regroup(g)
            e.last_result = None
            got.append((e.log_posterior(x), e.last_result, e.last_info, e.last_failure))
        a, b = got
        assert np.isfinite(a[0]) == np.isfinite(b[0]) and a[2] == b[2] and a[3] == b[3]
        if np.isfinite(a[0]):
            done += 1
            assert a[0] == pytest.approx(b[0], rel=1e-11)
            assert a[1].regime_history == b[1].regime_history
            for f in ("filtered_errs", "resids", "Emat", "stateval"):
                np.testing.assert_allclose(getattr(a[1], f), getattr(b[1], f), atol=1e-8 if f != "Emat" else 1e-6)
    assert 4 <= done < 8


@pytest.mark.parametrize("form", ["lcp", "regime"])
def test_first_order_news_simulation(nkm, regroup, form):
    """``NewsOBC.simulate`` and ``RegimeOBC.simulate``: paths, regimes, solvers used; a horizon so short that spells reach its end, and one that
    is rebuilt for a long path after the last shock."""
    m = nkm[0]
    sd = np.sqrt(np.diag(np.array(m.Sigma_e, float)))
    failed = 0
    for seed, (horizon, S, periods, scale) in enumerate(((40, 300, 330, 1.5), (40, 1, 150, 3.0), (6, 40, 40, 2.0), (6, 40, 40, 1.0), (4, 25, 40, 2.5))):
        sh = np.random.default_rng(seed).standard_normal((S, m.n_exo)) * sd * scale
        got = []
        for g in (False, True):
            regroup(g)
            ob = Occbin(m)
            r = []
            for _ in range(2):                                     # the second run after a possible rebuild of the matrices
                try:
                    r.append(ob.simulate(sh, periods=periods, obc_method="news", obc_formulation=form, obc_horizon=horizon, obc_milp_time_limit=0))
                except Exception as err:  # noqa: BLE001 - compared below
                    r.append((type(err), getattr(err, "status", None), getattr(err, "period", None)))
            got.append(r)
        for a, b in zip(*got):
            if isinstance(a, tuple):
                failed += 1
                assert a == b
                continue
            assert a.regime_history == b.regime_history and list(a.news["solver"]) == list(b.news["solver"])
            for x, y in ((a.piecewise, b.piecewise), (a.linear, b.linear), (a.news["wedges"], b.news["wedges"])):
                np.testing.assert_allclose(x, y, atol=1e-10)
    assert failed < 10


@pytest.mark.parametrize("order,form", [(1, "lcp"), (2, "lcp"), (2, "regime"), (3, "regime")])
def test_cubature(nkm, regroup, order, form):
    m = nkm[0]
    sh = np.random.default_rng(5).standard_normal((25, m.n_exo)) * np.sqrt(np.diag(m.Sigma_e))
    got = []
    for g in (False, True):
        regroup(g)
        h = HigherOrderNews(m, order=order, obc_formulation=form, cubature=True, qmc_level=7)
        got.append(h.simulate(sh))
    a, b = got
    assert (a["relevant"] > 0).any()
    for k in ("relevant", "dropped", "dropped_a", "dropped_b", "dropped_c"):
        assert np.array_equal(a[k], b[k]), k
    for k in ("with_bound", "without_bound", "wedges"):
        np.testing.assert_allclose(a[k], b[k], atol=1e-10, err_msg=k)
