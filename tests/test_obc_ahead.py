"""Look-ahead of the particle filter for models with a bound (``pydyn.obc_ahead``, option ``obc_pf_look_ahead``): docs/OBC_PARTICLE.md."""
import numpy as np
import pytest

from pydyn import enkf as en
from pydyn.obc_ahead import Ahead
from pydyn.obc_pf import average_filters, regime_particle_filter
from test_obc_pf import PF, Q1, _est, _exact, _kalman, _many_problem, _simulate, nk, nkm  # noqa: F401 - fixtures

pytestmark = pytest.mark.filterwarnings("ignore")
OFF = dict(look_ahead=False)


def _cut(Y, *parts):
    Y = Y.copy()
    for i, t in parts:
        Y[i, t] = np.nan
    return Y


def _periods(tr, rows, Y, R):
    """log p(y_t | y_1..t-1) of the linear model."""
    c = np.array([_kalman(tr, rows, Y[:, :t], R) for t in range(1, Y.shape[1] + 1)])
    return np.diff(c, prepend=0.0)


def _filters(tr, Y, R, Q, N, seeds, rows, **kw):
    return [regime_particle_filter(tr, Y, R, Q, N, s, obs_rows=rows, check=False, **kw) for s in range(seeds)]


def _gauss(tr, rows, Y, R, x, t0):
    """Brute force: joint normal law of the observations after period t0 given the states x there -> (mean, covariance, positions)."""
    h = tr.h
    inv = np.argsort(h.ov)[rows - (tr.blocks - 1) * tr.n]
    T, k = Y.shape[1], h.ghus.shape[1]
    at = [(i, t) for t in range(t0 + 1, T) for i in range(len(Y)) if np.isfinite(Y[i, t])]
    A, S, m = np.zeros((len(at), k * (T - t0 - 1))), np.zeros((len(at), len(at))), np.zeros(len(at))
    for a, (i, t) in enumerate(at):
        lag = h.ghx[inv[i]]
        for j in range(t, t0, -1):
            A[a, (j - t0 - 1) * k:(j - t0) * k] = h.ghu[inv[i]] if j == t else lag @ h.ghus
            if j < t:
                lag = lag @ h.ghxs
        m[a] = lag @ x
        S[a] = [R[i, b] if s == t else 0.0 for b, s in at]
    return m, A @ A.T + S, at


def test_psi_is_the_conditional_density(tmp_path):
    """psi against the joint normal law of all later data, with correlated measurement errors."""
    _, tr, rows, Q, Y, R = _many_problem(tmp_path, 2, 9)
    R = R + 0.4 * np.sqrt(np.outer(np.diag(R), np.diag(R))) * (1 - np.eye(len(R)))
    Y = _cut(Y, (slice(None), 0), (slice(None), 1), (2, slice(0, 5)), (3, slice(4, 7)), (0, 6))
    a = Ahead(tr, Y, R, rows, eps=0.0)
    assert a.gap == 2 and a.windows == [(0, 7)] and sorted(a.at) == list(range(-1, 7))
    X = tr.initial(en.Draws(dict(en.DEFAULTS, members=3, draws="random", moment_matching=False)))
    pend = {-1: {2}, 0: {2}, 1: {2}, 2: {2}, 3: {2}, 4: {2, 3}, 5: {3}, 6: {0, 3}}
    for t, want in pend.items():
        got = a.log_psi(t, X)
        for i in range(3):
            m, S, at = _gauss(tr, rows, Y, R, X[a.rows, i] - a.mean, t)
            arrive = {j: min(s for b, s in at if b == j) for j in want}
            late = [n for n, (j, s) in enumerate(at) if j in want and arrive[j] == s]
            other = [n for n, (j, s) in enumerate(at) if j not in want and s <= max(arrive.values())]
            y = np.array([Y[p] for p in at]) - tr.start_mean()[rows - (tr.blocks - 1) * tr.n][[p[0] for p in at]] - m

            def lp(ix):
                return -0.5 * (y[ix] @ np.linalg.solve(S[np.ix_(ix, ix)], y[ix]) + np.linalg.slogdet(2 * np.pi * S[np.ix_(ix, ix)])[1]) if ix else 0.0
            np.testing.assert_allclose(got[i], lp(late + other) - lp(other), rtol=1e-7, atol=1e-7)


def test_nothing_pending_nothing_changes(tmp_path):
    """No series begins late or returns: also with periods without any data and series that end early, the same numbers bit for bit."""
    _, tr, rows, Q, Y, R = _many_problem(tmp_path, 2, 8)
    for Z in (Y, _cut(Y, (slice(None), slice(0, 2))), _cut(Y, (1, slice(5, None))), _cut(Y, (slice(None), slice(3, 5)))):
        assert not Ahead(tr, Z, R, rows).windows
        a, b = (regime_particle_filter(tr, Z, R, Q, 60, 1, obs_rows=rows, look_ahead=v) for v in (True, False))
        for name in ("lik", "filtered", "ess", "shock_size", "binding_share"):
            np.testing.assert_array_equal(getattr(a, name), getattr(b, name))


def test_periods_without_data_add_nothing(tmp_path):
    """A series that is already missing before such periods stays pending through them: their terms are exactly zero."""
    _, tr, rows, Q, Y, R = _many_problem(tmp_path, 2, 12)
    for i in ((2, 4), (2, 8)):
        Z = _cut(Y, (2, slice(*i)), (slice(None), slice(4, 7)))
        a = Ahead(tr, Z, R, rows)
        assert a.windows == [(2, max(7, i[1]))] and all(np.isfinite(Z[:, b]).any() for _, b in a.windows)
        r = regime_particle_filter(tr, Z, R, Q, 200, 0, obs_rows=rows)
        assert np.all(r.lik[4:7] == 0) and np.isfinite(r.lik).all()


@pytest.mark.parametrize("order", [1, 2])
def test_series_that_begin_late(tmp_path, order):
    """21 states, 8 of 12 series begin in period 11: 10 to 60 log points too low without the look-ahead."""
    _, tr, rows, Q, Y, R = _many_problem(tmp_path, 10, 14, order)
    Y = _cut(Y, (slice(2, 10), slice(0, 10)))
    exact = _periods(tr, rows, Y, R)
    new, old = (_filters(tr, Y, R, Q, 400, 4, rows, look_ahead=v) for v in (True, False))
    err = np.array([r.lik for r in new]) - exact
    assert np.abs(err.sum(axis=1)).max() < 3 and np.mean([r.log_likelihood for r in old]) - exact.sum() < -6
    assert np.sqrt((err ** 2).mean(axis=0)).max() < 1.5                            # every period's term, not only their sum
    np.testing.assert_array_equal([r.lik[:10] for r in new], [r.lik[:10] for r in old])     # those before it: the filter without psi


def test_presample_and_periods(tmp_path):
    _, tr, rows, Q, Y, R = _many_problem(tmp_path, 3, 12)
    Y = _cut(Y, (slice(2, 4), slice(0, 6)), (4, slice(7, 9)))
    exact = _periods(tr, rows, Y, R)
    for pre in (0, 3, 6, 7, 8, 10):
        full, fast = (_filters(tr, Y, R, Q, 400, 3, rows, presample=pre, periods=v) for v in (True, False))
        for a, b in zip(full, fast):
            assert a.log_likelihood == pytest.approx(a.lik[pre:].sum(), abs=1e-10) == pytest.approx(b.log_likelihood, abs=1e-9)
        assert abs(np.mean([a.log_likelihood for a in full]) - exact[pre:].sum()) < 1
    r = regime_particle_filter(tr, Y, R, Q, 100, 0, obs_rows=rows, periods=False)
    assert np.isnan(r.lik[:7]).all() and np.isfinite(r.lik[10:]).all() and np.isfinite(r.log_likelihood)
    a = average_filters(_filters(tr, Y, R, Q, 100, 4, rows))
    assert a.log_likelihood == pytest.approx(np.log(np.mean(np.exp(a.filters - a.filters.max()))) + a.filters.max())


PATTERNS = {"late": [(slice(1, 3), slice(0, 4))], "gap": [(slice(1, None), slice(3, 6))], "empty first": [(slice(None), slice(0, 2)), (slice(2, None), slice(0, 5))],
            "often": [(2, [0, 1, 3, 4, 6, 7]), (0, [4, 5]), (slice(None), 3)]}


@pytest.mark.parametrize("order,kw", [(1, {}), (2, {}), (1, dict(initial_scale=0.4))])
def test_unbiased_without_the_bound(tmp_path, order, kw):
    _, tr, rows, Q, Y, R = _many_problem(tmp_path, 2, 9, order, **kw)
    R = R + 0.3 * np.sqrt(np.outer(np.diag(R), np.diag(R))) * (1 - np.eye(len(R)))
    for name, parts in PATTERNS.items():
        Z = _cut(Y, *parts)
        L = _kalman(tr, rows, Z, R, kw.get("initial_scale", 1.0))
        r = np.exp([a.log_likelihood - L for a in _filters(tr, Z, R, Q, 30, 300, rows)])
        assert abs(r.mean() - 1) < 4 * r.std() / np.sqrt(300), name
        assert r.std() < 1.5, name


def test_with_a_burn_in(tmp_path):
    """``obc_pf_burnin``: the start itself ignores the data, psi still weights it.  Noisy, but unbiased and less noisy than without psi."""
    _, tr, rows, Q, Y, R = _many_problem(tmp_path, 2, 9, constrained_burnin=2)
    Y = _cut(Y, *PATTERNS["late"])
    L = _kalman(tr, rows, Y, R)
    new, old = (np.array([a.log_likelihood - L for a in _filters(tr, Y, R, Q, 60, 200, rows, look_ahead=v)]) for v in (True, False))
    r = np.exp(new)
    assert abs(r.mean() - 1) < 4 * r.std() / np.sqrt(200) and new.mean() > old.mean()


@pytest.mark.parametrize("order,form", [(1, "lcp"), (2, "lcp"), (2, "regime")])
def test_unbiased_at_the_bound(nk, order, form):                                   # noqa: F811
    tr, rows = nk(order=order, form=form)
    Y, R, B = _simulate(tr, rows, 7, 400, 0.01)
    b = B.astype(int)
    at = [t for t in range(5, 380) if b[t - 1:t + 3].all()]
    Y = Y[:, at[len(at) // 2]:][:, :10]
    for parts in ([(0, slice(0, 4))], [(1, slice(0, 4))], [(1, slice(3, 6))], [(slice(None), 0), (1, slice(0, 5))]):
        Z = _cut(Y, *parts)
        L = _exact(tr, rows, Z, R, 0.006)
        r = np.exp([a.log_likelihood - L for a in _filters(tr, Z, R, Q1, 40, 200, rows)])
        assert abs(r.mean() - 1) < 4 * r.std() / np.sqrt(200) and r.std() < 0.5


def test_option_in_the_estimation(nkm):                                            # noqa: F811
    m, data, X = nkm
    D = np.array(data)[:40].copy()
    D[:12, 0] = np.nan
    kw = dict(PF, obc_order=1)
    a, th = _est(nkm, nobs=40, data=D, **kw)
    b, _ = _est(nkm, nobs=40, data=D, obc_pf_look_ahead=False, **kw)
    assert a.pf_options["look_ahead"] is True and b.pf_options["look_ahead"] is False
    ra, rb = a.run_filter(th), b.run_filter(th)
    assert a.log_likelihood(th) == pytest.approx(-ra.LIK, abs=1e-9) and b.log_likelihood(th) == -rb.LIK != -ra.LIK
    assert np.isfinite(ra.lik).all() and np.isfinite(ra.filtered).all() and abs(ra.LIK - rb.LIK) < 3
    c, _ = _est(nkm, nobs=40, data=D, obc_pf_filters=2, **kw)
    assert np.isfinite(c.log_likelihood(th)) and c.log_likelihood(th) == pytest.approx(-c.run_filter(th).LIK, abs=1e-9)
    with pytest.raises(ValueError, match="look_ahead"):
        _est(nkm, nobs=40, obc_pf_look_ahead="perhaps", **kw)


# ------------------------------------------------------------------------------------------------ an independent program
def _bootstrap(start, move, logpdf, Y, N, seed):
    """log likelihood by the bootstrap filter of the package ``particles`` (N. Chopin), which shares no code with pydyn."""
    particles = pytest.importorskip("particles")

    class Model(particles.FeynmanKac):
        def M0(self, N):
            return move(start(N))

        def M(self, t, xp):
            return move(xp)

        def logG(self, t, xp, x):
            return logpdf(Y[:, t], x)
    np.random.seed(seed)
    alg = particles.SMC(fk=Model(Y.shape[1]), N=N, resampling="systematic")
    alg.run()
    return alg.logLt


def _logpdf(y, g, R):
    o = np.isfinite(y)
    v = np.diag(R)[o]
    return -0.5 * ((y[o][:, None] - g[o]) ** 2 / v[:, None] + np.log(2 * np.pi * v)[:, None]).sum(axis=0)


@pytest.mark.parametrize("order", [1, 2])
def test_against_the_package_particles_at_the_bound(nk, order):                    # noqa: F811
    pytest.importorskip("particles")
    tr, rows = nk(order=order)
    Y, R, B = _simulate(tr, rows, 7, 60, 0.05)
    assert 0.1 < B.mean() < 0.6
    Y = _cut(Y, (1, slice(0, 20)), (0, slice(30, 40)))
    a = np.linspace(-0.08, 0.08, 8001)
    g = tr.step(np.zeros((tr.dim, a.size)), (a / 0.006)[None])[0][rows]          # observables as functions of the only state

    def run(s):
        rng = np.random.default_rng(s)
        return _bootstrap(lambda N: 0.01 * rng.standard_normal(N), lambda x: 0.8 * x + 0.006 * rng.standard_normal(x.size),
                          lambda y, x: _logpdf(y, np.array([np.interp(x, a, q) for q in g]), R), Y, 100_000, s)
    other = np.array([run(s) for s in range(4)])
    own = np.array([r.log_likelihood for r in _filters(tr, Y, R, Q1, 1000, 12, rows)])
    assert other.std() < 0.2 and abs(own.mean() - other.mean()) < 0.03 + 4 * np.hypot(own.std() / np.sqrt(12), other.std() / 2)


def test_against_the_package_particles_linear(tmp_path):
    pytest.importorskip("particles")
    _, tr, rows, Q, Y, R = _many_problem(tmp_path, 1, 12)
    R = R * 20
    Y = _cut(Y, (2, slice(0, 5)))
    h = tr.h
    inv = np.argsort(h.ov)[rows - (tr.blocks - 1) * tr.n]
    L, ns = np.linalg.cholesky(tr.P0s + 1e-12 * np.eye(len(h.ist))), len(h.ist)
    A, G = np.vstack([h.ghxs, h.ghx[inv]]), np.vstack([h.ghus, h.ghu[inv]])       # states, then observables

    def run(s):
        rng = np.random.default_rng(s)

        def start(N):
            x = L @ rng.standard_normal((ns, N))
            return np.vstack([h.ghxs @ x + h.ghus @ rng.standard_normal((h.ghus.shape[1], N)), np.zeros((len(rows), N))]).T
        return _bootstrap(start, lambda x: (A @ x.T[:ns] + G @ rng.standard_normal((G.shape[1], len(x)))).T, lambda y, x: _logpdf(y, x.T[ns:], R),
                          Y, 200_000, s)
    other = np.array([run(s) for s in range(4)])
    own, exact = np.array([r.log_likelihood for r in _filters(tr, Y, R, Q, 1000, 12, rows)]), _kalman(tr, rows, Y, R)
    assert abs(own.mean() - exact) < 0.03 + 4 * own.std() / np.sqrt(12) and abs(other.mean() - exact) < 0.03 + 2 * other.std()
