# This file is part of pydyn. GPL-3.0-or-later (see LICENSE).
"""The settings of the endogenous prior (pydyn.endogenous_prior): missing observations, lags, finite samples; and the moments behind them
(pydyn.pruned_moments).  The references are written out from the definitions: double sums over periods, the covariance matrix of the whole
sample, and Dynare's m-file under Octave (tests/data/endogenous_prior_octave.npz)."""
import itertools
import warnings
from pathlib import Path

import numpy as np
import pytest

import pydyn
from pydyn import moments as MO
from pydyn import pruned_moments as PM
from pydyn import reflapack
from pydyn.endogenous_prior import EndogenousPrior, EndogenousPriorNote, _dynare_moments, andrews_lags, lnpriormom
from pydyn.estimation import Estimation, EstimationError
from test_nonlinear_options import GROWTH, LINEAR, THETA, columns, data, growth_data, model, nonlinear, needs_korder  # noqa: F401

pytestmark = pytest.mark.filterwarnings("ignore")


def prior(Y, observations="all", finite_sample=False, lags=2, replicate=False, said=None):
    """The object for the data ``Y`` (periods x series)."""
    names = [f"y{i}" for i in range(Y.shape[1])]
    e = EndogenousPrior(dict(endogenous_prior_observations=observations, endogenous_prior_finite_sample=finite_sample,
                             endogenous_prior_lags=lags), Y, names, replicate, lambda t, key=None: said is not None and said.append(t))
    e._advised = True
    return e


def value(e, Y, V):
    return e.log_density(Y.T, lambda: V, None, 0.0)


def sample(T=60, n=3, seed=0, rho=0.6):
    r = np.random.default_rng(seed)
    x, out = np.zeros(n), []
    for _ in range(T + 50):
        x = rho * x + r.standard_normal(n) @ (np.eye(n) + 0.3)
        out.append(x)
    return np.array(out[50:])


def with_gaps(Y):
    Y = Y.copy()
    Y[:12, 0] = np.nan
    Y[30:34] = np.nan
    Y[40, 1] = np.nan
    Y[::3, 2] = np.nan
    return Y


# ------------------------------------------------------------------------------------------------------------- the data
def test_octave_mode_is_the_m_file_bit_for_bit():
    d = np.load(Path(__file__).parent / "data" / "endogenous_prior_octave.npz")
    with reflapack.octave_exact():
        if not reflapack.exact():
            pytest.skip("needs the reference BLAS and LAPACK")
        for j in range(8):
            H = d[f"H{j}"] if d[f"H{j}"].size > 1 else float(d[f"H{j}"][0, 0])
            assert lnpriormom(d[f"Y{j}"][:, int(d[f"first{j}"][0, 0]) - 1:], d[f"P{j}"], d[f"mf{j}"].ravel() - 1, H) == d[f"re{j}"][0, 0]


def by_the_definition(Y, V, lags, dynare_divisors=True):
    """With gaps: -n/2 log(2 pi) - 1/2 log det(C) - 1/2 d' C^-1 d, C the covariance matrix of the sample variances, by loops."""
    T, n = Y.shape
    seen = ~np.isnan(Y)
    F = [np.mean((y[s] - y[s].mean()) ** 2) for y, s in zip(Y.T, seen.T)]
    h = np.zeros((T, n))
    for t, i in itertools.product(range(T), range(n)):
        if seen[t, i]:
            h[t, i] = (Y[t, i] - Y[seen[:, i], i].mean()) ** 2 - F[i]
    C = np.zeros((n, n))
    for i, j, t, s in itertools.product(range(n), range(n), range(T), range(T)):
        k = abs(t - s)
        if k <= lags:
            C[i, j] += (1 - k / (lags + 1)) * h[t, i] * h[s, j] * (T / (T - k) if dynare_divisors else 1)
    C /= np.outer(seen.sum(0), seen.sum(0))
    d = np.array(F) - np.diag(V)
    return -n / 2 * np.log(2 * np.pi) - 0.5 * np.linalg.slogdet(C)[1] - 0.5 * d @ np.linalg.solve(C, d)


@pytest.mark.parametrize("lags", [0, 2, 5])
def test_every_observation(lags):
    V = np.diag([2.0, 2.5, 1.5])
    for Y in (sample(), with_gaps(sample())):
        assert value(prior(Y, lags=lags), Y, V) == pytest.approx(by_the_definition(Y, V, lags), rel=1e-11)


def test_complete_data_give_dynares_numbers():
    Y, V = sample(), np.diag([2.0, 2.5, 1.5])
    dynare = lnpriormom(Y.T, V, range(3), 0.0)
    said = []
    assert value(prior(Y, said=said), Y, V) == dynare and not said
    late = np.vstack([np.full((20, 3), np.nan), Y])                       # all series begin late: complete data from there on
    assert value(prior(late, said=said), late, V) == dynare and not said
    both = np.vstack([with_gaps(Y), Y])                                   # the last missing observation is that of period 58
    assert value(prior(both, "after_last_gap"), both, V) == lnpriormom(both[58:].T, V, range(3), 0.0)


def test_one_missing_observation_changes_little():
    Y, V = sample(200), np.diag([2.0, 2.5, 1.5])
    Z = Y.copy()
    Z[190, 1] = Y[:, 1].mean() + np.std(Y[:, 1])                          # an observation without weight in the variance ...
    W = Z.copy()
    W[190, 1] = np.nan                                                    # ... left out
    assert abs(value(prior(W), W, V) - value(prior(Z), Z, V)) < 0.05


def test_not_positive_definite():
    """Short samples: with Dynare's divisors the determinant can be negative; with one divisor the matrix is positive semidefinite."""
    found = None
    for seed in range(4000):
        Y = np.random.default_rng(seed).standard_normal((10, 3))
        T, F, S = _dynare_moments(Y.T)
        if np.linalg.det(S) < 0:
            found = Y
            break
    assert found is not None
    V, said = np.eye(3), []
    got = value(prior(found, said=said), found, V)
    assert got == pytest.approx(by_the_definition(found, V, 2, dynare_divisors=False), rel=1e-10)
    assert len(said) == 1 and "not positive definite" in said[0]
    with pytest.raises(EstimationError, match="likelihood is complex"):
        value(prior(found, "after_last_gap", replicate=True), found, V)
    with reflapack.octave_exact():
        if reflapack.exact():
            with pytest.raises(EstimationError, match="likelihood is complex"):
                value(prior(found, "after_last_gap", replicate=True), found, V)
            assert value(prior(found, "after_last_gap"), found, V) == pytest.approx(got, rel=1e-10)
    twin = np.column_stack([found[:, 0], 2 * found[:, 0]])
    with pytest.raises(EstimationError, match="singular"):
        value(prior(twin), twin, np.eye(2))


def test_messages_about_the_data():
    Y = with_gaps(sample())
    said = []
    prior(Y, said=said)
    assert len(said) == 1 and "y0 44, y1 55, y2 38" in said[0] and "would stop" in said[0]
    said.clear()
    Y = sample()
    Y[20:24, 1] = np.nan
    prior(Y, said=said)
    assert "would use only the 36 periods" in said[0] and "'after_last_gap'" in said[0]
    said.clear()
    prior(Y, "after_last_gap", said=said)
    assert "only the 36 periods" in said[0] and "y1 (missing in period 24)" in said[0]
    said.clear()
    prior(Y, "after_last_gap", said=said, replicate=True)
    Z = sample()
    Z[3, 1] = np.nan
    prior(Z, "after_last_gap", said=said)                                 # less than a quarter is lost
    assert not said
    sparse = sample()
    sparse[np.arange(60) % 4 != 0, 2] = np.nan
    prior(sparse, said=said)
    assert "y2: no two observations within 2 periods" in said[0]
    sparse[np.arange(60) % 12 != 0, 2] = np.nan
    with pytest.raises(EstimationError, match=r"at least 10 observations of every series: y2 \(5\)"):
        prior(sparse)
    with pytest.raises(EstimationError, match="does not support your missing data"):
        prior(with_gaps(sample()), "after_last_gap")


def test_andrews_rule():
    r = np.random.default_rng(1)
    h = np.zeros((4000, 1))
    for t in range(1, 4000):
        h[t] = 0.7 * h[t - 1] + r.standard_normal()
    expected = 1.1447 * (4 * 0.49 / 0.51 ** 2 * 4000) ** (1 / 3)
    assert abs(andrews_lags(h, np.ones(h.shape, bool)) / expected - 1) < 0.1
    seen = np.arange(4000)[:, None] % 3 == 0                              # every third period: the same process
    assert abs(andrews_lags(np.where(seen, h, 0.0), seen) / expected - 1) < 0.25
    Y, V = with_gaps(sample(rho=0.9)), np.diag([2.0, 2.5, 1.5])
    q = [k for k in range(20) if value(prior(Y, lags=k), Y, V) == value(prior(Y, lags="andrews"), Y, V)]
    assert len(q) == 1 and q[0] > 2


# ---------------------------------------------------------------------------------------------------- finite samples
def sample_covariance(Aut, T):
    """E of the sample variance from the covariance matrix of all periods: tr(M S)/n for each series."""
    return np.array([[Aut[abs(t - s)] for t in range(T)] for s in range(T)])


def from_autocovariances(g, seen):
    """g (lags 0..T-1, series)."""
    out = []
    for i in range(g.shape[1]):
        S = sample_covariance(g[:, i], len(seen))[np.ix_(seen[:, i], seen[:, i])]
        out.append(np.trace(S) / len(S) - S.mean())
    return np.array(out)


def test_ar1():
    one = np.eye(1)
    m = PM.Linear(np.array([[0.99]]), one, one, one, ["y"])
    e = prior(np.zeros((120, 1)), finite_sample=True)
    assert e.expected(m, np.zeros(1))[0] * (1 - 0.99 ** 2) == pytest.approx(0.305, abs=5e-4)
    walk = PM.Linear(one, one, one, one, ["y"])
    assert e.expected(walk, np.zeros(1))[0] == pytest.approx((120 ** 2 - 1) / (6 * 120), rel=1e-12)
    assert e.expected(walk, np.array([2.0]))[0] == pytest.approx((120 ** 2 - 1) / (6 * 120) + 2 * 119 / 120, rel=1e-12)


def test_linear_model_with_gaps():
    r = np.random.default_rng(2)
    A = r.standard_normal((4, 4))
    A *= 0.95 / np.abs(np.linalg.eigvals(A)).max()
    B, C = r.standard_normal((4, 2)), r.standard_normal((3, 4))
    S = np.eye(4)
    for _ in range(2000):
        S = A @ S @ A.T + B @ B.T
    seen = ~np.isnan(with_gaps(sample()))
    g = np.array([np.diag(C @ np.linalg.matrix_power(A, k) @ S @ C.T) for k in range(60)])
    e = prior(with_gaps(sample()), finite_sample=True)
    np.testing.assert_allclose(e.expected(PM.Linear(A, B, np.eye(2), C, "abc"), np.zeros(3)), from_autocovariances(g, seen), rtol=1e-10)


def test_unit_roots():
    """A random walk mixed into a stationary system: from the shocks of all periods, starting at zero."""
    r = np.random.default_rng(3)
    A = np.diag([1.0, 0.8, 0.5])
    A[1, 2] = 0.3
    M = r.standard_normal((3, 3)) + 2 * np.eye(3)
    A, B, C = M @ A @ np.linalg.inv(M), r.standard_normal((3, 2)), r.standard_normal((3, 3))
    m = PM.Linear(A, B, np.eye(2), C, "abc")
    assert m.unit_root.all()
    N, D = 400, m.increments(5)
    psi = [np.linalg.matrix_power(A, k) @ B for k in range(N)]
    for k in range(1, 6):                                                 # y_t - y_{t-k} with N shocks before
        w = [C @ (psi[j] - (psi[j - k] if j >= k else 0)) for j in range(N)]
        np.testing.assert_allclose(D[k - 1], sum((x ** 2).sum(axis=1) for x in w), rtol=1e-9)
    for bad in ([[1.0, 1.0], [0.0, 1.0]], [[-1.0, 0.0], [0.0, 0.5]], [[0.0, -1.0], [1.0, 0.0]]):
        with pytest.raises(PM.NotDefined, match="the changes of a"):
            PM.Linear(np.array(bad), np.eye(2), np.eye(2), np.eye(2), "ab")
    assert PM.Linear(np.array([[1.0, 1.0], [0.0, 1.0]]), np.eye(2), np.eye(2), np.array([[0.0, 1.0]]), "a").increments(2)[1, 0] == pytest.approx(2)


def rules(nx, nu, seed, rho=0.9, size=0.05, walk=False):
    """Random decision rules for nx states and three more variables; ``walk``: state 0 is a random walk that enters linearly."""
    r = np.random.default_rng(seed)
    n = nx + 3
    A = r.standard_normal((nx, nx))
    A *= rho / np.abs(np.linalg.eigvals(A)).max()
    g = {"ghx": np.vstack([A, r.standard_normal((3, nx))]), "ghu": r.standard_normal((n, nu)), "ghs2": size * r.standard_normal(n)}
    for name in ("xx", "xu", "uu", "xxx", "xxu", "xuu", "uuu", "xss", "uss"):
        kinds = name.replace("ss", "")
        shape = [nx if k == "x" else nu for k in kinds]
        t = size * r.standard_normal([n] + shape)
        perms = [p for p in itertools.permutations(range(len(kinds))) if all(kinds[p[i]] == k for i, k in enumerate(kinds))]
        t = sum(t.transpose([0] + [1 + i for i in p]) for p in perms) / len(perms)
        if walk:
            t[0] = 0
            for i, k in enumerate(kinds):
                if k == "x":
                    np.moveaxis(t, 1 + i, 0)[0] = 0
        g["gh" + name] = t.reshape(n, -1)
    if walk:
        g["ghs2"][0] = 0
        g["ghx"][:nx, 0] = 0
        g["ghx"][0] = np.eye(nx)[0] * (walk if walk is not True else 1.0)
    R = MO._Rules.__new__(MO._Rules)
    R.dr, R.n, R.nspred, R.nexo, R.ys = g, n, nx, nu, np.arange(n) / 7
    R.order_var = R.inv_order_var = np.arange(n)
    R.index_states, R.has2 = np.arange(nx), True
    for k in ("ghx", "ghu", "ghxx", "ghxu", "ghuu", "ghs2"):
        setattr(R, k, g[k])
    return R


OPT = dict(ar=4, qz_criterium=1 - 1e-6, lyapunov_complex_threshold=1e-15, lyapunov_doubling_tol=1e-16, schur_vec_tol=1e-11)
Q2 = np.array([[0.5, 0.1], [0.1, 0.4]])


@pytest.mark.parametrize("order,nx", [(2, 1), (2, 4), (2, 9), (3, 1), (3, 2), (3, 4)])
def test_pruned_moments_against_the_big_equation(order, nx):
    R, obs = rules(nx, 2, nx), np.arange(nx + 3)
    old, new = {}, {}
    f = MO._pruned_order3 if order == 3 else MO._pruned_order2
    a = f(R, Q2, obs, OPT, new)
    with reflapack.ungrouped():
        b = f(R, Q2, obs, OPT, old)
    for x, y in zip(list(a[:3]) + a[3] + new["Var_yi"], list(b[:3]) + b[3] + old["Var_yi"]):
        np.testing.assert_allclose(x, y, rtol=0, atol=1e-12 * np.abs(y).max())
    assert "A" not in new and "A" in old
    f(R, Q2, obs, OPT, new, system=True)
    np.testing.assert_array_equal(new["A"], old["A"])


@pytest.mark.parametrize("order", [2, 3])
def test_increments_are_the_autocovariances(order):
    R, obs = rules(4, 2, 5), np.arange(3, 7)
    m = (PM.PrunedOrder3 if order == 3 else PM.PrunedOrder2)(R, Q2, obs, "abcd")
    if order == 2:
        out = {}
        with reflapack.ungrouped():
            MO._pruned_order2(R, Q2, obs, dict(OPT, ar=37), out)
        g = out["Var_yi"]
    else:
        g = PM.Order3(PM.rules_of(R, obs), PM.third_rules_of(R, obs), Q2).autocovariances(37, complete=True)
    np.testing.assert_allclose(m.increments(37), [2 * (m.g0 - np.diag(v)) for v in g], rtol=1e-9)


def test_autocovariances_at_order_3_by_simulation():
    """The complete ones; what Dynare returns leaves out a term that is twice the tolerance here."""
    R, obs = rules(1, 1, 8, rho=0.6, size=0.15), np.arange(1, 4)
    Q = np.array([[0.5]])
    m = PM.Order3(PM.rules_of(R, obs), PM.third_rules_of(R, obs), Q)
    g = {k: v.reshape(4, *([1] * (len(k) - 2 - 2 * k.endswith("ss") + k.endswith("ss"))))[:, ...].reshape(4) for k, v in R.dr.items()}
    N = 1_500_000
    r = np.random.default_rng(1)
    f = s = c = np.zeros(N)
    Y = []
    for t in range(45):
        e = r.standard_normal(N) * np.sqrt(0.5)
        z = [(g["ghx"][i] * f + g["ghu"][i] * e, g["ghx"][i] * s + (g["ghxx"][i] * f * f + g["ghuu"][i] * e * e + g["ghs2"][i]) / 2
              + g["ghxu"][i] * f * e,
              g["ghx"][i] * c + g["ghxx"][i] * f * s + g["ghxu"][i] * s * e + (g["ghxxx"][i] * f ** 3 + g["ghuuu"][i] * e ** 3) / 6
              + (g["ghxxu"][i] * f * f * e + g["ghxuu"][i] * f * e * e + g["ghxss"][i] * f + g["ghuss"][i] * e) / 2) for i in range(4)]
        f, s, c = z[0]
        if t > 42:
            Y.append([sum(v) for v in z[1:]])
    sim = np.array([np.cov(a, b)[0, 1] for a, b in zip(Y[1], Y[0])])
    se = np.array([np.std((a - a.mean()) * (b - b.mean())) for a, b in zip(Y[1], Y[0])]) / N ** 0.5
    full, dynare = (np.diag(m.autocovariances(1, complete=x)[0]) for x in (True, False))
    assert np.all(np.abs(full - sim) < 4 * se)
    assert np.max(np.abs(dynare - sim) / se) > 8


@pytest.mark.parametrize("order", [2, 3])
def test_a_random_walk_in_the_pruned_solution(order):
    """Against a root just below one, for which nothing special is done."""
    cls, obs = (PM.PrunedOrder3 if order == 3 else PM.PrunedOrder2), np.arange(3, 6)
    a = cls(rules(3, 2, 4, 0.7, walk=True), Q2, obs, "abc")
    b = cls(rules(3, 2, 4, 0.7, walk=1 - 1.1e-6), Q2, obs, "abc")
    assert a.unit_root.all() and not b.unit_root.any()
    np.testing.assert_allclose(a.increments(30), b.increments(30), rtol=1e-4)
    R = rules(3, 2, 4, 0.7, walk=True)
    R.dr["ghs2"][0] = 0.1
    with pytest.raises(PM.NotDefined, match="a trend is left in the data"):
        cls(R, Q2, obs, "abc")
    R = rules(3, 2, 4, 0.7, walk=True)
    R.dr["ghxx"][4, 0] = 0.1
    with pytest.raises(PM.NotDefined, match="enters the second-order terms"):
        cls(R, Q2, obs, "abc")


# ------------------------------------------------------------------------------------------------------- estimations
def gap(Y):
    Y = Y.copy()
    Y[20:24] = np.nan
    return Y


def test_linear_and_nonlinear_estimation_agree(model):          # noqa: F811
    m, th, Y = model(LINEAR), THETA[LINEAR], gap(data(seed=2))
    for kw in ({}, dict(endogenous_prior_finite_sample=True, endogenous_prior_lags="andrews"), dict(endogenous_prior_lags=5),
               dict(endogenous_prior_observations="after_last_gap", endogenous_prior_finite_sample=True)):
        a, b = Estimation(m, columns(Y), endogenous_prior=True, **kw), nonlinear(m, Y, endogenous_prior=True, **kw)
        assert a._endogenous_prior(th) == pytest.approx(b._endogenous_prior(th), abs=1e-9)
        assert a.log_posterior(th) == pytest.approx(Estimation(m, columns(Y)).log_posterior(th) + a._endogenous_prior(th), abs=1e-9)


@needs_korder
def test_orders_2_and_3(model):                                  # noqa: F811
    m, th, Y = model(GROWTH.replace("var e; stderr 0.02", "var e; stderr 0.15"), 3), THETA[GROWTH], gap(growth_data())
    v = [nonlinear(m, Y, order, endogenous_prior=True, endogenous_prior_finite_sample=f)._endogenous_prior(th) for order in (2, 3)
         for f in (False, True)]
    assert np.all(np.isfinite(v)) and len({round(x, 6) for x in v}) == 4


UNIT_ROOT = LINEAR.replace("w=a*w(-1)+0.3*x(-1)+u", "w=w(-1)+a*x(-1)+u")


def test_unit_root_model(model):                                 # noqa: F811
    m, th, Y = model(UNIT_ROOT), THETA[LINEAR], gap(data(seed=2))
    with pytest.raises(EstimationError, match="non-stationary models .endogenous_prior_finite_sample = true allows them"):
        Estimation(m, columns(Y), endogenous_prior=True, diffuse_filter=True).log_posterior(th)
    kw = dict(endogenous_prior=True, endogenous_prior_finite_sample=True)
    a = Estimation(m, columns(Y), diffuse_filter=True, **kw)
    b = nonlinear(m, Y, nonlinear_filter_initialization=3, **kw)
    assert np.isfinite(a.log_posterior(th))
    assert a._endogenous_prior(th) == pytest.approx(b._endogenous_prior(th), abs=1e-8)


def test_every_user_of_the_posterior_sees_the_prior(model):      # noqa: F811
    """newrat's own objective, the mode search, a chain and a sequential Monte Carlo run."""
    from pydyn import newrat
    m, th, Y = model(LINEAR), THETA[LINEAR], gap(data(seed=3))
    e = Estimation(m, columns(Y), endogenous_prior=True, endogenous_prior_finite_sample=True)
    plain = Estimation(m, columns(Y))
    assert newrat.estimation_objective(e)(th)[0] == pytest.approx(-e.log_posterior(th), abs=1e-9)
    mode = e.mode()
    assert mode.log_posterior >= e.log_posterior(plain.mode().x)
    chain = e.sample(mode=mode, replic=30, seed=1)
    assert chain.log_posterior[0, -1] == pytest.approx(e.log_posterior(chain.draws[0, -1]), abs=1e-8)
    smc = Estimation(m, columns(Y), endogenous_prior=True, endogenous_prior_finite_sample=True, posterior_sampling_method="hssmc",
                     posterior_sampler_options={"particles": 40, "steps": 3}).sample(seed=1)
    k = np.argmax(smc.log_posterior)
    assert smc.log_posterior.ravel()[k] == pytest.approx(e.log_posterior(smc.particles[k]), abs=1e-8)


def test_refusals(model):                                        # noqa: F811
    m, Y = model(LINEAR), columns(gap(data(seed=2)))

    def make(**kw):
        return Estimation(m, Y, **{"endogenous_prior": True, **kw})
    for kw, text in ((dict(endogenous_prior_lags=-1), "whole number"), (dict(endogenous_prior_lags=1.5), "whole number"),
                     (dict(endogenous_prior_lags="nw"), "whole number"), (dict(endogenous_prior_lags=40), "below the number of periods"),
                     (dict(endogenous_prior_observations="some"), "'all' or 'after_last_gap'"),
                     (dict(endogenous_prior_finite_sample="maybe"), "true or false"),
                     (dict(endogenous_prior=False, endogenous_prior_lags=3), "needs the option endogenous_prior"),
                     (dict(analytic_derivation=True, endogenous_prior_finite_sample=True), "not compatible")):
        with pytest.raises(EstimationError, match=text):
            make(**kw).log_posterior(THETA[LINEAR])
    with pytest.raises(EstimationError, match="needs the option endogenous_prior"):
        nonlinear(m, data(), endogenous_prior_lags=3)
    m._replicate_dynare_bugs = True
    for kw in (dict(endogenous_prior_lags=3), dict(endogenous_prior_finite_sample=True), dict(endogenous_prior_observations="all")):
        with pytest.raises(EstimationError, match="Dynare 7.2 does not have this"):
            make(**kw)
    assert not make(endogenous_prior_lags=2, endogenous_prior_finite_sample=False)._endo_prior.all
    with pytest.raises(EstimationError, match="Dynare 7.2 stops with an error"):
        make(conditional_likelihood=True)


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    def go(lines, Y, options="", **kw):
        np.savetxt("d.csv", Y, delimiter=",", header="c,y", comments="", fmt="%.15g")
        (tmp_path / "run.mod").write_text(GROWTH + lines + "estimation(order=1, datafile='d.csv', nograph, mode_compute=4, mh_replic=20, "
                                                           f"mh_nblocks=1, endogenous_prior{options});\n")
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            r = pydyn.dynare("run.mod", **kw)
        p = r.oo_["posterior_mode"]["parameters"]
        return np.array([float(p["rho"]), float(p["a"])]), [str(x.message) for x in w if issubclass(x.category, EndogenousPriorNote)]
    return go


def test_settings_in_the_mod_file(run, model):                   # noqa: F811
    Y = gap(growth_data())
    x, said = run("options_.endogenous_prior_finite_sample = true;\noptions_.endogenous_prior_lags = 'andrews';\n", Y)
    e = Estimation(model(GROWTH), columns(Y), endogenous_prior=True, endogenous_prior_finite_sample=True, endogenous_prior_lags="andrews",
                   mode_compute=4)
    np.testing.assert_allclose(x, e.mode().x, atol=1e-6)
    assert len(said) == 1 and "use every observation" in said[0]
    x, said = run("", Y)
    assert [("use every observation" in s, "endogenous_prior_finite_sample = true" in s) for s in said] == [(True, False), (False, True)]
    a, quiet = run("", Y, replicate_dynare_bugs=True)
    b, said = run("options_.endogenous_prior_observations = 'after_last_gap';\n", Y)
    assert not quiet and len(said) == 2
    np.testing.assert_allclose(a, b, atol=1e-6)
    c, said = run("", Y, octave_exact=True)
    np.testing.assert_allclose(a, c, atol=1e-4)
    with pytest.raises(Exception, match="Dynare 7.2 does not have this"):
        run("options_.endogenous_prior_finite_sample = 1;\n", Y, replicate_dynare_bugs=True)


def test_where_dynare_ignores_the_option(model):                 # noqa: F811
    text = LINEAR.replace("var c; stderr 0.01; var y; stderr 0.012;", "")
    m, Y, th = model(text + "estimation(datafile='d.csv', dsge_var=1, dsge_varlag=2, first_obs=3);\n"), data(seed=2), THETA[LINEAR]
    kw = dict(dsge_var=1.0, dsge_varlag=2, first_obs=3)
    a, b = Estimation(m, columns(Y), endogenous_prior=True, **kw), Estimation(m, columns(Y), **kw)
    assert a.log_posterior(th) == pytest.approx(b.log_posterior(th) + a._endogenous_prior(th), abs=1e-9) and a._endogenous_prior(th) != 0
    m._replicate_dynare_bugs = True
    with pytest.warns(EndogenousPriorNote, match="ignored here too"):
        c = Estimation(m, columns(Y), endogenous_prior=True, **kw)
    assert c.log_posterior(th) == b.log_posterior(th)


def test_occbin(tmp_path):
    """The variances are those of the linear model without the constraint; Dynare's inversion filter ignores the prior."""
    import shutil
    from test_obc_estimation import REF, loadmat
    from pydyn.occbin_estimation import OccbinEstimation
    shutil.copy(REF / "occest_nkms.mod", tmp_path)
    m, r = pydyn.Model(pydyn.run_preprocessor(tmp_path / "occest_nkms.mod")), loadmat(REF / "occest_nkms_lik.mat", squeeze_me=True)
    Y = np.atleast_2d(r["data"].T).T
    d, x = {v: Y[:, i] for i, v in enumerate(m.varobs)}, r["X"][:, 0]
    values = set()
    for occbin in ({}, {"likelihood.inversion_filter": True}):
        for replicate in (False, True):
            m._replicate_dynare_bugs = replicate
            a, b = (OccbinEstimation(m, data=d, occbin=occbin, endogenous_prior=k) for k in (True, False))
            assert a.log_posterior(x) == pytest.approx(b.log_posterior(x) + a._endogenous_prior(x), abs=1e-8)
            assert (a._endogenous_prior(x) == 0) == (replicate and bool(occbin))
            values.add(a._endogenous_prior(x))
    assert len(values) == 2                                              # zero, and the same prior for both filters
