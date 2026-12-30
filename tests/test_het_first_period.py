"""heteroskedastic-first-period and redux-filter-initial-state (rulings of 30 December 2026): the likelihood and the smoothers against the
joint normal distribution of states, shocks and data, and, with ``replicate_dynare_bugs``, against Dynare 7.2 under Octave 8.4."""
import warnings

import numpy as np
import pytest
from scipy.linalg import block_diag, solve_discrete_lyapunov

import pydyn
from pydyn import smoother
from pydyn.estimation import Estimation
from pydyn.occbin_estimation import OccbinEstimation

Y = np.array([6, 5, 5.2, 4.1, 4.4, 3.0, 3.3, 2.1, 1.2, 1.9])
HET, REDUX = "heteroskedastic-first-period", "redux-filter-initial-state"
AR = """var x y;
varexo e u;
parameters rho;
rho = 0.9;
model(linear);
x = rho*x(-1) + e;
y = x + u;
end;
shocks;
var e; stderr 1;
var u; stderr 0.5;
end;
heteroskedastic_shocks;
var e; periods %s; scales %s;
end;
varobs y;
estimated_params;
rho, 0.9, normal_pdf, 0.9, 0.1;
end;
"""


def model(tmp_path, text, name="m"):
    f = tmp_path / f"{name}.mod"
    f.write_text(text)
    return pydyn.Model(pydyn.run_preprocessor(f))


def joint(A, B, Z, H, Qs, P0, a0, data, flat=False):
    """The log density of ``data`` (T x p) and the means and covariance of ``(x(0), e(1), ..., e(T))`` given them, for ``x = A x(-1) + B e``,
    ``y = Z x + u``.  ``flat``: the first element of x(0) has a flat prior (the diffuse likelihood)."""
    T, p, n, q = len(data), Z.shape[0], A.shape[0], B.shape[1]
    N = n + q * T
    M = [np.eye(n, N)]
    for t in range(T):
        E = np.zeros((q, N))
        E[:, n + q * t:n + q * (t + 1)] = np.eye(q)
        M.append(A @ M[-1] + B @ E)
    G, V = np.vstack([Z @ m for m in M[1:]]), block_diag(P0, *Qs)
    mu = np.r_[a0, np.zeros(q * T)]
    S = G @ V @ G.T + np.kron(np.eye(T), H)
    Si, e = np.linalg.inv(S), data.ravel() - G @ mu
    ll = -0.5 * (np.linalg.slogdet(S)[1] + T * p * np.log(2 * np.pi))
    shift = 0.0
    if flat:
        g = G[:, :1]
        J = g.T @ Si @ g
        shift = np.linalg.solve(J, g.T @ Si @ e)
        e = e - g @ shift
        ll -= 0.5 * np.linalg.slogdet(J)[1]
    m = mu + V @ G.T @ Si @ e
    m[0] += np.sum(shift)
    return ll - 0.5 * e @ Si @ e, m, V - V @ G.T @ Si @ G @ V, M


def ar(period, scale=25.0, P0=1 / (1 - .81)):
    Q = np.ones(10)
    if period:
        Q[period - 1] = scale ** 2
    I = np.eye(1)
    return joint(.9 * I, I, I, .25 * I, list(Q[:, None, None]), P0 * I, [0.0], Y[:, None])


def bugs(w):
    return {b for b in (HET, REDUX) if any(f"#dynare-bug-{b}." in str(x.message) for x in w)}


@pytest.mark.parametrize("kw", [{}, {"kalman_algo": 2}, {"lik_init": 3, "diffuse_filter": True}, {"lik_init": 2, "Harvey_scale_factor": 0}],
                         ids=["multivariate", "univariate", "diffuse", "known"])
@pytest.mark.parametrize("period, scale", [(None, 25), (2, 25), (1, 25), (1, 0.1), (1, 0)])
def test_exact(tmp_path, kw, period, scale):
    known = kw.get("lik_init") == 2
    ll, mean, cov, _ = ar(period, scale, 0.0 if known else 1 / (1 - .81))
    m = model(tmp_path, AR % (period or 99, scale))
    est = Estimation(m, data={"y": Y}, heteroskedastic_filter=True, **kw)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        np.testing.assert_allclose(est.log_likelihood(est.x0), ll, rtol=1e-10)
    assert bugs(w) == ({HET} if period == 1 else set())
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        s = smoother.smooth(m, data={"y": Y}, heteroskedastic_filter=True, smoothed_state_uncertainty=True, **kw)
    assert bugs(w) == ({HET} if period == 1 and not known else set())
    np.testing.assert_allclose(np.r_[s.init_state[0], s.shocks[:, 0]], mean, atol=1e-9)
    np.testing.assert_allclose(s.Init_State_uncertainty[0, 0], cov[0, 0], atol=1e-10)


#: smoothed e in periods 1 to 3 and the log posterior at the initial values (Dynare 7.2, Octave 8.4)
DYNARE = [({}, 25, (679.1704768225, -0.04000656948512, 0.4328403829634), -14.8557), ({"kalman_algo": 2}, 25, (679.1704768225, -0.04000656948512, 0.4328403829634), -14.8557), ({"lik_init": 3, "diffuse_filter": True}, 25, (679.1704768225, -0.04000656948512, 0.4328403829634), -14.8557),
          ({"lik_init": 2}, 25, (682.9238983928, 0.5474202638094, 0.5261309627463), -16.0278), ({"lik_init": 4}, 25, (2693.709303833, 0.4718869553321, 0.5141353477329), -23.7595), ({}, 0.1, (0.01086672762916, -0.04000656948512, 0.4328403829634), -14.8557),
          ({"lik_init": 2, "Harvey_scale_factor": 0}, 25, (5.95012883947, -0.2110715955284, 0.4056731605016), -25.4567)]


@pytest.mark.parametrize("kw, scale, shocks, posterior", DYNARE)
def test_replicates_dynare(tmp_path, kw, scale, shocks, posterior):
    m = model(tmp_path, AR % (1, scale))
    m._replicate_dynare_bugs = True
    est = Estimation(m, data={"y": Y}, heteroskedastic_filter=True, **kw)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        assert abs(est.log_posterior(est.x0) - posterior) < 6e-5
        s = smoother.smooth(m, data={"y": Y}, heteroskedastic_filter=True, replicate_dynare_bugs=True, **kw)
    assert bugs(w) == {HET}
    np.testing.assert_allclose(s.shocks[:3, 0], shocks, rtol=1e-9)


UNIT = """var x w q y1 y2;
varexo e v u1 u2;
model(linear);
x = x(-1) + e + 0.3*v + 0.5*q(-1);
w = 0.8*w(-1) + v + 0.4*q(-1);
q = 0.5*q(-1) + v;
y1 = x + w + u1;
y2 = w - 0.5*q + u2;
end;
shocks;
var e; stderr 1;
var v; stderr 0.7;
corr e, v = 0.3;
var u1; stderr 0.5;
var u2; stderr 0.3;
%s
end;
heteroskedastic_shocks;
var e; periods 1; scales %s;
var v; periods 1; scales 3;
end;
varobs %s;
estimated_params;
stderr u1, 0.5, normal_pdf, 0.5, 0.1;
end;
"""
FIS = "filter_initial_state;\nx(0) = 2;\nw(0) = -1;\nq(0) = 1.5;\nend;\n"


@pytest.mark.parametrize("algo", [0, 4])
@pytest.mark.parametrize("obs", [["y1"], ["y1", "y2"]])
@pytest.mark.parametrize("a0", [(0, 0, 0), (2, -1, 1.5)])
@pytest.mark.parametrize("corr", [False, True])
def test_unit_root(tmp_path, algo, obs, a0, corr):
    """A diffuse start with stationary states beside the random walk; also with a filter_initial_state block, whose value the multivariate
    diffuse smoother moved one period too far."""
    if corr and len(obs) == 1:
        pytest.skip("one series")
    A, B = np.array([[1, 0, .5], [0, .8, .4], [0, 0, .5]]), np.array([[1, .3], [0, 1], [0, 1.]])
    k = len(obs)
    Z, H = np.array([[1, 1, 0], [0, 1, -.5]])[:k], np.diag([.25, .09])[:k, :k]
    if corr:
        H = H + np.array([[0, .06], [.06, 0]])
    Q = np.array([[1, .21], [.21, .49]])
    s = np.diag([6, 3.])
    P0 = np.zeros((3, 3))
    P0[1:, 1:] = solve_discrete_lyapunov(A[1:, 1:], B[1:] @ Q @ B[1:].T)
    data = (np.cumsum(np.random.default_rng(1).normal(size=(12, 2)), 0) * [1, .4] + [4, 1])[:, :k]
    ll, mean, _, M = joint(A, B, Z, H, [s @ Q @ s] + [Q] * 11, P0, a0, data, flat=True)
    text = UNIT % ("corr u1, u2 = 0.4;" if corr else "", 6, " ".join(obs)) + (FIS if any(a0) else "")
    m = model(tmp_path, text)
    d = {n: data[:, i] for i, n in enumerate(obs)}
    kw = dict(data=d, heteroskedastic_filter=True, diffuse_filter=True, kalman_algo=algo)
    est = Estimation(m, lik_init=3, **kw)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        np.testing.assert_allclose(est.log_likelihood(est.x0), ll, rtol=1e-10)
        r = smoother.smooth(m, **kw)
    np.testing.assert_allclose(np.r_[r.init_state[:3], r.shocks[:, :2].ravel()], mean, atol=1e-9)
    np.testing.assert_allclose(r.smoothed[:, :3], [x @ mean for x in M[1:]], atol=1e-9)


def test_infinite_variance_alone_is_not_the_bug(tmp_path):
    """Variances of period 1 that move the random walk only: the diffuse likelihood is the same, no warning."""
    text = UNIT % ("", 6, "y1 y2")
    m = model(tmp_path, text.replace("var v; periods 1; scales 3;\n", "").replace("corr e, v = 0.3;\n", ""))
    data = np.cumsum(np.random.default_rng(1).normal(size=(12, 2)), 0)
    est = Estimation(m, data={"y1": data[:, 0], "y2": data[:, 1]}, heteroskedastic_filter=True, lik_init=3, diffuse_filter=True)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        a = est.log_likelihood(est.x0)
        m._replicate_dynare_bugs = True
        np.testing.assert_allclose(est.log_likelihood(est.x0), a, rtol=1e-11)
    assert not bugs(w)


OCCBIN = AR.replace("var x y;", "var x y i;").replace("model(linear);", "model;").replace("y = x + u;", """y = x + u;
[name='pol', relax='zlb'] i = 0.5*x;
[name='pol', bind='zlb'] i = -1000;""") + """steady_state_model;
x = 0; y = 0; i = 0;
end;
occbin_constraints;
name 'zlb'; bind i <= -1000; relax i > -1000;
end;
occbin_setup;
"""


@pytest.mark.parametrize("first", [1, 4])
@pytest.mark.parametrize("known", [False, True])
def test_occbin(tmp_path, first, known):
    """A constraint that never binds: the linear answer, whichever period the piecewise filter starts in; the bound of an early stop is above it."""
    ll, mean, _, _ = ar(1, 25, 0.0 if known else 1 / (1 - .81))
    m = model(tmp_path, OCCBIN % (1, 25))
    kw = {"lik_init": 2, "Harvey_scale_factor": 0} if known else {}
    est = OccbinEstimation(m, data={"y": Y}, heteroskedastic_filter=True, occbin={"likelihood.first_period_occbin_update": first}, **kw)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        np.testing.assert_allclose(est.log_likelihood(est.x0), ll, rtol=1e-9)
    assert bugs(w) == ({HET} if first > 1 else set())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert est.rejection_log_posterior(est.x0, 1e6) >= est.log_posterior(est.x0)
        s = est.occbin_smoother(est.x0)
        np.testing.assert_allclose(s.shocks[:, 0], mean[1:], atol=1e-8)
        np.testing.assert_allclose(s.linear_shocks[:, 0], mean[1:], atol=1e-8)
        m._replicate_dynare_bugs = True
        if not known:
            np.testing.assert_allclose(est.occbin_smoother(est.x0).linear_shocks[0, 0], 679.1704768225006, rtol=1e-8)
        assert (abs(est.log_likelihood(est.x0) - ll) > 0.5) == (first > 1)


LAGGED = """var q x z y;
varexo e u;
model(linear);
q = e;
x = 0.9*x(-1) + e + 0.5*q(-1);
z = q(-1) + 0.2*x(-1);
y = x + u;
end;
shocks;
var e; stderr 1;
var u; stderr 0.5;
end;
filter_initial_state;
q(0) = %s;
x(0) = %s;
end;
varobs y;
"""


@pytest.mark.parametrize("q0, x0, kw, dynare", [      # z in period 1, smoothed and updated (Dynare 7.2, Octave 8.4)
    (3, 0, {}, (1.708886127185, 1.376109215017)), (3, -2, {}, (1.901510711695, 1.926552901024)), (3, -2, {"kalman_algo": 2}, (1.901510711695, 1.926552901024)),
    (3, -2, {"lik_init": 2, "Harvey_scale_factor": 0}, (2.6, 8.4672))])
def test_redux_keeps_the_initial_state(tmp_path, q0, x0, kw, dynare):
    m = model(tmp_path, LAGGED % (q0, x0))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        full = smoother.smooth(m, data={"y": Y}, **kw)
    assert not bugs(w)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        redux = smoother.smooth(m, data={"y": Y}, smoother_redux=True, **kw)
        old = smoother.smooth(m, data={"y": Y}, smoother_redux=True, replicate_dynare_bugs=True, **kw)
    assert bugs(w) == {REDUX}
    for k in ("SmoothedVariables", "UpdatedVariables"):
        np.testing.assert_allclose(getattr(redux, k)["z"], getattr(full, k)["z"], atol=1e-12)
        np.testing.assert_allclose(getattr(old, k)["z"][1:], getattr(full, k)["z"][1:], atol=1e-12)
    np.testing.assert_allclose([old.SmoothedVariables["z"][0], old.UpdatedVariables["z"][0]], dynare, rtol=1e-10)
    A, B = np.array([[0, 0], [.5, .9]]), np.ones((2, 1))
    P0 = np.zeros((2, 2)) if kw.get("lik_init") else solve_discrete_lyapunov(A, B @ B.T)
    _, mean, _, _ = joint(A, B, np.array([[0, 1.]]), np.array([[.25]]), [np.eye(1)] * 10, P0, [q0, x0], Y[:, None])
    np.testing.assert_allclose(redux.SmoothedVariables["z"][0], mean[0] + 0.2 * mean[1], rtol=1e-10)


def test_redux_with_zero_initial_state_does_not_warn(tmp_path):
    m = model(tmp_path, LAGGED % (0, 0))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        smoother.smooth(m, data={"y": Y}, smoother_redux=True)
    assert not bugs(w)


# --------------------------------------------------------------------- Harvey_scale_factor below the variance of the ordinary shocks
#: lik_init = 2: P = 10 where the ordinary shocks alone have 25; with 0.0025 in period 1 the formula gives 10 - 25 + 0.0025 < 0
SMALL = AR.replace("stderr 1;", "stderr 5;")


@pytest.mark.parametrize("algo", [1, 2])
def test_no_covariance_matrix_left(tmp_path, algo):
    """The filter over (x, y) from the nearest matrix to ``10 I - R Q R'`` with the shocks of period 1 on top, written out."""
    T, R, Q = np.array([[.9, 0], [.9, 0]]), np.array([[1, 0], [1, 1.]]), np.diag([25, .25])
    w, V = np.linalg.eigh(10 * np.eye(2) - R @ Q @ R.T)
    P, a, ll = (V * np.maximum(w, 0)) @ V.T + R @ np.diag([.0025, .25]) @ R.T, np.zeros(2), 0.0
    assert w[0] < -30
    for y in Y:
        F, e = P[1, 1], y - a[1]
        ll -= 0.5 * (np.log(2 * np.pi * F) + e * e / F)
        a, P = T @ (a + P[:, 1] * e / F), T @ (P - np.outer(P[:, 1], P[:, 1]) / F) @ T.T + R @ Q @ R.T
    m = model(tmp_path, SMALL % (1, 0.01))
    kw = dict(lik_init=2, kalman_algo=algo, heteroskedastic_filter=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        est = Estimation(m, data={"y": Y}, **kw)
        np.testing.assert_allclose(est.log_likelihood(est.x0), ll, rtol=1e-10)
        for redux in (False, True):
            s = smoother.smooth(m, data={"y": Y}, smoother_redux=redux, smoothed_state_uncertainty=True, **kw)
            assert abs(s.shocks[0, 0]) < 0.05 and s.State_uncertainty[0, 0].min() > -1e-10


TWO = """var x w c y q s; varexo e u; parameters rho a; rho=%s; a=0.5;
model(linear); x=rho*x(-1)+e; w=a*w(-1)+0.3*x(-1)+u; c=x+0.3*w; y=0.4*x-w; q=x+2*u; s=0.7*w(-1)+e; end;
shocks; var e; stderr 5; var u; stderr 4; var c; stderr 1; var y; stderr 1; %s end;
heteroskedastic_shocks; var e; periods 1; scales 0.01; end;
varobs c y; estimated_params; a, 0.5, normal_pdf, 0.5, 0.1; end;
"""


@pytest.mark.parametrize("rho, lik_init", [(0.8, 2), (1.0, 5)])
@pytest.mark.parametrize("corr", ["", "corr c, y = 0.4;"])
def test_likelihood_and_all_smoothers_agree(tmp_path, rho, lik_init, corr):
    m, data = model(tmp_path, TWO % (rho, corr)), np.cumsum(np.random.default_rng(0).normal(size=(12, 2)), 0) * 3
    data = {"c": data[:, 0], "y": data[:, 1]}
    lik, runs = [], {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for algo in (1, 2):
            kw = dict(lik_init=lik_init, kalman_algo=algo, heteroskedastic_filter=True)
            lik.append(Estimation(m, data=data, **kw).log_likelihood([0.5]))
            for redux in (False, True):
                runs[algo, redux] = s = smoother.smooth(m, data=data, smoother_redux=redux, smoothed_state_uncertainty=True, **kw)
                assert min(np.linalg.eigvalsh(s.State_uncertainty[:, :, t])[0] for t in range(12)) > -1e-9
    assert np.isfinite(lik[0]) and lik[1] == pytest.approx(lik[0], abs=1e-9)
    for redux in (False, True):
        np.testing.assert_allclose(runs[1, redux].smoothed, runs[2, redux].smoothed, atol=1e-8)
        np.testing.assert_allclose(runs[1, redux].shocks, runs[1, False].shocks, atol=1e-8)
        np.testing.assert_allclose(runs[1, redux].smoothed[:, :4], runs[1, False].smoothed[:, :4], atol=1e-8)
    # the reduced smoother rebuilds q from the states, the observed variables and the shocks as DsgeSmoother.m, in period 1 too
    s = runs[1, True]
    C = s.G[4, :4] @ np.linalg.pinv(s.G[:4, :4])
    np.testing.assert_allclose(s.smoothed[:, 4], s.smoothed[:, :4] @ C + s.shocks @ (s.H[4] - C @ s.H[:4]), atol=1e-8)


def test_a_covariance_matrix_is_left_as_it_is():
    from pydyn import heteroskedastic as H
    r = np.random.default_rng(3)
    for k in range(50):
        R, A = r.normal(size=(5, 2)), r.normal(size=(5, 5))
        P, Q, Q1 = A @ A.T + R @ R.T, np.eye(2), np.diag(r.uniform(0, 3, 2))
        change = H.first_period_change(R, Q, Q1)
        got = H.valid_first_prediction(P, change, np.array([1, 1, 1, 0, 0], bool))
        D = R @ (Q1 - Q) @ R.T
        assert got.tobytes() == (P + (D + D.T) / 2).tobytes()
        bad = H.valid_first_prediction(0.01 * np.eye(5), H.first_period_change(R, Q, 0 * Q), np.array([1, 1, 1, 0, 0], bool))
        assert np.linalg.eigvalsh(bad)[0] > -1e-12
        S = 0.01 * np.eye(3) - R[:3] @ R[:3].T
        w, V = np.linalg.eigh(S)
        np.testing.assert_allclose(bad[:3, :3], (V * np.maximum(w, 0)) @ V.T, atol=1e-12)


@pytest.mark.parametrize("first", [1, 4])
def test_occbin_without_a_covariance_matrix(tmp_path, first):
    m = model(tmp_path, OCCBIN.replace("stderr 1;", "stderr 5;") % (1, 0.01))
    est = OccbinEstimation(m, data={"y": Y}, heteroskedastic_filter=True, lik_init=2, occbin={"likelihood.first_period_occbin_update": first})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        v, s = est.log_likelihood(est.x0), est.occbin_smoother(est.x0)
        plain = Estimation(model(tmp_path, SMALL % (1, 0.01), "p"), data={"y": Y}, heteroskedastic_filter=True, lik_init=2)
        if first > 1:                       # (from period 1 on the piecewise filter takes P for the state of period 0: Dynare's convention)
            assert v == pytest.approx(plain.log_likelihood(plain.x0), abs=1e-8)
            np.testing.assert_allclose(s.linear_shocks[0, 0], smoother.smooth(plain.model, data={"y": Y}, heteroskedastic_filter=True, lik_init=2, kalman_algo=2).shocks[0, 0], atol=1e-9)
    assert np.isfinite(v) and np.isfinite(s.linear_shocks).all()
