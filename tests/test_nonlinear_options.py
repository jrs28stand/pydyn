# This file is part of pydyn. GPL-3.0-or-later (see LICENSE).
"""observation_trends, heteroskedastic_filter and endogenous_prior with the nonlinear filters (pydyn.nonlinear_options): against the exact
Kalman filter with a covariance matrix per period and an independent particle filter (tests/nlf_reference.py), and against estimations
that must give the same numbers."""
import dataclasses
import warnings

import numpy as np
import pytest

import nlf_reference as R
import pydyn
from pydyn import _ckernel, dynare_bugs as DB
from pydyn import nonlinear_filters as nlf
from pydyn import nonlinear_options as nlo
from pydyn.estimation import Estimation, EstimationError
from pydyn.nonlinear_estimation import NonlinearEstimation
from pydyn.octave_rng import make_stream

pytestmark = pytest.mark.filterwarnings("ignore")
needs_korder = pytest.mark.skipif(not pydyn.korder.have_mex(), reason="k-order library with Dynare's MEX files not built")
T = 40
TREND = "observation_trends; c (g); y (g*rho); end;\n"
#: the first period is changed too, one shock is switched off for some periods
HET = "heteroskedastic_shocks; var e; periods 1:4 16:25; scales 3 2; var u; periods 22:30; values 0; end;\n"
LINEAR = """var x w c y; varexo e u; parameters rho a g b; rho=0.8; a=0.5; g=0.004; b=0.3;
model; x=rho*x(-1)+e; w=a*w(-1)+0.3*x(-1)+u; c=x+b*w; y=0.4*x-w+0.5*u; end;
steady_state_model; x=0; w=0; c=0; y=0; end;
shocks; var e; stderr 0.02; var u; stderr 0.01; var c; stderr 0.01; var y; stderr 0.012; end;
varobs c y; estimated_params; rho, beta_pdf, 0.8, 0.05; a, beta_pdf, 0.5, 0.1; end;
"""
GROWTH = """var c k z y; varexo e u; parameters rho a be de g; rho=0.8; a=0.36; be=0.98; de=0.1; g=0.004;
model; 1/c=be/c(+1)*(a*exp(z(+1))*k^(a-1)+1-de); c+k=exp(z)*k(-1)^a+(1-de)*k(-1)+u; z=rho*z(-1)+e; y=exp(z)*k(-1)^a; end;
steady_state_model; z=0; k=((1/be-1+de)/a)^(1/(a-1)); c=k^a-de*k; y=k^a; end;
shocks; var e; stderr 0.02; var u; stderr 0.01; var c; stderr 0.01; var y; stderr 0.01; end;
varobs c y; estimated_params; rho, beta_pdf, 0.8, 0.05; a, beta_pdf, 0.36, 0.02; end;
"""
THETA = {LINEAR: np.array([0.78, 0.55]), GROWTH: np.array([0.79, 0.355])}


@pytest.fixture
def model(tmp_path):
    def make(text, order=2):
        p = tmp_path / f"m{len(list(tmp_path.glob('*.mod')))}.mod"
        p.write_text(text + (f"stoch_simul(order={order}, irf=0, noprint);\n" if order > 2 else ""))
        return pydyn.Model(pydyn.run_preprocessor(p))
    return make


def data(level=(0.0, 0.0), seed=0, trend=(0.0, 0.0)):
    r = np.random.default_rng(seed)
    z, out = 0.0, []
    for t in range(T):
        z = 0.8 * z + 0.02 * r.normal()
        out.append([level[0] + 0.5 * z + 0.01 * r.normal() + trend[0] * (t + 1), level[1] + z + 0.012 * r.normal() + trend[1] * (t + 1)])
    return np.array(out)


def growth_data(**kw):
    k = ((1 / 0.98 - 1 + 0.1) / 0.355) ** (1 / (0.355 - 1))
    return data((k ** 0.355 - 0.1 * k, k ** 0.355), **kw)


def columns(Y):
    return {"c": Y[:, 0], "y": Y[:, 1]}


def nonlinear(m, Y, order=2, **kw):
    kw.setdefault("filter_algorithm", "nlkf")
    return NonlinearEstimation(m, columns(Y), order=order, rng="numpy", **kw)


FILTERS = ["sis", "apf", "cpf", "gf", "gmf", "nlkf"]


# ------------------------------------------------------------------------------------------ the filters alone
def path_of(mod, T, seed=0, constants=False):
    """Models that differ by the covariance matrix of the shocks (one of them singular) and, on request, by the constant."""
    r = np.random.default_rng(seed)
    F = r.standard_normal((mod.q, mod.q))
    Qs = [mod.Q, 6 * mod.Q, np.diag([0.0] + [1.0] * (mod.q - 1)), F @ F.T]
    kinds = [dataclasses_like(mod, Q, 3.0 if constants and j else 1.0) for j, Q in enumerate(Qs)]
    pick = np.r_[1, r.integers(0, 4, T - 1)]
    return [kinds[j] for j in pick]


def dataclasses_like(mod, Q, c):
    out = R.Quadratic(mod.gx, mod.gu, Q, mod.H, mod.gxx, mod.guu, mod.gxu, c * mod.c)
    return out


def with_path(mod, mods):
    rf, made = mod.reduced_form(), {}
    for x in mods:
        made.setdefault(id(x), dataclasses.replace(x.reduced_form(), StateVectorMean=None, StateVectorVariance=None))
    rf.path = [made[id(x)] for x in mods]
    return rf


def run(name, rf, Y, seed=0, **opts):
    return nlf.FILTERS[name](rf, Y, 1, nlf.ParticleOptions(filter_algorithm=name, **opts), make_stream("numpy", seed))


@pytest.mark.parametrize("dims", [(2, 2, 2, False), (5, 2, 3, True), (2, 3, 2, True)])
@pytest.mark.parametrize("pattern", ["none", "mixed"])
def test_deterministic_filters_are_exact_on_linear_models(dims, pattern):
    m = R.make(*dims[:3], 10, 0.2, dims[3])
    Y = R.gaps(R.simulate(m, 60, np.random.default_rng(1)), pattern, 2)
    mods = path_of(m, 60)
    exact, rf = R.kalman(m, Y, [x.Q for x in mods]), with_path(m, mods)
    assert abs(exact.sum() - R.kalman(m, Y).sum()) > 5
    for name, kw in (("nlkf", {}), ("nlkf", {"proposal_approximation": "cubature"}), ("gf", {}), ("gmf", {"mixture_state_variables": 1})):
        np.testing.assert_allclose(run(name, rf, Y, **kw)[1], exact, rtol=0, atol=1e-8, err_msg=f"{name} {kw}")


@pytest.mark.parametrize("name, kw", [("sis", {}), ("sis", {"resampling": "generic", "pruning": True}), ("apf", {}), ("cpf", {}),
                                      ("cpf", {"cpf_weights": "murrayjonesparslow"})])
def test_particle_likelihoods_are_unbiased_on_linear_models(name, kw):
    m = R.make(2, 2, 2, 10, 0.5)
    Y = R.simulate(m, 10, np.random.default_rng(3))
    Y[:, 4] = np.nan
    mods = path_of(m, 10)
    exact, rf = R.kalman(m, Y, [x.Q for x in mods]).sum(), with_path(m, mods)
    e = np.exp([-run(name, rf, Y, s, number_of_particles=200, **kw)[0] - exact for s in range(400)])
    assert abs(e.mean() - 1) < 4 * e.std(ddof=1) / 20


@pytest.mark.parametrize("name", FILTERS)
def test_order_2_against_the_reference(name):
    """Curved models whose shock variances and constants (the risk correction) change from period to period."""
    m = R.make(3, 2, 2, 12, 0.4, curvature=0.01 if name == "nlkf" else 0.05)
    Y = R.gaps(R.simulate(m, 60, np.random.default_rng(4)), "random", 3)
    mods = path_of(m, 60, constants=True)
    ref = np.mean([R.particle(m, Y, 60000, s, by_period=mods).sum() for s in range(4)])
    kw = {"number_of_particles": {"cpf": 2000}.get(name, 20000)}
    if name in ("gf", "gmf"):
        kw.update(distribution_approximation="montecarlo", number_of_particles=5000)
    got = np.mean([-run(name, with_path(m, mods), Y, s, **kw)[0] for s in range(3)])
    assert abs(got - ref) < (0.5 if name == "nlkf" else 1.0), (got, ref)


# ------------------------------------------------------------------------------------------ from the .mod file
def exact_linear(theta, Y, Qs, Q):
    rho, a = theta
    gx = np.array([[rho, 0], [0.3, a], [rho + 0.09, 0.3 * a], [0.4 * rho - 0.3, -a]])
    gu = np.array([[1, 0], [0, 1], [1, 0.3], [0.4, -0.5]])
    return R.kalman(R.Quadratic(gx, gu, Q, np.diag([0.01, 0.012]) ** 2), Y.T, Qs).sum()


def test_trends_and_shock_variances_of_the_mod_file(model):
    """The slopes depend on an estimated parameter.  The first period's variance counts, unlike in Dynare's Kalman filter
    (heteroskedastic-first-period)."""
    th, Y = THETA[LINEAR], data(seed=1)
    m = model(LINEAR + HET + TREND)
    Q = np.diag([0.02 ** 2, 0.01 ** 2])
    Qs = [Q.copy() for _ in range(T)]
    for t in range(T):
        Qs[t][0, 0] *= 9 if t < 4 else 4 if 15 <= t < 25 else 1
        Qs[t][1, 1] *= 0 if 21 <= t < 30 else 1
    exact = exact_linear(th, Y, Qs, Q)
    Z = Y + np.arange(1, T + 1)[:, None] * [0.004, 0.004 * th[0]]
    for name in ("nlkf", "gf"):
        assert nonlinear(m, Z, filter_algorithm=name, heteroskedastic_filter=True).log_likelihood(th) == pytest.approx(exact, abs=1e-6)
    assert nonlinear(m, Z).log_likelihood(th) == pytest.approx(exact_linear(th, Y, None, Q), abs=1e-6)
    kf = Estimation(m, columns(Z), heteroskedastic_filter=True)
    assert kf.log_likelihood(th) == pytest.approx(exact, abs=1e-6)
    m._replicate_dynare_bugs = True
    kalman = kf.log_likelihood(th)
    m._replicate_dynare_bugs = False
    assert kalman == pytest.approx(exact_linear(th, Y, [Q] + Qs[1:], Q), abs=1e-6)
    assert abs(kalman - exact) > 0.01
    enkf = nonlinear(m, Z, filter_algorithm="enkf", enkf_members=2000, heteroskedastic_filter=True).log_likelihood(th)
    assert abs(enkf - exact) < 0.1


def test_first_obs_counts_periods_and_trends_from_the_file(model):
    th, Y = THETA[LINEAR], data(seed=1, trend=(0.004, 0.003))
    m = model(LINEAR + HET + TREND)
    kw = dict(first_obs=8, nobs=25, heteroskedastic_filter=True)
    a = Estimation(m, columns(Y), **kw).log_likelihood(th)
    assert nonlinear(m, Y, **kw).log_likelihood(th) == pytest.approx(a, abs=1e-5)


@pytest.mark.parametrize("name", FILTERS + ["enkf"])
def test_unchanged_variances_change_nothing(model, name):
    """Scales of one: bit for bit the likelihood without the option."""
    Y, th = growth_data(), THETA[GROWTH]
    m = model(GROWTH + HET.replace("scales 3 2", "scales 1 1").replace("values 0", "values 0.01"))
    a = [nonlinear(m, Y, filter_algorithm=name, number_of_particles=300, heteroskedastic_filter=h).log_likelihood(th) for h in (False, True)]
    assert a[0] == a[1]


@pytest.mark.parametrize("order", [2, pytest.param(3, marks=needs_korder), pytest.param(4, marks=needs_korder)])
def test_permanent_expectations_over_the_whole_sample(model, order):
    """Changed variances in all the periods, expected by the agents: the estimation of the model with these variances, but for the
    initial distribution (the normal one), which is imposed here."""
    Y, th = growth_data(), THETA[GROWTH]
    a = nonlinear(model(GROWTH + f"heteroskedastic_shocks; var e; periods 1:{T}; scales 3; end;\n", order), Y, order,
                  heteroskedastic_filter=True, heteroskedastic_expectations="permanent")
    b = nonlinear(model(GROWTH.replace("var e; stderr 0.02", "var e; stderr 0.06"), order), Y, order)
    ra, rb = a.reduced_form(th), b.reduced_form(th)
    assert abs(ra.path[0].constant - ra.constant).max() > 1e-5
    rb.StateVectorMean, rb.StateVectorVariance = ra.StateVectorMean, ra.StateVectorVariance
    for name in FILTERS:
        x, y = (run(name, r, Y.T, number_of_particles=300)[0] for r in (ra, rb))
        assert x == pytest.approx(y, abs=1e-9), name


def test_rules_are_solved_once_per_set_of_variances(model, monkeypatch):
    m, Y, th = model(GROWTH + HET), growth_data(), THETA[GROWTH]
    count = []
    solve = NonlinearEstimation._rules
    monkeypatch.setattr(NonlinearEstimation, "_rules", lambda self, *a: count.append(1) or solve(self, *a))
    values = {}
    for expectations, n in (("normal", 1), ("permanent", 5)):       # normal, e x 3, e x 2, e x 2 without u, without u
        for name in ("nlkf", "enkf"):
            e = nonlinear(m, Y, filter_algorithm=name, heteroskedastic_filter=True, heteroskedastic_expectations=expectations)
            count.clear()
            values[expectations, name] = e.log_likelihood(th)
            assert len(count) == n
            r = e.reduced_form(th)
            assert len({id(p) for p in r.path}) == 5
            assert all(np.array_equal(p.steadystate, r.steadystate) for p in r.path)
            assert all(np.array_equal(p.constant, r.constant) for p in r.path) == (expectations == "normal")
    for name in ("nlkf", "enkf"):
        assert 1e-4 < abs(values["normal", name] - values["permanent", name]) < 5


@pytest.mark.parametrize("expectations", ["normal", "permanent"])
def test_numpy_and_compiled_code_agree(model, monkeypatch, expectations):
    m, Y, th = model(GROWTH + HET + TREND), growth_data(), THETA[GROWTH]
    kw = dict(heteroskedastic_filter=True, number_of_particles=300, heteroskedastic_expectations=expectations)
    a = [nonlinear(m, Y, filter_algorithm=n, **kw).log_likelihood(th) for n in FILTERS]
    monkeypatch.setattr(_ckernel, "_lib", None)
    monkeypatch.setattr(_ckernel, "_tried", True)
    b = [nonlinear(m, Y, filter_algorithm=n, **kw).log_likelihood(th) for n in FILTERS]
    np.testing.assert_allclose(a, b, rtol=1e-9)


# ------------------------------------------------------------------------------------------ endogenous prior
@pytest.mark.parametrize("variances", ["solution", "first_order"])
def test_endogenous_prior_of_a_linear_model(model, variances):
    m, th = model(LINEAR + TREND), THETA[LINEAR]
    Y = data(seed=2, trend=(0.004, 0.003))
    for gap in (False, True):
        Z = Y.copy()
        if gap:
            Z[[3, 9], 0] = np.nan
        linear = Estimation(m, columns(Z), endogenous_prior=True)
        e = nonlinear(m, Z, endogenous_prior=True, endogenous_prior_variances=variances)
        plain = nonlinear(m, Z)
        assert e._endogenous_prior(th) == pytest.approx(linear._endogenous_prior(th), abs=1e-9)
        assert e.log_posterior(th) == pytest.approx(plain.log_posterior(th) + e._endogenous_prior(th), abs=1e-9)
        assert abs(e._endogenous_prior(th)) > 1


@pytest.mark.parametrize("order", [2, pytest.param(3, marks=needs_korder)])
def test_endogenous_prior_uses_the_variances_of_the_solution(model, order):
    """Against the variances of a long pruned simulation, in a model with large shocks."""
    from pydyn.simulate import simulate
    m = model(GROWTH.replace("var e; stderr 0.02", "var e; stderr 0.15"), order)
    Y, th = growth_data(), THETA[GROWTH]
    e = nonlinear(m, Y, order, endogenous_prior=True)
    dr, Q = e.full_order2_rules(th)
    V = {o: np.diag(nlo.model_variances(m, dr, Q, e._obs_decl, o, e.options)) for o in (1, order)}
    ex = np.random.default_rng(0).standard_normal((400000, 2)) * np.sqrt(np.diag(Q))
    sim = simulate(dr, ex, order=order, pruning=True)[1000:, e._obs_decl].var(axis=0)
    np.testing.assert_allclose(V[order], sim, rtol=0.015)
    assert np.all(np.abs(V[1] / sim - 1) > 0.03)
    first = nonlinear(m, Y, order, endogenous_prior=True, endogenous_prior_variances="first_order")
    assert first._endogenous_prior(th) != e._endogenous_prior(th)


@needs_korder
def test_endogenous_prior_without_a_formula(model):
    m, Y, th = model(GROWTH, 4), growth_data(), THETA[GROWTH]
    with pytest.raises(NotImplementedError, match="orders 2 and 3 only"):
        nonlinear(m, Y, 4, endogenous_prior=True)
    assert np.isfinite(nonlinear(m, Y, 4, endogenous_prior=True, endogenous_prior_variances="first_order").log_posterior(th))


def test_endogenous_prior_needs_a_stationary_model(model):
    m = model(LINEAR.replace("w=a*w(-1)+0.3*x(-1)+u", "w=w(-1)+a*x(-1)+u"))
    e = nonlinear(m, data(), endogenous_prior=True, nonlinear_filter_initialization=3)
    with pytest.raises(EstimationError, match="non-stationary"):
        e.log_posterior(THETA[LINEAR])


# ------------------------------------------------------------------------------------------ smoother, mode, chains
def test_ensemble_smoother(model):
    """On a linear model: the Kalman smoother with the same options."""
    from pydyn.smoother import smooth
    th, Y = THETA[LINEAR], data(seed=3, trend=(0.004, 0.003))
    m = model(LINEAR + HET + TREND)
    exact = smooth(m, estimation=Estimation(m, columns(Y), heteroskedastic_filter=True), theta=th, data=columns(Y))
    U = np.column_stack([exact.SmoothedShocks[v] for v in m.exo_names])
    for expectations in ("normal", "permanent"):
        s = nonlinear(m, Y, filter_algorithm="enkf", enkf_members=3000, heteroskedastic_filter=True,
                      heteroskedastic_expectations=expectations).smoother(th)
        assert np.max(np.abs(s.shocks - U) / [0.02, 0.01]) < 0.15
        assert np.max(np.abs(s.shocks[21:30, 1])) < 1e-12                # the shock that is switched off
        np.testing.assert_allclose(s.trend, np.arange(1, T + 1)[:, None] * [0.004, 0.004 * th[0]], rtol=1e-12)
        assert np.max(s.replay_gap) < 1e-3
        obs = s.smoothed[:, [m.endo_names.index(v) for v in ("c", "y")]]
        np.testing.assert_allclose(obs + s.trend + s.measurement_errors, Y, atol=1e-10)


def test_mode_and_chain(model):
    """Linear model: the estimates of the ordinary Kalman filter with the same options."""
    m = model(LINEAR + HET + TREND)
    Y = data(seed=3, trend=(0.004, 0.003))
    kw = dict(heteroskedastic_filter=True, endogenous_prior=True)
    a, b = Estimation(m, columns(Y), **kw), nonlinear(m, Y, **kw)
    ma, mb = a.mode(), b.mode()
    np.testing.assert_allclose(mb.x, ma.x, atol=1e-3)
    ca, cb = (e.sample(mode=x, replic=60, seed=1) for e, x in ((a, ma), (b, ma)))
    np.testing.assert_allclose(cb.draws, ca.draws, atol=1e-6)


# ------------------------------------------------------------------------------------------ online sampler
def test_online_sampler_removes_the_trend(model):
    from pydyn.online import online_filter
    flat = TREND.replace("g*rho", "g")
    Y, up = data(seed=4), 0.004 * np.arange(1, T + 1)[:, None]
    a, b = Estimation(model(LINEAR + flat), columns(Y + up)), Estimation(model(LINEAR), columns(Y))
    pa, pb = (online_filter(e, e.x0, dict(particles=60)).particles for e in (a, b))
    np.testing.assert_allclose(pa, pb, atol=1e-9)


def test_online_sampler_uses_the_variances_of_the_period(model):
    """Changed in all periods: the sampler of the model with these variances (the initial distribution does not depend on them)."""
    from pydyn.online import online_filter
    Y = growth_data()
    het = GROWTH + f"heteroskedastic_shocks; var e; periods 1:{T}; scales 8; end;\n"
    kw = dict(nonlinear_filter_initialization=3, initial_state_prior_std=1e-4, nobs=5)
    p = {}
    for x in ("permanent", "normal"):
        e = nonlinear(model(het), Y, heteroskedastic_filter=True, heteroskedastic_expectations=x, **kw)
        p[x] = online_filter(e, e.x0, dict(particles=200)).particles
    e = nonlinear(model(GROWTH.replace("var e; stderr 0.02", "var e; stderr 0.16")), Y, **kw)
    np.testing.assert_allclose(p["permanent"], online_filter(e, e.x0, dict(particles=200)).particles, atol=1e-9)
    assert not np.allclose(p["permanent"], p["normal"], atol=1e-9)


def test_online_sampler_weighs_the_prior_draws(model, monkeypatch):
    """The endogenous prior as weights of the initial particles: one that rules out half of the draws leaves the other half."""
    from pydyn.online import online_filter
    e = Estimation(model(LINEAR), columns(data(seed=4)), endogenous_prior=True)
    monkeypatch.setattr(e, "_endogenous_prior", lambda th: 0.0 if th[0] > 0.8 else -1e4)
    r = online_filter(e, e.x0, dict(particles=200))
    plain = online_filter(Estimation(e.model, columns(data(seed=4)), endogenous_prior=False), e.x0, dict(particles=200))
    assert r.history[0][0].mean() > plain.history[0][0].mean()
    assert np.mean(r.history[0][0] > 0.78) > 0.9


# ------------------------------------------------------------------------------------------ messages and whole runs
def caught(f):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = f()
    return out, [str(x.message) for x in w if issubclass(x.category, nlo.NonlinearExtensionWarning)]


def test_replicate_dynare_bugs(model):
    """Dynare 7.2 stops with trends and heteroskedastic shocks at order 2, and ignores the endogenous prior (run under Octave)."""
    Y, th = growth_data(), THETA[GROWTH]
    for text, kw, message in ((TREND, {}, "does not support trends"),
                              (HET, {"heteroskedastic_filter": True}, "only supported with the Kalman filter/smoother")):
        m = model(GROWTH + text)
        m._replicate_dynare_bugs = True
        with pytest.raises(NotImplementedError, match=message):
            nonlinear(m, Y, filter_algorithm="sis", **kw)
    m = model(GROWTH)
    m._replicate_dynare_bugs = True
    e, said = caught(lambda: nonlinear(m, Y, filter_algorithm="sis", number_of_particles=300, endogenous_prior=True))
    assert len(said) == 1 and "ignored here too" in said[0]
    assert e.log_posterior(th) == nonlinear(m, Y, filter_algorithm="sis", number_of_particles=300).log_posterior(th)


def test_refused_settings(model):
    m, Y = model(GROWTH + HET), growth_data()
    with pytest.raises(EstimationError, match="heteroskedastic_expectations must be 'normal' or 'permanent'"):
        nonlinear(m, Y, heteroskedastic_filter=True, heteroskedastic_expectations="rational")
    with pytest.raises(EstimationError, match="needs the option heteroskedastic_filter"):
        nonlinear(m, Y, heteroskedastic_expectations="permanent")
    with pytest.raises(EstimationError, match="Scale and value defined for the same shock"):
        nonlinear(model(GROWTH + "heteroskedastic_shocks; var e; periods 3; values 0.1; var e; periods 2:3; scales 2; end;\n"), Y,
                  heteroskedastic_filter=True)
    with pytest.raises(NotImplementedError, match="prefilter"):
        nonlinear(m, Y, prefilter=True)
    with pytest.raises(NotImplementedError, match="dsge_var"):
        nonlinear(m, Y, dsge_var=0.5)


COMMAND = "estimation(order=2, datafile='d.csv', nograph, filter_algorithm=nlkf, mode_compute=4, mh_replic=%d, mh_nblocks=1%s);\n"


@pytest.fixture
def whole(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    np.savetxt("d.csv", growth_data(trend=(0.004, 0.003)), delimiter=",", header="c,y", comments="", fmt="%.15g")

    def go(text, **kw):
        (tmp_path / "run.mod").write_text(GROWTH + HET + TREND + text)
        return caught(lambda: pydyn.dynare("run.mod", **kw))
    return go


def test_whole_run(whole, model):
    r, said = whole("options_.particle.heteroskedastic_expectations = 'permanent';\n"
                    "options_.particle.endogenous_prior_variances = 'first_order';\n"
                    + COMMAND % (50, ", heteroskedastic_filter, endogenous_prior"))
    assert len(said) == 3                                         # once per run and option
    mode = [float(r.oo_["posterior_mode"]["parameters"][k]) for k in ("rho", "a")]
    e = nonlinear(model(GROWTH + HET + TREND), growth_data(trend=(0.004, 0.003)), heteroskedastic_filter=True, endogenous_prior=True,
                  heteroskedastic_expectations="permanent", endogenous_prior_variances="first_order", mode_compute=4)
    np.testing.assert_allclose(mode, e.mode().x, atol=1e-6)
    assert np.nansum(r.M_["heteroskedastic_shocks"]["Qscale"]) == 9 * 4 + 4 * 10
    exact, _ = whole(COMMAND % (0, ", heteroskedastic_filter, endogenous_prior"), octave_exact=True)
    default, _ = whole(COMMAND % (0, ", heteroskedastic_filter, endogenous_prior"))
    np.testing.assert_allclose(*([float(x.oo_["posterior_mode"]["parameters"][k]) for k in ("rho", "a")] for x in (exact, default)), atol=1e-4)


@pytest.mark.parametrize("option", ["forecast=4", "smoother", "filtered_vars"])
def test_no_forecast_and_no_smoother(whole, option):
    with pytest.raises(pydyn.results.ResultsError, match="no smoother and no forecast"):
        whole(COMMAND % (0, ", heteroskedastic_filter, " + option))


def test_ensemble_filter_selected_in_the_mod_file(whole, model):
    """options_.particle.enkf = true in a run of pydyn.dynare, with the three options."""
    r, said = whole("options_.debug = 1;\noptions_.particle.enkf = true;\noptions_.particle.enkf_members = 150;\n"
                    + (COMMAND % (0, ", heteroskedastic_filter, endogenous_prior")).replace("mode_compute=4", "mode_compute=0, cova_compute=0"))
    e = nonlinear(model(GROWTH + HET + TREND), growth_data(trend=(0.004, 0.003)), filter_algorithm="enkf", enkf_members=150,
                  heteroskedastic_filter=True, endogenous_prior=True)
    assert float(r.oo_["likelihood_at_initial_parameters"]) == pytest.approx(-e.log_posterior(e.x0), abs=1e-6)
    assert len(said) == 3
