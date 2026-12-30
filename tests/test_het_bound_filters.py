"""heteroskedastic_shocks in the likelihoods that solve for the shocks (conditional_likelihood, OccBin's inversion filter: Dynare bug
heteroskedastic-filter-ignored) and in pydyn's ensemble and particle filters for a bound."""
import re
import warnings

import numpy as np
import pytest

import pydyn
from pydyn import enkf as en
from pydyn.estimation import Estimation, EstimationError
from pydyn.obc_pf import regime_particle_filter
from pydyn.occbin_estimation import OccbinEstimation
from test_obc_pf import RHO, _simulate, nk                                    # noqa: F401  (nk: fixture)

pytestmark = pytest.mark.filterwarnings("ignore")
IGNORED = "heteroskedastic-filter-ignored"
Y = np.array([[1.2, .3], [.4, .5], [-.6, .1], [-1.5, -.7], [-.8, -.9], [.3, .2], [.9, .6], [1.1, -.1], [-.2, -.4], [-.9, .35]])
HET = "heteroskedastic_shocks;\nvar e; periods 1 4:6; scales 3 0.5;\nvar v; periods 2:3; values 0.4;\nend;\n"
#: one shock off in some periods, both in one
OFF = "heteroskedastic_shocks;\nvar e; periods 1 4:6; scales 3 0;\nvar v; periods 5:7; values 0;\nend;\n"
LINEAR = """var x w y1 y2%s;
varexo e v;
model;
x = 0.8*x(-1) + e + 0.2*v;
w = 0.5*w(-1) + v + 0.3*x(-1);
y1 = x + 0.5*w%s;
y2 = w - 0.3*x;
%send;
steady_state_model;
x = 0; w = 0; y1 = 0; y2 = 0;%s
end;
shocks;
var e; stderr 1;
var v; stderr 0.7;
%s
end;
varobs y1 y2;
estimated_params;
stderr e, 1, normal_pdf, 1, 0.1;
end;
"""


def bound(level):
    return ("[name='pol', relax='zlb'] i = 0.5*x;\n[name='pol', bind='zlb'] i = %s;\n" % level,
            " i = 0;\nend;\noccbin_constraints;\nname 'zlb'; bind i <= %s-1e-8; relax 0.5*x > %s+1e-8;" % (level, level))


@pytest.fixture
def make(tmp_path):
    def f(het="", level=None, extra=""):
        if level is None:
            t = LINEAR % ("", "", "", "", extra)
        else:
            eq, cons = bound(level)
            t = LINEAR % (" i", " - 0.1*i" if level == "-0.3" else "", eq, cons, extra) + "occbin_setup;\n"
        p = tmp_path / f"m{len(list(tmp_path.glob('*.mod')))}.mod"
        p.write_text(t + het)
        return pydyn.Model(pydyn.run_preprocessor(p))
    return f


def cols(Z=Y):
    return {"y1": Z[:, 0], "y2": Z[:, 1]}


def bugs(f):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = f()
    return out, [m for m in re.findall(r"#dynare-bug-(\S+?)\.(?:\s|$)", " ".join(str(x.message) for x in w)) if m.startswith("heterosk")]


# ------------------------------------------------------------------------- the likelihoods that solve for the shocks
@pytest.mark.parametrize("presample, theirs", [(0, -19.1611), (2, -15.3204)])
def test_conditional_likelihood(make, presample, theirs):
    """The Kalman filter from a known initial state is the exact answer; Dynare 7.2 (Octave 8.4) gives the same with and without the option."""
    m = make(HET, extra="corr e, v = 0.3;")
    kw = dict(data=cols(), heteroskedastic_filter=True, presample=presample)
    est = Estimation(m, conditional_likelihood=True, **kw)
    exact = Estimation(m, lik_init=2, Harvey_scale_factor=0, **kw)
    for octave in (False, True):
        with pydyn.reflapack.octave_exact(octave):
            got, ids = bugs(lambda: est.log_likelihood(est.x0))
        np.testing.assert_allclose(got, exact.log_likelihood(est.x0), rtol=1e-10)
        assert ids == [IGNORED]
        m._dynare_bug_seen = set()
    total, each = est._minus_loglik(est.x0, return_lik=True)
    np.testing.assert_allclose(np.sum(each), total, rtol=1e-13)
    m._replicate_dynare_bugs = True
    got, ids = bugs(lambda: est.log_posterior(est.x0))
    assert abs(got - theirs) < 6e-5 and ids == [IGNORED]


@pytest.mark.parametrize("solver", [{}, {"obc_method": "news"}])
def test_inversion_filter_without_a_binding_constraint(make, solver):
    m = make(HET, "-1000")
    kw = dict(data=cols(), heteroskedastic_filter=True)
    exact = Estimation(make(HET), lik_init=2, Harvey_scale_factor=0, **kw)
    est = OccbinEstimation(m, obc_filter="inversion", **solver, **kw)
    got, ids = bugs(lambda: est.log_likelihood(est.x0))
    np.testing.assert_allclose(got, exact.log_likelihood(est.x0), rtol=1e-8)
    assert ids == [IGNORED]


@pytest.mark.parametrize("presample, theirs", [(0, -19.6019), (2, -15.554)])
def test_inversion_filter_with_the_bound(make, monkeypatch, presample, theirs):
    m = make(HET, "-0.3")
    ref = OccbinEstimation(m, data=cols(), obc_filter="inversion", presample=presample)
    r0 = ref.run_filter(ref.x0)
    est = OccbinEstimation(m, data=cols(), obc_filter="inversion", presample=presample, heteroskedastic_filter=True)
    r = est.run_filter(est.x0)
    assert np.array_equal(r.filtered_errs, r0.filtered_errs)
    sd = np.tile([1, .7], (10, 1))
    sd[0, 0], sd[3:6, 0], sd[1:3, 1] = 3, .5, .4
    z0, z = r0.filtered_errs / [1, .7], r0.filtered_errs / sd
    change = np.log([1, .7]) - np.log(sd) + (z0 ** 2 - z ** 2) / 2
    np.testing.assert_allclose(-r.lik, -r0.lik + change.sum(axis=1), rtol=1e-10)
    np.testing.assert_allclose(r.LIK, r.lik[presample:].sum(), rtol=1e-13)
    monkeypatch.setattr("pydyn.occbin_filter._compiled_ivf", lambda *a: None)
    np.testing.assert_allclose(est.run_filter(est.x0).LIK, r.LIK, rtol=1e-9)
    m._replicate_dynare_bugs = True
    assert abs(est.log_posterior(est.x0) - theirs) < 6e-5


def test_inversion_filter_with_gaps_and_shocks_switched_off(make):
    """The first shock goes with the first series: it may be off where that series is missing, and only there."""
    m = make(OFF, "-1000")
    with pytest.raises(EstimationError, match="switches the shock e off in period 4"):
        est = OccbinEstimation(m, data=cols(), obc_filter="inversion", heteroskedastic_filter=True)
        est.log_likelihood(est.x0)
    est = OccbinEstimation(m, data=cols(), obc_filter="inversion", heteroskedastic_filter=True, presample=7)
    assert np.isfinite(est.log_likelihood(est.x0))
    Z = Y.copy()
    Z[3:6, 0] = Z[4:7, 1] = np.nan
    est = OccbinEstimation(m, data=cols(Z), obc_filter="inversion", heteroskedastic_filter=True)
    r = est.run_filter(est.x0)
    sd = np.tile([1, .7], (10, 1))
    sd[0, 0] = 3
    seen = np.isfinite(Z)
    dens = np.where(seen, -np.log(sd) - 0.5 * np.log(2 * np.pi) - 0.5 * (np.where(seen, r.filtered_errs, 0) / sd) ** 2, 0).sum(axis=1)
    jac = [np.linalg.slogdet(np.array([[1.0, .7], [-.3, .94]])[np.ix_(s, s)])[1] if s.any() else 0.0 for s in seen]
    np.testing.assert_allclose(-r.lik, dens - jac, atol=1e-9)
    with pytest.raises(EstimationError, match="switches the shock e off in period 4"):
        e = Estimation(make(OFF), data=cols(), conditional_likelihood=True, heteroskedastic_filter=True)
        e.log_likelihood(e.x0)


def test_shock_that_the_inversion_filter_does_not_use(make):
    m = make("shocks(overwrite);\nvar e; stderr 1;\nvar v; stderr 0;\nend;\n" + HET, "-1000")
    est = OccbinEstimation(m, data=cols(), obc_filter="piecewise_kalman", heteroskedastic_filter=True)
    est.ivf_mapping = np.array([0])
    with pytest.raises(EstimationError, match="gives v a variance in some periods"):
        est._ivf_variances(np.diag([1.0, 0.0]))


def test_smoothed_shocks_of_the_inversion_filter(tmp_path):
    """A run of the .mod file: the option no longer stops the smoother, whose shocks do not depend on the variances."""
    eq, cons = bound("-0.3")
    text = LINEAR % (" i", " - 0.1*i", eq, cons, "")
    (tmp_path / "dat2.m").write_text("".join(f"y{i + 1}=[{';'.join(map(str, Y[:, i]))}];\n" for i in (0, 1)))
    out = []
    for name, h in (("a", ""), ("b", ",heteroskedastic_filter")):
        (tmp_path / f"{name}.mod").write_text(text + HET + "occbin_setup(likelihood_inversion_filter,smoother_inversion_filter);\n"
                                              f"estimation(datafile=dat2,nobs=10,mode_compute=0,mh_replic=0,nograph,smoother{h}) x;\n")
        r = pydyn.dynare(str(tmp_path / f"{name}.mod"), quiet=True)
        out.append(np.ravel(r.oo_["SmoothedShocks"]["e"]))
    np.testing.assert_allclose(out[0], out[1], rtol=1e-12)


# --------------------------------------------------------------------- ensemble and particle filters: linear, against Kalman
ME = "var y1; stderr 0.3;\nvar y2; stderr 0.2;"


def gaps(kind):
    Z = Y.copy()
    if kind == "gaps":
        Z[2, 0] = Z[6, 1] = np.nan
        Z[4] = np.nan
    elif kind == "late":                                                       # nothing in period 1, the second series from period 5
        Z[0] = np.nan
        Z[:4, 1] = np.nan
    return Z


@pytest.mark.parametrize("het", [HET, OFF], ids=["changed", "off"])
@pytest.mark.parametrize("kind", ["full", "gaps", "late"])
@pytest.mark.parametrize("order", [1, 2])
def test_filters_on_a_linear_model(make, het, kind, order):
    kw = dict(data=cols(gaps(kind)), heteroskedastic_filter=True, presample=1)
    exact = Estimation(make(het, extra=ME), **kw)
    L = exact.log_likelihood(exact.x0)
    plain = Estimation(make(het, extra=ME), **dict(kw, heteroskedastic_filter=False)).log_likelihood(exact.x0)
    assert abs(L - plain) > 0.25
    m = make(het, "-1000", ME)
    e = OccbinEstimation(m, obc_filter="enkf", obc_method="news", obc_order=order, **kw)
    a, ids = bugs(lambda: e.log_likelihood(e.x0))
    assert abs(a - L) < (0.01 if order == 1 else 0.05) and ids == []             # its error without the option too
    M = 3 if het is HET else 30
    p = [OccbinEstimation(m, obc_filter="particle", obc_method="news", obc_order=order, obc_pf_seed=s, obc_pf_particles=800 if M == 3 else 300, **kw)
         for s in range(M)]
    r = [x.run_filter(x.x0) for x in p]
    if M == 3:
        assert abs(np.mean([-x.LIK for x in r]) - L) < 0.12
    else:                                    # no shock at all in two periods: the particles cannot follow the data, much noise but no bias
        ratio = np.exp([-x.LIK - L for x in r])
        assert abs(ratio.mean() - 1) < 4 * ratio.std() / np.sqrt(M) and ratio.std() < 4
    np.testing.assert_allclose([x.lik.sum() - x.lik[:1].sum() for x in r], [x.LIK for x in r], rtol=1e-12)
    if order == 1:
        g = OccbinEstimation(m, obc_filter="enkf", obc_method="news", obc_enkf_density="importance", obc_enkf_members=1500, **kw)
        assert abs(g.log_likelihood(g.x0) - L) < (0.15 if het is HET else 0.6)
        s = e.smoother(e.x0)
        k = pydyn.smoother.smooth(exact.model, data=cols(gaps(kind)), heteroskedastic_filter=True)
        np.testing.assert_allclose(s.shocks, k.shocks[:, :2], atol=0.01)


def test_occbin_members(make):
    kw = dict(data=cols(), heteroskedastic_filter=True, obc_filter="enkf", obc_enkf_members=60)
    m = make(HET, "-0.3", ME)
    a, b = (OccbinEstimation(m, obc_method=x, **kw) for x in ("occbin", "news"))
    np.testing.assert_allclose(a.log_likelihood(a.x0), b.log_likelihood(b.x0), rtol=1e-6)


@pytest.mark.parametrize("name", ["enkf", "particle"])
@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("het", [HET, OFF], ids=["changed", "off"])
def test_compiled_filters_are_the_python_code(make, monkeypatch, name, order, het):
    m = make(het, "-0.3", ME)
    kw = dict(data=cols(gaps("gaps")), heteroskedastic_filter=True, obc_filter=name, obc_method="news", obc_order=order)
    kw["obc_enkf_members" if name == "enkf" else "obc_pf_particles"] = 200
    est = OccbinEstimation(m, **kw)
    a = est.run_filter(est.x0)
    monkeypatch.setenv("PYDYN_OBC_KERNEL", "0")
    est = OccbinEstimation(m, **kw)
    b = est.run_filter(est.x0)
    np.testing.assert_allclose(a.lik, b.lik, rtol=1e-7, atol=1e-8)
    assert np.max(a.binding_share) > 0.5


def test_equal_variances_change_nothing(make):
    """The option without a change of the variances: the same numbers."""
    m, h = make("", "-0.3", ME), make("heteroskedastic_shocks;\nvar e; periods 2:4; scales 1;\nend;\n", "-0.3", ME)
    for name in ("enkf", "particle"):
        kw = dict(data=cols(), obc_filter=name, obc_method="news")
        a, b = OccbinEstimation(m, **kw), OccbinEstimation(h, heteroskedastic_filter=True, **kw)
        np.testing.assert_allclose(a.log_likelihood(a.x0), b.log_likelihood(b.x0), rtol=1e-9)


# ------------------------------------------------------------------------------ with the bound: against the exact likelihood
def _exact(tr, rows, Y, R, sig, scale, G=3001, width=12):
    """As test_obc_pf._exact, with the standard deviation ``sig * scale[t]`` of the innovations of period t."""
    sda = sig / np.sqrt(1 - RHO ** 2)
    a = np.linspace(-width, width, G) * sda
    d = a[1] - a[0]
    g = tr.step(np.zeros((tr.dim, G)), (a / sig)[None])[0][rows]
    f, ll = np.exp(-0.5 * (a / sda) ** 2) / sda / np.sqrt(2 * np.pi), 0.0
    for y, c in zip(Y.T, scale):
        K = np.exp(-0.5 * ((a[:, None] - RHO * a[None]) / (sig * c)) ** 2) / (sig * c) / np.sqrt(2 * np.pi) * d
        f, o = K @ f, np.isfinite(y)
        if o.any():
            v = np.diag(R)[o]
            lp = -0.5 * ((y[o][:, None] - g[o]) ** 2 / v[:, None]).sum(axis=0) - 0.5 * np.log(2 * np.pi * v).sum()
            f = f * np.exp(lp - lp.max())
            z = f.sum() * d
            f, ll = f / z, ll + lp.max() + np.log(z)
    return ll


@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("kind", ["full", "gaps", "late"])
def test_particle_filter_with_the_bound_is_exact(nk, order, kind):              # noqa: F811
    tr, rows = nk(order=order)
    Z, R, B = _simulate(tr, rows, 4, 60, 0.01)
    assert B.mean() > 0.1
    scale = np.ones(60)
    scale[0], scale[1:4], scale[10:25], scale[30:36] = 2.0, 0.6, 1.6, 0.5
    if kind == "gaps":
        Z[np.random.default_rng(1).random(Z.shape) < 0.3] = np.nan
        Z[:, 20:24] = np.nan
    elif kind == "late":
        Z[:, :2], Z[1, :15] = np.nan, np.nan
    L, L1 = (_exact(tr, rows, Z, R, 0.006, s) for s in (scale, np.ones(60)))
    assert abs(L - L1) > 2
    kw = dict(obs_rows=rows, Qs=[np.eye(1) * s ** 2 for s in scale])
    r = [regime_particle_filter(tr, Z, R, np.eye(1), 500, s, **kw).log_likelihood for s in range(4)]
    assert abs(np.mean(r) - L) < 0.5
    ll, _, _ = en.particle_filter(tr, Z, R, np.eye(1), 4000, 0, proposal="guided", **kw)
    assert abs(ll - L) < 0.6


def test_few_particles_are_unbiased(nk):                                       # noqa: F811
    """The start, the look-ahead and the draws with the variances of their periods: a mistake in one of them shows here."""
    tr, rows = nk(order=1)
    Z, R, _ = _simulate(tr, rows, 4, 6, 0.05)
    Z[:, 0], Z[1, 1:4] = np.nan, np.nan
    scale = np.array([2.5, 0.4, 2.0, 0.5, 1.5, 1.0])
    L = _exact(tr, rows, Z, R, 0.006, scale)
    Qs = [np.eye(1) * s ** 2 for s in scale]
    r = np.exp([regime_particle_filter(tr, Z, R, np.eye(1), 30, s, obs_rows=rows, Qs=Qs, check=False).log_likelihood - L for s in range(300)])
    assert abs(r.mean() - 1) < 4 * r.std() / np.sqrt(300) and r.std() < 1.5
