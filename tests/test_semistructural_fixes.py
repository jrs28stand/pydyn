"""Rulings of group H (25 December 2026): the 16 Dynare bugs of the semi-structural tools.  Each test runs both branches, the
corrected default and ``replicate_dynare_bugs``, against values that do not come from pydyn: textbook formulas written here, hand
values, a second Gibbs sampler; and checks the warning."""
import warnings

import numpy as np
import pytest
from scipy import stats

import pydyn
from pydyn import semistructural as ss
from pydyn.matlab import MatlabError
from pydyn.semistructural import cherry

NOBS = 100

MODEL = """// --+ options: json=compute, stochastic +--
var y s v p q r x u z;
varexo e1 e5 ev ep ex1 ex (used='estimationonly') exx exu exz;
parameters a b m g h k;
a = 0.5; b = 0.25; m = 0.9; g = 0.4; h = 0.6; k = 0.7;
model;
[name='e1'] y = a*x + b*u(-1) + e1;
[name='e5'] s = m*x(-1) + e5;
[name='sign'] v = g*x - diff(z) - log(u) - z/2 + ev;
[name='lags'] p = h*x(-1) + k*diff(z) + x(+1) + ep;
[name='res'] q = k*u + ex1 + ex;
[name='lead'] r = h*x(+1);
[name='x'] x = 0.5*x(-1) + exx;
[name='u'] u = 0.5*u(-1) + exu;
[name='z'] z = 0.5*z(-1) + exz;
end;
"""

SYSTEM = """// --+ options: json=compute, stochastic +--
var y s;
varexo x u e1 e5;
parameters a b m;
a = 0.5; b = 0.25; m = 0.9;
model;
[name='e1'] y = a*x + b*u(-1) + e1;
[name='e5'] s = m*x(-1) + e5;
end;
"""


def workspace(folder, text, name):
    (folder / f"{name}.mod").write_text(text)
    return pydyn.dynare(folder / f"{name}.mod")


@pytest.fixture
def model(tmp_path):
    return workspace(tmp_path, MODEL, "m")


@pytest.fixture
def system(tmp_path):
    return workspace(tmp_path, SYSTEM, "sys")


def mode(ws, replicate):
    """What ``pydyn.dynare(..., replicate_dynare_bugs=replicate)`` leaves on the model, as at the start of a run."""
    ws.model._replicate_dynare_bugs, ws.model._dynare_bug_seen = replicate, set()


@pytest.fixture(autouse=True)
def bug_warnings():
    """The DynareBugWarnings of the test."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        yield w


def warned(w, ws, bug_id):
    """Whether this run warned of ``bug_id``; the text says which behaviour the run uses."""
    got = [str(x.message) for x in w if issubclass(x.category, pydyn.DynareBugWarning) and bug_id in str(x.message)]
    seen = (bug_id, ws.model._replicate_dynare_bugs) in ws.model._dynare_bug_seen
    if seen:
        assert any(("REPRODUCING" in m) == ws.model._replicate_dynare_bugs for m in got)
    return seen


def columns():
    r = np.random.default_rng(7)
    x, z = 2 + r.standard_normal(NOBS), 3 + 0.3 * r.standard_normal(NOBS)
    u, ex1 = 2 + 0.4 * r.standard_normal(NOBS), r.standard_normal(NOBS)
    e = r.multivariate_normal([0, 0], [[1.0, 0.8], [0.8, 1.0]], NOBS)
    lag = lambda v: np.concatenate([[v[0]], v[:-1]])
    y = 0.5 * x + 0.25 * lag(u) + e[:, 0]
    s = 0.9 * lag(x) + 0.5 * e[:, 1]
    v = np.concatenate([[0.0], 2 * x[1:] - np.diff(z) - np.log(u[1:]) - z[1:] / 2])      # true g = 2, no error
    return {"y": y, "s": s, "v": v, "x": x, "u": u, "z": z, "ex1": ex1, "p": np.zeros(NOBS), "q": np.zeros(NOBS),
            "r": np.zeros(NOBS), "e1": np.zeros(NOBS), "ex": np.ones(NOBS)}


def series(ws, c, names):
    return ss.dseries(np.column_stack([c[n] for n in names]), "2000Q1", list(names), workspace=ws)


def param(ws, name):
    return float(np.ravel(ws.M_["params"])[list(ws.model.param_names).index(name)])


def system_xy(c):
    """The stacked system of e1 and e5: (y, X) with the columns a, b, m and T = NOBS - 1."""
    T = NOBS - 1
    X = np.zeros((2 * T, 3))
    X[:T, 0], X[:T, 1], X[T:, 2] = c["x"][1:], c["u"][:-1], c["x"][:-1]
    return np.concatenate([c["y"][1:], c["s"][1:]]), X, T


def fgls(Y, X, T):
    """Zellner's iterated feasible GLS: (beta, covariance of beta, residuals T x 2)."""
    beta = np.linalg.lstsq(X, Y, rcond=None)[0]
    for _ in range(200):
        E = (Y - X @ beta).reshape(2, T).T
        W = np.kron(np.linalg.inv(E.T @ E / T), np.eye(T))
        beta = np.linalg.solve(X.T @ W @ X, X.T @ W @ Y)
    E = (Y - X @ beta).reshape(2, T).T
    W = np.kron(np.linalg.inv(E.T @ E / T), np.eye(T))
    return beta, np.linalg.inv(X.T @ W @ X), E


# ----------------------------------------------------------------------------- estimators
def test_term_sign(model, bug_warnings):
    c = columns()
    ds = series(model, c, ["v", "x", "z", "u"])
    mode(model, True)
    ss.dyn_ols(model, ds, eqtags=["sign"])
    assert abs(param(model, "g") - 2) > 1e-3 and warned(bug_warnings, model, "ols-term-sign-dropped")
    mode(model, False)
    ss.dyn_ols(model, ds, eqtags=["sign"])
    assert param(model, "g") == pytest.approx(2, rel=1e-12) and warned(bug_warnings, model, "ols-term-sign-dropped")
    mode(model, False)
    ss.dyn_ols(model, series(model, c, ["y", "x", "u"]), eqtags=["e1"])          # no subtracted term
    assert not warned(bug_warnings, model, "ols-term-sign-dropped")


@pytest.mark.parametrize("bug", ["sur-standard-errors", "sur-durbin-watson"])
def test_sur_statistics(system, bug_warnings, bug):
    c = columns()
    ds = series(system, c, ["y", "s", "x", "u"])
    beta, cov, E = fgls(*system_xy(c))
    field, want = (("stderr", np.sqrt(np.diag(cov))) if bug == "sur-standard-errors" else
                   ("dw", np.sum(np.diff(E, axis=0) ** 2) / np.sum(E ** 2)))
    mode(system, True)
    ss.sur(system, ds, eqtags=["e1", "e5"], model_name="old")
    assert not np.allclose(np.ravel(system.oo_["sur"]["old"][field]), want, rtol=0.02) and warned(bug_warnings, system, bug)
    mode(system, False)
    ss.sur(system, ds, eqtags=["e1", "e5"], model_name="new")
    o = system.oo_["sur"]["new"]
    np.testing.assert_allclose(np.ravel(o["beta"]), beta, rtol=1e-5)
    np.testing.assert_allclose(np.ravel(o[field]), want, rtol=1e-5)
    assert warned(bug_warnings, system, bug)
    mode(system, False)
    ss.sur(system, ds, eqtags=["e1"], model_name="one")                    # one equation: Dynare's formulas are right
    assert not warned(bug_warnings, system, bug)


def test_update_params(model, bug_warnings):
    c = columns()
    ds = series(model, c, ["y", "x", "u"])
    mode(model, True)
    ss.dyn_ols(model, ds, eqtags=["e1"], update_params=False)
    assert param(model, "a") != 0.5 and warned(bug_warnings, model, "dyn-ols-update-params")
    mode(model, False)
    model.set_M("params", np.array([0.5, 0.25, 0.9, 0.4, 0.6, 0.7]).reshape(-1, 1))
    ss.dyn_ols(model, ds, eqtags=["e1"], update_params=False)
    assert param(model, "a") == 0.5 and param(model, "b") == 0.25
    X = np.column_stack([c["x"][1:], c["u"][:-1]])                      # the estimates are still reported
    np.testing.assert_allclose(np.ravel(model.oo_["ols"]["e1"]["beta"]), np.linalg.lstsq(X, c["y"][1:], rcond=None)[0])
    assert warned(bug_warnings, model, "dyn-ols-update-params")


def test_pooled_ols_without_common(system, bug_warnings):
    c = columns()
    ds = series(system, c, ["y", "s", "x", "u"])
    mode(system, True)
    with pytest.raises(MatlabError, match="cellstr"):
        ss.pooled_ols(system, ds)
    assert warned(bug_warnings, system, "pooled-ols-no-common")
    mode(system, False)
    ss.pooled_ols(system, ds)                                            # plain OLS equation by equation
    Y, X, T = system_xy(c)
    np.testing.assert_allclose(np.ravel(system.oo_["ols"]["e1"]["beta"]), np.linalg.lstsq(X[:T, :2], Y[:T], rcond=None)[0])
    np.testing.assert_allclose(np.ravel(system.oo_["ols"]["e5"]["beta"]), np.linalg.lstsq(X[T:, 2:], Y[T:], rcond=None)[0])
    assert warned(bug_warnings, system, "pooled-ols-no-common")


def test_nested_param_names(system, bug_warnings):
    ds = series(system, columns(), ["y", "s", "x", "u"])
    mode(system, True)
    ss.dyn_ols(system, ds, eqtags=["e5"], param_names=[["m", "nope"]])
    assert warned(bug_warnings, system, "ols-param-names-unchecked")
    mode(system, False)
    with pytest.raises(MatlabError, match="nope"):
        ss.dyn_ols(system, ds, eqtags=["e5"], param_names=[["m", "nope"]])
    assert warned(bug_warnings, system, "ols-param-names-unchecked")
    mode(system, False)
    ss.dyn_ols(system, ds, eqtags=["e5"], param_names=[["m"]])
    with pytest.raises(MatlabError, match="nope"):                          # no name at all found: Dynare stops too
        ss.dyn_ols(system, ds, eqtags=["e5"], param_names=[["nope"]])
    assert not warned(bug_warnings, system, "ols-param-names-unchecked")


# ----------------------------------------------------------------------------- samplers
def gibbs(ws, ds, ndraws=6000, **kw):
    return ss.surgibbs(ws, ds, ["a", "b", "m"], np.zeros(3), 1e6 * np.eye(3), ndraws, 500, 1, **kw)


def own_gibbs(Y, X, T, ndraws=6000, discard=500):
    """The textbook sampler of Zellner's model, flat prior: Sigma | beta ~ inverse Wishart(E'E, T), beta | Sigma normal."""
    r = np.random.default_rng(11)
    beta, out = np.zeros(3), []
    for i in range(ndraws):
        E = (Y - X @ beta).reshape(2, T).T
        Sigma = stats.invwishart.rvs(df=T, scale=E.T @ E, random_state=r)
        W = np.kron(np.linalg.inv(Sigma), np.eye(T))
        V = np.linalg.inv(X.T @ W @ X + 1e-6 * np.eye(3))
        beta = r.multivariate_normal(V @ X.T @ W @ Y, V)
        if i >= discard:
            out.append(beta)
    return np.array(out)


def test_surgibbs_posterior(system, bug_warnings):
    c = columns()
    ds = series(system, c, ["y", "s", "x", "u"])
    Y, X, T = system_xy(c)
    draws = own_gibbs(Y, X, T)
    mode(system, True)
    gibbs(system, ds, model_name="old")
    assert warned(bug_warnings, system, "surgibbs-wishart-scale")
    old = np.sqrt(np.diag(system.oo_["surgibbs"]["old"]["posterior"]["variance"]["beta"]))
    assert np.all(draws.std(axis=0) / old > 5)             # too small by up to sqrt(T) = 9.9
    mode(system, False)
    gibbs(system, ds, model_name="new")
    assert warned(bug_warnings, system, "surgibbs-wishart-scale")
    o = system.oo_["surgibbs"]["new"]["posterior"]
    sd = np.sqrt(np.diag(o["variance"]["beta"]))
    np.testing.assert_allclose(sd, draws.std(axis=0, ddof=1), rtol=0.05)
    np.testing.assert_allclose(sd, np.sqrt(np.diag(fgls(Y, X, T)[1])), rtol=0.08)          # and the GLS standard errors
    assert np.all(np.abs(np.ravel(o["mean"]["beta"]) - draws.mean(axis=0)) < 0.1 * sd)


def test_surgibbs_eqtags(system, bug_warnings):
    ds = series(system, columns(), ["y", "s", "x", "u"])
    mode(system, True)
    gibbs(system, ds, 600, eqtags=["nothere"], model_name="old")
    assert system.oo_["surgibbs"]["old"]["neqs"] == 2 and warned(bug_warnings, system, "surgibbs-tags-ignored")
    mode(system, False)
    gibbs(system, ds, 600, eqtags=["e1", "e5"], model_name="all")           # all the equations: nothing differs
    assert not warned(bug_warnings, system, "surgibbs-tags-ignored")
    with pytest.raises(MatlabError):
        gibbs(system, ds, 600, eqtags=["nothere"], model_name="bad")
    gibbs(system, ds, 600, eqtags=["e1", "e5"][::-1], model_name="new")
    assert system.oo_["surgibbs"]["new"]["neqs"] == 2 and warned(bug_warnings, system, "surgibbs-tags-ignored")


def test_surgibbs_sigma(system, bug_warnings):
    c = columns()
    ds = series(system, c, ["y", "s", "x", "u"])
    before = np.array(system.M_["Sigma_e"], float)
    mode(system, True)
    gibbs(system, ds, 600, model_name="old")
    np.testing.assert_array_equal(np.array(system.M_["Sigma_e"], float), before)
    assert warned(bug_warnings, system, "surgibbs-sigma-not-stored")
    mode(system, False)
    gibbs(system, ds, 600, model_name="new")
    Y, X, T = system_xy(c)
    E = (Y - X @ np.ravel(system.oo_["surgibbs"]["new"]["posterior"]["mean"]["beta"])).reshape(2, T).T
    idx = [list(system.model.exo_names).index(n) for n in ("e1", "e5")]
    # Dynare averages the residuals of the draw before each kept one, so this is not exact
    np.testing.assert_allclose(np.array(system.M_["Sigma_e"], float)[np.ix_(idx, idx)], E.T @ E / T, rtol=1e-3)
    assert warned(bug_warnings, system, "surgibbs-sigma-not-stored")


def test_surgibbs_five_arguments(tmp_path, bug_warnings):
    c = columns()

    def run(folder, *extra, replicate=False):
        folder.mkdir()
        ws = workspace(folder, SYSTEM, "sys")
        mode(ws, replicate)
        ds = series(ws, c, ["y", "s", "x", "u"])
        try:
            ss.surgibbs(ws, ds, ["a", "b", "m"], np.zeros(3), np.eye(3), 50, *extra)
        finally:
            assert warned(bug_warnings, ws, "surgibbs-five-arguments") == (not extra)
        return ws.oo_["surgibbs"]["surgibbs_model_number_1"]["betadraws"]

    with pytest.raises(MatlabError, match="thin"):
        run(tmp_path / "old", replicate=True)
    five = run(tmp_path / "five")
    assert five.shape == (50, 3)
    np.testing.assert_array_equal(five, run(tmp_path / "seven", 0, 1))


def test_density_bandwidth(system, bug_warnings):
    ds = series(system, columns(), ["y", "s", "x", "u"])

    def estimate(name):
        ss.olsgibbs(system, ds, "e5", [0.0], [[100.0]], 1.0, 4, 4000, 0, 1, model_name=name)
        o = system.oo_["olsgibbs"][name]
        draws = o["draws"][:, 0]
        x, f = o["posterior"]["density"]["m"].T
        h = (4 / (3 * len(draws))) ** 0.2 * draws.std(ddof=1)            # Silverman's rule, no repeated draw
        return x, f, stats.norm.pdf((x[:, None] - draws[None, :]) / h).mean(axis=1) / h

    mode(system, True)
    x, f, direct = estimate("old")
    assert np.max(np.abs(f - direct)) > 0.05 * direct.max() and warned(bug_warnings, system, "gibbs-density-unsorted")
    mode(system, False)
    x, f, direct = estimate("new")
    assert np.max(np.abs(f - direct)) < 0.01 * direct.max() and warned(bug_warnings, system, "gibbs-density-unsorted")


# ----------------------------------------------------------------------------- plot_contributions, evaluate, cherrypick
def test_contribution_params(model, bug_warnings):
    c = columns()
    one = series(model, c, ["y", "x", "u", "e1"])
    base = dict(c, x=np.zeros(NOBS), u=np.ones(NOBS))
    zero = series(model, base, ["y", "x", "u", "e1"])
    want = np.column_stack([0.5 * c["x"][1:], 0.25 * (c["u"][:-1] - 1)])      # a*x and b*u(-1) against the baseline
    mode(model, True)
    got, names = ss.plot_contributions(model, "e1", one, zero)
    assert not np.allclose(got[1:, names.index("u") + 1], want[:, 1])
    assert warned(bug_warnings, model, "contributions-parameter-names")
    assert any(x.category is ss.DynareWarning and "overwritten" in str(x.message) for x in bug_warnings)   # names them
    mode(model, False)
    got, names = ss.plot_contributions(model, "e1", one, zero)
    np.testing.assert_allclose(got[1:, names.index("x") + 1], want[:, 0], atol=1e-14)
    np.testing.assert_allclose(got[1:, names.index("u") + 1], want[:, 1], atol=1e-14)
    np.testing.assert_allclose(got[1:, 0], want.sum(axis=1), atol=1e-14)
    assert warned(bug_warnings, model, "contributions-parameter-names")


def test_contribution_lead_message(model, bug_warnings):
    ds = series(model, columns(), ["r", "x"])
    mode(model, True)
    with pytest.raises(MatlabError, match="lineno"):
        ss.plot_contributions(model, "lead", ds, ds)
    assert warned(bug_warnings, model, "contributions-lead-message")
    mode(model, False)
    with pytest.raises(MatlabError, match="cannot have leads in equation r = ") as err:
        ss.plot_contributions(model, "lead", ds, ds)
    assert "lineno" not in str(err.value) and warned(bug_warnings, model, "contributions-lead-message")


def test_evaluate_lags(model, bug_warnings):
    c = columns()
    ds = series(model, c, ["p", "x", "z"])
    mode(model, True)
    out = ss.evaluate(model, ds, "lags", ss.dates("2001Q1"), ss.dates("2005Q4"))[0]
    got = out.data[:, list(out.names).index("p")]
    assert np.isnan(got[4]) and np.isnan(got[23])                        # the ends of the range (rows 4 and 23)
    assert warned(bug_warnings, model, "evaluate-lags-cut")
    mode(model, False)
    out = ss.evaluate(model, ds, "lags", ss.dates("2001Q1"), ss.dates("2005Q4"))[0]
    got = out.data[:, list(out.names).index("p")]
    t = np.arange(4, 24)                                                  # 2001Q1 to 2005Q4
    want = 0.6 * c["x"][t - 1] + 0.7 * (c["z"][t] - c["z"][t - 1]) + c["x"][t + 1]
    np.testing.assert_allclose(got[t], want, rtol=1e-14)
    assert warned(bug_warnings, model, "evaluate-lags-cut")
    mode(model, False)
    whole = ss.evaluate(model, ds, "lags")[0]                            # nothing before the data, nothing after
    got = whole.data[:, list(whole.names).index("p")]
    assert np.isnan(got[0]) and np.isnan(got[-1]) and not np.isnan(got[1:-1]).any()
    assert not warned(bug_warnings, model, "evaluate-lags-cut")             # the whole sample: nothing to take from outside


@pytest.mark.parametrize("rhs, want", [
    ("k*ex1+u+ex", "k*ex1+u"), ("k*ex1 + ex + u", "k*ex1 + u"), ("u-ex", "u"), ("ex+u", "u"), ("ex-u", "-u"),
    ("rho*ex+u", "rho*0+u"), ("u+ex*k", "u+0*k"), ("log(ex)+u", "log(0)+u"), ("u+(ex)", "u+(0)"), ("ex1+exa", "ex1+exa"),
])
def test_drop_residual(rhs, want):
    assert cherry._drop_residual(rhs, "ex") == want


def test_residual_removal(model, bug_warnings, tmp_path):
    c = columns()
    ds = series(model, c, ["q", "u", "ex1", "ex"])

    def evaluated():
        out = ss.evaluate(model, ds, "res")[0]
        return out.data[:, list(out.names).index("q")]

    def picked():
        ss.cherrypick(model, "m", "part", ["res"])
        return (tmp_path / "part" / "model.inc").read_text()

    mode(model, True)
    with pytest.raises(MatlabError, match="k1"):                           # "+ex" also went from "+ex1": u*k1
        evaluated()
    assert "q=u*k1;" in picked().replace(" ", "") and warned(bug_warnings, model, "residual-removed-as-text")
    mode(model, False)
    np.testing.assert_allclose(evaluated(), 0.7 * c["u"] + c["ex1"], rtol=1e-14)
    assert "q=u*k+ex1;" in picked().replace(" ", "") and warned(bug_warnings, model, "residual-removed-as-text")


def test_aggregate_tags(model, bug_warnings, tmp_path):
    f = tmp_path / "f1"
    f.mkdir()
    (f / "model.inc").write_text("[name='eq:x', foo='bar']\nx = a*x(-1) + e_x;\n\n"
                                 "[name='eq_y', foo='bar']\ny = a*y(-1) + e_y;\n\n[foo='bar']\nz = a*z(-1);\n")
    (f / "endogenous.inc").write_text("var\n\tx\n\ty\n\tz;")
    (f / "exogenous.inc").write_text("varexo\n\te_x\n\te_y;")

    def run():
        ss.aggregate(model, "out.mod", None, "", "f1")
        return [ln.strip() for ln in (tmp_path / "out.mod").read_text().splitlines() if ln.strip().startswith("[")]

    mode(model, True)
    assert run() == ["[name='x']", "[name='y', foo='bar']", "[name='z']"]        # what Octave 8.4 writes
    assert warned(bug_warnings, model, "aggregate-loses-tags")
    mode(model, False)
    assert run() == ["[name='x', foo='bar']", "[name='y', foo='bar']", "[name='z', foo='bar']"]
    assert warned(bug_warnings, model, "aggregate-loses-tags")


# ----------------------------------------------------------------------------- from a .mod file
@pytest.mark.parametrize("replicate", [False, True])
def test_from_a_mod_file(tmp_path, bug_warnings, replicate):
    c = columns()
    np.savetxt(tmp_path / "d.csv", np.column_stack([c[n] for n in ("y", "s", "x", "u")]), delimiter=",", header="y,s,x,u",
               comments="")
    text = SYSTEM + ("verbatim;\n  ds = dseries('d.csv');\n  sur(ds, {}, {'e1';'e5'}, 'one');\n"
                     "  sur(ds, {}, {'e1';'e5'}, 'two');\nend;\n")
    (tmp_path / "m.mod").write_text(text)
    ws = pydyn.dynare(tmp_path / "m.mod", replicate_dynare_bugs=replicate)
    for bug in ("sur-standard-errors", "sur-durbin-watson"):
        got = [str(x.message) for x in bug_warnings if issubclass(x.category, pydyn.DynareBugWarning) and bug in str(x.message)]
        assert len(got) == 1 and ("REPRODUCING" in got[0]) == replicate                # two calls, one warning
    Y, X, T = system_xy(c)
    want = np.sqrt(np.diag(fgls(Y, X, T)[1]))
    assert np.allclose(np.ravel(ws.oo_["sur"]["two"]["stderr"]), want, rtol=1e-5) != replicate


def test_plot_contributions_returns_only_the_equations_variables(model):
    """Data with variables that are not in the equation used to give further columns of zeros."""
    c = columns()
    mode(model, False)
    one = series(model, c, ["y", "x", "u", "e1", "r"])
    got, names = ss.plot_contributions(model, "e1", one, series(model, c, ["y", "x", "u", "e1", "r"]))
    assert got.shape == (NOBS, len(names) + 1) and len(names) < 5


@pytest.mark.parametrize("name", ["i", "j", "infi", "INFI", "Infj"])
def test_parameter_read_as_a_number(tmp_path, bug_warnings, name):
    """Octave 8.4 + Dynare 7.2 with ``y = i*x + b2*z + e1``: complex estimates without an error."""
    ws = workspace(tmp_path, f"var y x z; varexo e1 ex ez; parameters {name} b2; {name} = 0.5; b2 = 0.3;\n"
                             f"model; [name='eq1'] y = {name}*x + b2*z + e1; x = 0.5*x(-1) + ex; z = 0.5*z(-1) + ez; end;\n", "p")
    k = np.arange(1, NOBS + 1)
    x, z = np.cos(0.37 * k) + 0.3 * np.sin(1.7 * k), np.sin(0.91 * k)
    ds = series(ws, {"y": 0.7 * x + 0.3 * z, "x": x, "z": z}, ["y", "x", "z"])
    mode(ws, False)
    ss.dyn_ols(ws, ds, eqtags=["eq1"])
    np.testing.assert_allclose(ws.oo_["ols"]["eq1"]["beta"].ravel(), [0.7, 0.3], rtol=1e-12)
    assert param(ws, name) == pytest.approx(0.7) and warned(bug_warnings, ws, "ols-parameter-named-i")
    mode(ws, True)
    with pytest.raises(MatlabError, match="reads the parameter name"):
        ss.dyn_ols(ws, ds, eqtags=["eq1"])
    assert warned(bug_warnings, ws, "ols-parameter-named-i")


def test_names_that_str2double_reads():
    """Octave 8.4: the names among these that str2double turns into a number (the preprocessor refuses Inf itself, in any capitals)."""
    from pydyn.semistructural.parse import _str2double_reads
    assert all(map(_str2double_reads, ["i", "j", "Inf", "inf", "iNf", "infi", "Infj"]))
    assert not any(map(_str2double_reads, ["I", "J", "ii", "e", "pi", "nan", "NaN", "NA", "Infinity", "i1", "iinf"]))
