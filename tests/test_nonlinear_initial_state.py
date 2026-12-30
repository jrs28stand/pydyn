# This file is part of pydyn. GPL-3.0-or-later (see LICENSE).
"""filter_initial_state with the nonlinear filters and the online sampler: the mean of the states before the sample.  Exact checks: the Kalman
filter on a linear model, and the same run on data moved by the path of the initial state (a linear model does not see the difference)."""
import warnings

import numpy as np
import pytest

import pydyn
from pydyn import reflapack
from pydyn.estimation import Estimation
from pydyn.nonlinear_estimation import NonlinearEstimation
from pydyn.online import online_filter

pytestmark = pytest.mark.filterwarnings("ignore")
T = 30
MODEL = """var x w c y z; varexo e u; parameters rho a b q; rho=0.8; a=0.5; b=0.3; q=%s;
model; x=rho*x(-1)+e; w=a*w(-1)+0.3*x(-1)+u+q*x(-1)^2; c=x+b*w; y=0.4*x-w; z=0.5*z(+1)+x; end;
steady_state_model; x=0; w=0; c=0; y=0; z=0; end;
shocks; var e; stderr 0.5; var u; stderr 0.4; var c; stderr 0.3; var y; stderr 0.3; end;
varobs c y; estimated_params; %s end;
"""
PARAMETERS = "rho, beta_pdf, 0.8, 0.05; a, beta_pdf, 0.5, 0.1;"
VARIANCES = "stderr e, inv_gamma_pdf, 0.5, 0.2; stderr u, inv_gamma_pdf, 0.4, 0.2;"
BLOCK = "filter_initial_state; x(0)=5*rho; w(0)=-1.5; end;\n"
A0 = np.array([4.0, -1.5])
ALL = ["sis", "apf", "cpf", "gf", "gmf", "nlkf"]
EXACT = {"gf": 1e-11, "nlkf": 1e-11, "gmf": 1e-3}                # (a sum of a few densities stands for the initial one in gmf)


@pytest.fixture
def model(tmp_path):
    def make(block="", q=0.0, est=PARAMETERS, order=2, replicate=False):
        p = tmp_path / f"m{len(list(tmp_path.glob('*.mod')))}.mod"
        p.write_text(MODEL % (q, est) + block + (f"stoch_simul(order={order}, irf=0, noprint);\n" if order > 2 else ""))
        m = pydyn.Model(pydyn.run_preprocessor(p))
        m._replicate_dynare_bugs = replicate
        return m
    return make


def path(a0=A0):
    """What the initial state adds to the data of the linear model."""
    out, s = [], np.array(a0, float)
    for _ in range(T):
        s = np.array([[0.8, 0], [0.3, 0.5]]) @ s
        out.append([s[0] + 0.3 * s[1], 0.4 * s[0] - s[1]])
    return np.array(out)


def data(seed=1, q=0.0, a0=(0.0, 0.0)):
    r = np.random.default_rng(seed)
    (x, w), out = a0, []
    for _ in range(T):
        x, w = 0.8 * x + 0.5 * r.normal(), 0.5 * w + 0.3 * x + q * x ** 2 + 0.4 * r.normal()
        out.append([x + 0.3 * w + 0.3 * r.normal(), 0.4 * x - w + 0.3 * r.normal()])
    return np.array(out)


def est(m, Y, name="nlkf", order=2, **kw):
    if name != "enkf" and "number_of_particles" not in kw:
        kw["number_of_particles"] = 1000
    return NonlinearEstimation(m, {"c": Y[:, 0], "y": Y[:, 1]}, order=order, rng="numpy", filter_algorithm=name, **kw)


# ------------------------------------------------------------------------------------------------------------- exact
@pytest.mark.parametrize("name", EXACT)
def test_kalman_filter_on_a_linear_model(model, name):
    """Mean of the block, covariance matrix as without it: the Kalman filter's convention with lik_init = 1."""
    m, Y = model(BLOCK), data(a0=A0)
    for th in (np.array([0.8, 0.5]), np.array([0.7, 0.55])):              # x(0) = 5*rho moves with the parameter
        exact = -Estimation(m, {"c": Y[:, 0], "y": Y[:, 1]}, riccati_tol=1e-14)._minus_loglik(th)
        assert -est(m, Y, name)._minus_loglik(th) == pytest.approx(exact, abs=EXACT[name])
        assert abs(-est(model(), Y, name)._minus_loglik(th) - exact) > 1


@pytest.mark.parametrize("name, kw", [(n, {}) for n in ALL + ["enkf"]] + [
    ("sis", {"pruning": True}), ("apf", {"pruning": True}), ("sis", {"nonlinear_filter_initialization": 3}),
    ("sis", {"nonlinear_filter_initialization": 2}), ("sis", {"order": 3}), ("sis", {"order": 3, "pruning": True})])
def test_same_run_on_moved_data(model, name, kw):
    kw = dict(kw)
    order = kw.pop("order", 2)
    if order > 2 and not pydyn.korder.have_mex():
        pytest.skip("k-order library")
    if kw.pop("pruning", False):
        kw["particle_pruning"] = True
    Y, th = data(), np.array([0.8, 0.5])
    without = est(model(order=order), Y, name, order, **kw)
    with_ = est(model(BLOCK, order=order), Y + path(), name, order, **kw)
    np.testing.assert_allclose(with_._minus_loglik(th, True)[1], without._minus_loglik(th, True)[1], atol=1e-8)


def test_ensemble_smoother_on_moved_data(model):
    Y, th = data(), np.array([0.8, 0.5])
    a, b = (est(m, D, "enkf").smoother(th) for m, D in ((model(), Y), (model(BLOCK), Y + path())))
    np.testing.assert_allclose(b.shocks, a.shocks, atol=1e-9)
    np.testing.assert_allclose((b.smoothed0 - a.smoothed0)[:2], A0, atol=1e-9)


@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("octave", [False, True])
def test_online_sampler_on_moved_data(model, order, octave):
    """The variances alone are estimated, so that the path of the initial state is the same for all particles."""
    Y, out = data(), []
    for m, D in ((model(est=VARIANCES), Y), (model(BLOCK, est=VARIANCES), Y + path())):
        columns = {"c": D[:, 0], "y": D[:, 1]}
        e = Estimation(m, columns) if order == 1 else NonlinearEstimation(m, columns, order=2)
        old = reflapack.set_exact(octave)
        try:
            out.append(online_filter(e, e.x0, {"particles": 60}))
        finally:
            reflapack.set_exact(old)
    np.testing.assert_allclose(out[1].particles, out[0].particles, atol=1e-8)


# --------------------------------------------------------------------------------------------------------- order 2 and above
def reference(Y, q, mean, N=400_000, seed=5):
    """An independent bootstrap filter on the true (pruned: of first and second order) recursion of the model, from states around ``mean``."""
    r = np.random.default_rng(seed)
    A, B = np.array([[0.8, 0], [0.3, 0.5]]), np.diag([0.5, 0.4])
    P = B @ B
    for _ in range(500):
        P = A @ P @ A.T + B @ B
    f = np.linalg.cholesky(P) @ r.standard_normal((2, N)) + np.array(mean)[:, None]
    s, total = np.zeros((2, N)), 0.0
    for y in Y:
        s = A @ s + np.array([np.zeros(N), q * f[0] ** 2])
        f = A @ f + B @ r.standard_normal((2, N))
        x = f + s
        lw = -0.5 * (((y[0] - x[0] - 0.3 * x[1]) / 0.3) ** 2 + ((y[1] - 0.4 * x[0] + x[1]) / 0.3) ** 2)
        w = np.exp(lw - lw.max())
        total += lw.max() + np.log(w.mean()) - np.log(2 * np.pi * 0.09)
        k = np.minimum(np.searchsorted(np.cumsum(w), (np.arange(N) + r.random()) / N * w.sum()), N - 1)
        f, s = f[:, k], s[:, k]
    return total


def test_pruned_model_of_second_order(model):
    """The value of the block belongs to the first-order part: its square moves w in the first period."""
    q, th = 0.08, np.array([0.8, 0.5])
    Y = data(q=q, a0=A0)
    exact = reference(Y, q, A0)
    assert abs(exact - reference(Y, q, A0, seed=6)) < 0.1
    e = est(model(BLOCK, q=q), Y, "sis", number_of_particles=100_000, particle_pruning=True)
    assert -e._minus_loglik(th) == pytest.approx(exact, abs=0.25)
    # (the ensemble filter starts from the ergodic spread of the second-order part and takes linear updates)
    assert -est(model(BLOCK, q=q), Y, "enkf", enkf_members=4000)._minus_loglik(th) == pytest.approx(exact, abs=2.5)


@pytest.mark.parametrize("name", ["sis", "nlkf"])
def test_states_that_the_block_does_not_name(model, name):
    """They keep the mean they have without the block (steady state and half the constant of second order)."""
    e = est(model("filter_initial_state; x(0)=4; end;\n", q=0.08), data(), name)
    f = est(model(q=0.08), data(), name)
    a, b = e.reduced_form(e.x0), f.reduced_form(f.x0)
    np.testing.assert_array_equal(a.StateVectorVariance, b.StateVectorVariance)
    names = [e.model.endo_names[i] for i in e._order_var[e._k2][e._mf0]]
    for i, v in enumerate(names):
        assert a.StateVectorMean[i] == (4.0 if v == "x" else b.StateVectorMean[i])


# ------------------------------------------------------------------------------------------------------------- Dynare's way
def caught(f):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = f()
    return out, [str(x.message) for x in w if "initial-state-block-ignored" in str(x.message)]


@pytest.mark.parametrize("name", ["sis", "enkf"])
def test_replicate_dynare_bugs_ignores_the_block(model, name):
    """Dynare 7.2 (run under Octave with every filter and the online sampler): the same likelihood with and without the block, no message."""
    Y, th = data(), np.array([0.8, 0.5])
    e = est(model(BLOCK, replicate=True), Y, name)
    v, said = caught(lambda: e._minus_loglik(th))
    assert len(said) == 1 and not e.extensions
    assert v == est(model(replicate=True), Y, name)._minus_loglik(th)
    e = est(model(BLOCK), Y, name)
    assert len(caught(lambda: e._minus_loglik(th))[1]) == 1 and e.extensions.names == ["filter_initial_state"]


@pytest.mark.parametrize("name", ["sis", "enkf"])
def test_a_block_that_changes_nothing_does_not_warn(model, name):
    Y, th, block = data(), np.array([0.8, 0.5]), "filter_initial_state; x(0)=0; end;\n"
    v, said = caught(lambda: est(model(block), Y, name)._minus_loglik(th))
    assert not said and v == est(model(), Y, name)._minus_loglik(th)


def test_online_sampler_replicates_too(model):
    Y = data()
    es = [Estimation(model(b, replicate=True), {"c": Y[:, 0], "y": Y[:, 1]}) for b in ("", BLOCK)]
    a = online_filter(es[0], es[0].x0, {"particles": 60})
    b, said = caught(lambda: online_filter(es[1], es[1].x0, {"particles": 60}))
    assert len(said) == 1
    np.testing.assert_array_equal(a.particles, b.particles)


def test_whole_run(tmp_path, monkeypatch, model):
    monkeypatch.chdir(tmp_path)
    Y = data(a0=A0)
    np.savetxt("d.csv", Y, delimiter=",", header="c,y", comments="", fmt="%.17g")
    command = "estimation(order=2, datafile='d.csv', nograph, filter_algorithm=nlkf, mode_compute=0, mh_replic=0, cova_compute=0%s);\n"
    text = MODEL % (0.05, PARAMETERS)
    (tmp_path / "run.mod").write_text(text + BLOCK + "options_.debug = 1;\n" + command % "")
    r, said = caught(lambda: pydyn.dynare("run.mod"))
    assert len(said) == 1
    e = est(model(BLOCK, q=0.05), Y)
    assert float(r.oo_["likelihood_at_initial_parameters"]) == pytest.approx(-e.log_posterior(e.x0), abs=1e-6)
    (tmp_path / "run2.mod").write_text(text + BLOCK + command % ", smoother")
    with pytest.raises(pydyn.results.ResultsError, match="smoother with filter_initial_state"):
        pydyn.dynare("run2.mod")


# ------------------------------------------------------------------------------------- the other likelihoods without a Kalman filter
def others(f):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        return f(), [str(x.message) for x in w]


def test_conditional_likelihood(tmp_path):
    """The likelihood conditional on the state of the block: the Kalman filter from that known state (lik_init = 2, Harvey_scale_factor = 0)."""
    text = (MODEL % (0.0, PARAMETERS)).replace(" var c; stderr 0.3; var y; stderr 0.3;", "")
    Y, th = data(a0=A0), np.array([0.75, 0.5])

    def make(name, block, **kw):
        (tmp_path / f"{name}.mod").write_text(text + block)
        m = pydyn.Model(pydyn.run_preprocessor(tmp_path / f"{name}.mod"))
        m._replicate_dynare_bugs = kw.pop("replicate", False)
        return Estimation(m, {"c": Y[:, 0], "y": Y[:, 1]}, **kw)
    exact = make("k", BLOCK, lik_init=2, Harvey_scale_factor=0.0, riccati_tol=1e-15)._minus_loglik(th)
    value, said = others(lambda: make("c", BLOCK, conditional_likelihood=True)._minus_loglik(th))
    assert value == pytest.approx(exact, abs=1e-8) and any("initial-state-block-ignored" in s for s in said)
    plain = make("p", "", conditional_likelihood=True)._minus_loglik(th)
    assert abs(plain - exact) > 1
    value, said = others(lambda: make("r", BLOCK, conditional_likelihood=True, replicate=True)._minus_loglik(th))
    assert value == plain and any("initial-state-block-ignored" in s for s in said)
    _, said = others(lambda: make("l", "", conditional_likelihood=True, lik_init=2))
    assert any("lik_init = 2 has no effect" in s for s in said)


@pytest.mark.parametrize("kw, given", [({"lik_init": 2}, "lik_init = 2"), ({"diffuse_filter": True}, "diffuse_filter")])
def test_lik_init_does_nothing_at_order_2(model, kw, given):
    _, said = others(lambda: est(model(), data(), "sis", **kw))
    assert any(given + " has no effect on the likelihood with estimation at order 2" in s for s in said)
    _, said = others(lambda: est(model(), data(), "sis"))
    assert not any("has no effect" in s for s in said)
    _, said = others(lambda: est(model(), data(), "enkf", nonlinear_filter_initialization=3))
    assert any("nonlinear_filter_initialization = 3 has no effect with filter_algorithm='enkf'" in s for s in said)


def test_dsge_var_refuses_the_block(tmp_path):
    text = (MODEL % (0.0, PARAMETERS)).replace(" var c; stderr 0.3; var y; stderr 0.3;", "")
    (tmp_path / "v.mod").write_text(text + BLOCK + "estimation(datafile=none, dsge_var=1.5, first_obs=6);\n")
    m, Y = pydyn.Model(pydyn.run_preprocessor(tmp_path / "v.mod")), data()
    columns = {"c": Y[:, 0], "y": Y[:, 1]}
    with pytest.raises((ValueError, pydyn.estimation.EstimationError), match="filter_initial_state cannot be used with dsge_var"):
        Estimation(m, columns, dsge_var=1.5, first_obs=6)._minus_loglik(np.array([0.8, 0.5]))
    m._replicate_dynare_bugs = True
    v, said = others(lambda: Estimation(m, columns, dsge_var=1.5, first_obs=6)._minus_loglik(np.array([0.8, 0.5])))
    assert np.isfinite(v) and any("initial-state-block-ignored" in s for s in said)
