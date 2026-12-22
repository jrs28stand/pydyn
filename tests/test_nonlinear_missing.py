# This file is part of pydyn. GPL-3.0-or-later (see LICENSE).
"""The corrected nonlinear filters and missing observations (docs/NONLINEAR_FILTERS.md): against the exact Kalman filter on linear
models and an independently written particle filter (tests/nlf_reference.py) on second-order models."""
import warnings
from pathlib import Path

import numpy as np
import pytest

import nlf_reference as R
import pydyn
from pydyn import dynare_bugs as DB
from pydyn import nonlinear_filters as nlf
from pydyn import nonlinear_filters_corrected as nlc
from pydyn.estimation import Estimation
from pydyn.nonlinear_estimation import MissingObservationsNote, NonlinearEstimation
from pydyn.octave_rng import make_stream

EXAMPLE = Path(__file__).resolve().parent.parent / "examples" / "mixed_frequency_order2.mod"
needs_korder = pytest.mark.skipif(not pydyn.korder.have_mex(), reason="k-order library with Dynare's MEX files not built")


def run(name, rf, Y, seed=0, **opts):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return nlf.FILTERS[name](rf, Y, 1, nlf.ParticleOptions(filter_algorithm=name, **opts), make_stream("numpy", seed))


DETERMINISTIC = [("nlkf", {}), ("nlkf", {"proposal_approximation": "cubature"}), ("nlkf", {"unscented_alpha": 0.5}), ("gf", {}),
                 ("gf", {"proposal_approximation": "cubature", "distribution_approximation": "cubature"}),
                 ("gmf", {"mixture_state_variables": 1})]
MODELS = [(2, 2, 2, False), (3, 1, 1, False), (5, 2, 3, True), (2, 3, 2, True)]   # states, shocks, observables, correlated errors


@pytest.mark.parametrize("dims", MODELS)
@pytest.mark.parametrize("me", [0.01, 0.1, 0.5])
def test_deterministic_filters_are_exact_on_linear_models(dims, me):
    n, q, p, corr = dims
    for seed in range(2):
        m = R.make(n, q, p, 10 + seed, me, corr)
        rf, Y0 = m.reduced_form(), R.simulate(m, 60, np.random.default_rng(seed))
        for pattern in R.PATTERNS:
            Y = R.gaps(Y0, pattern, seed)
            exact = R.kalman(m, Y)
            for name, kw in DETERMINISTIC:
                LIK, lik = run(name, rf, Y, **kw)
                np.testing.assert_allclose(lik, exact, rtol=0, atol=1e-8, err_msg=f"{name} {kw} {pattern}")
                assert LIK == pytest.approx(-np.sum(exact), abs=1e-8)


def test_default_mixture_is_close_on_linear_models():
    """Five components: the initial mixture has the right two moments but is not normal."""
    m = R.make(2, 2, 2, 10, 0.1)
    Y = R.gaps(R.simulate(m, 60, np.random.default_rng(0)), "mixed")
    assert abs(-run("gmf", m.reduced_form(), Y)[0] - R.kalman(m, Y).sum()) < 5e-3


SIMULATION = [("sis", {}), ("sis", {"resampling": "generic"}), ("apf", {}), ("apf", {"resampling": "generic"}),
              ("cpf", {}), ("cpf", {"cpf_weights": "murrayjonesparslow", "proposal_approximation": "cubature"})]


@pytest.mark.parametrize("name, kw", SIMULATION)
@pytest.mark.parametrize("dims", [(2, 2, 2, False), (3, 1, 1, False)])
def test_particle_likelihoods_are_unbiased_on_linear_models(name, kw, dims):
    """E[exp(log likelihood - exact)] = 1 with 200 particles over 10 periods, two of them empty and two partly observed."""
    m = R.make(*dims[:3], 10, 0.5, dims[3])
    Y = R.simulate(m, 10, np.random.default_rng(3))
    Y[:, 3:5] = np.nan
    Y[0, [0, 7]] = np.nan
    exact, rf = R.kalman(m, Y).sum(), m.reduced_form()
    e = np.exp([-run(name, rf, Y, s, number_of_particles=200, **kw)[0] - exact for s in range(400)])
    assert abs(e.mean() - 1) < 4 * e.std(ddof=1) / 20


def test_particle_error_shrinks_with_the_number_of_particles():
    m = R.make(5, 2, 3, 10, 0.5, True)                        # fewer shocks than states, more observables than shocks
    Y = R.gaps(R.simulate(m, 60, np.random.default_rng(3)), "mixed", 1)
    exact, rf = R.kalman(m, Y).sum(), m.reduced_form()
    for name in ("sis", "apf", "cpf"):
        rmse = [np.sqrt(np.mean([(-run(name, rf, Y, s, number_of_particles=N)[0] - exact) ** 2 for s in range(6)])) for N in (300, 10000)]
        assert rmse[1] < 1.0 and rmse[1] < 0.5 * rmse[0], (name, rmse)


@pytest.mark.parametrize("name, kw", SIMULATION[:4])
def test_long_gap_keeps_the_state_distribution(name, kw):
    """After 12 empty periods the density of the next observation is that of a long Monte Carlo, at order 2, pruned or not."""
    m = R.make(2, 2, 2, 11, 0.3, curvature=0.3)
    for pruning in (False, True):
        Y = np.full((2, 14), np.nan)
        Y[:, :1] = R.simulate(m, 1, np.random.default_rng(1), pruning)
        Y[:, 13:] = R.simulate(m, 1, np.random.default_rng(2), pruning)
        ref = np.array([R.particle(m, Y, 200000, s, pruning) for s in range(3)]).mean(axis=0)
        got = np.array([run(name, m.reduced_form(), Y, s, number_of_particles=20000, pruning=pruning, **kw)[1]
                        for s in range(6)])
        assert np.all(got[:, 1:13] == 0.0)
        assert abs(got[:, 13].mean() - ref[13]) < 4 * got[:, 13].std(ddof=1) / np.sqrt(6) + 0.01


@pytest.mark.parametrize("name", ["sis", "apf", "cpf", "gf", "gmf", "nlkf"])
def test_order_2_with_gaps_against_the_reference(name):
    # nlkf's Gaussian density ignores the skewness of the observables: its error is proportional to the curvature
    m = R.make(3, 2, 2, 12, 0.4, curvature=0.01 if name == "nlkf" else 0.05)
    Y = R.gaps(R.simulate(m, 60, np.random.default_rng(4)), "mixed", 3)
    ref = np.mean([R.particle(m, Y, 60000, s).sum() for s in range(4)])
    kw = {"number_of_particles": {"cpf": 2000}.get(name, 20000)}
    if name in ("gf", "gmf"):
        kw.update(distribution_approximation="montecarlo", number_of_particles=5000)
    got = np.mean([-run(name, m.reduced_form(), Y, s, **kw)[0] for s in range(3)])
    assert abs(got - ref) < (0.4 if name == "nlkf" else 1.0), (got, ref)


@pytest.mark.parametrize("name", list(nlf.FILTERS))
def test_rows_of_nothing_change_nothing(name):
    """A sample whose last series is never observed gives exactly the likelihood of the sample without that series."""
    m = R.make(3, 2, 3, 12, 0.3, True, curvature=0.05)
    Y = R.simulate(m, 20, np.random.default_rng(4))
    Y[2] = np.nan
    small = R.Quadratic(m.gx[:5], m.gu[:5], m.Q, m.H[:2, :2], m.gxx[:5], m.guu[:5], m.gxu[:5], m.c[:5])
    a = run(name, m.reduced_form(), Y, number_of_particles=500)[1]
    b = run(name, small.reduced_form(), Y[:2], number_of_particles=500)[1]
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-9)


def test_replication_mode_refuses_missing_observations():
    m = R.make(2, 2, 2, 10)
    Y = R.gaps(R.simulate(m, 20, np.random.default_rng(0)), "random")
    for name in nlf.FILTERS:
        with pytest.raises(nlf.NonlinearFilterError, match="does not support missing observations"):
            run(name, m.reduced_form(), Y, number_of_particles=100, replicate_bugs=True)


BUG_CASES = {"nlkf-predictive-density": ("nlkf", {}), "gf-measurement-timing": ("gf", {}), "gmf-measurement-timing": ("gmf", {}),
             "gmf-component-covariances": ("gmf", {}), "gmf-shock-mixture-variance": ("gmf", {}),
             "cpf-proposal-state-space": ("cpf", {}),
             "cpf-murrayjonesparslow-timing": ("cpf", {"cpf_weights": "murrayjonesparslow"}),
             "particle-smooth-resampling": ("sis", {"resampling_method": "smooth"}),
             "particle-pruned-initial-state": ("sis", {"pruning": True})}


@pytest.mark.parametrize("bug", list(BUG_CASES))
def test_each_defect_warns_in_both_modes_and_changes_the_likelihood(bug):
    name, kw = BUG_CASES[bug]
    m = R.make(2, 2, 2, 10, 0.3, curvature=0.1)
    Y, out = R.simulate(m, 20, np.random.default_rng(0)), {}
    for rep in (False, True):
        with warnings.catch_warnings(record=True) as w, DB.run_scope():
            warnings.simplefilter("always")
            with DB.run_scope(DB.Run()):
                po = nlf.ParticleOptions(number_of_particles=300, replicate_bugs=rep, **kw)
                out[rep] = nlf.FILTERS[name](m.reduced_form(), Y, 1, po, make_stream("numpy", 0))[0]
        ws = [str(x.message) for x in w if "#dynare-bug-" + bug + "." in str(x.message)]
        assert len(ws) == 1 and ("REPRODUCING" in ws[0]) == rep, (bug, rep, ws)
    assert abs(out[False] - out[True]) > 1e-3


def test_smooth_resampling_keeps_the_moments():
    r = np.random.default_rng(0)
    X = r.standard_normal((5000, 2)) @ np.linalg.cholesky([[1, 0.9], [0.9, 1]]).T * [1, 1e-4] + [30, 10]
    w = np.exp(-0.5 * (X[:, 0] - 30.5) ** 2)
    w /= w.sum()
    m, V = w @ X, np.cov(X.T, aweights=w, ddof=0)
    Z = nlc.whitened_smooth_resampling(X, w, make_stream("numpy", 1))
    s = np.sqrt(np.diag(V))
    assert np.all(np.abs(Z.mean(axis=0) - m) / s < 0.05) and np.all(np.abs(np.cov(Z.T) - V) / np.outer(s, s) < 0.05)
    L = np.column_stack([X[:, 0], 1 - 2 * X[:, 0]])                       # states on a line stay on it
    Z = nlc.whitened_smooth_resampling(L, w, make_stream("numpy", 1))
    np.testing.assert_allclose(Z[:, 1], 1 - 2 * Z[:, 0], atol=1e-8)
    assert np.array_equal(nlc.whitened_smooth_resampling(np.ones((10, 3)), np.ones(10), make_stream("numpy", 1)), np.ones((10, 3)))


def test_semidefinite_root():
    r = np.random.default_rng(0)
    B = r.standard_normal((5, 2)) * np.array([1, 1e-6, 1e3, 1, 1e-9])[:, None]
    S = nlc.semidefinite_root(B @ B.T)
    d = np.sqrt(np.diag(B @ B.T))
    assert S.shape == (5, 5) and np.max(np.abs(S @ S.T - B @ B.T) / np.outer(d, d)) < 1e-6
    assert nlc.semidefinite_root(np.array([[1.0, 2.0], [2.0, 1.0]])) is None


def test_sigma_point_collapse_is_reported():
    m = R.make(2, 2, 2, 11, 0.2, curvature=1.0)
    Y = R.simulate(m, 40, np.random.default_rng(5))
    with pytest.warns(nlc.SigmaPointCollapseWarning):
        nlf.gaussian_filter(m.reduced_form(), Y, 1, nlf.ParticleOptions(), make_stream("numpy", 0))


# ---------------------------------------------------------------------------- estimation path and temporal aggregates
@pytest.fixture(scope="module")
def example(tmp_path_factory):
    import shutil
    d = tmp_path_factory.mktemp("mixed")
    for f in (EXAMPLE, EXAMPLE.with_name("mixed_frequency_data.csv")):
        shutil.copy(f, d)
    return d


def model_of(d):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pydyn.Model(pydyn.run_preprocessor(d / EXAMPLE.name))


def averaged_by_hand(est, N, seeds):
    """Log likelihoods of the example from a bootstrap particle filter on (k, a) that carries the last two outputs itself."""
    rf = est.reduced_form(est.x0)
    names = [est.model.endo_names[i] for i in est._order_var[est._k2]]
    Y, pos, st = est.data.T, {v: k for k, v in enumerate(names)}, [names[k] for k in rf.mf0]
    core, rows = [st.index("k"), st.index("a")], [pos["y"], pos["i"], pos["k"], pos["a"]]
    quad, lag = [a * 4 + b for a in core for b in core], [a * 2 + b for a in core for b in range(2)]
    np.testing.assert_allclose(np.delete(rf.ghx[rows], core, axis=1), 0, atol=1e-12)         # the lags drive nothing but yq
    old = [st.index("y"), next(k for k in range(4) if st[k].startswith("AUX"))]              # y(-1), y(-2)
    L, ss, out = R.root(rf.StateVectorVariance), rf.steadystate[[pos["k"], pos["a"]]][:, None], []
    gx, gxx, guu, gxu = rf.ghx[np.ix_(rows, core)], rf.ghxx[np.ix_(rows, quad)], rf.ghuu[rows], rf.ghxu[np.ix_(rows, lag)]
    for seed in seeds:
        rng = np.random.default_rng(seed)
        x = rf.StateVectorMean[:, None] + L @ rng.standard_normal((4, N))
        s, (y1, y2), ll = x[core], x[old], 0.0
        for t in range(Y.shape[1]):
            e, h = np.sqrt(np.diag(rf.Q))[:, None] * rng.standard_normal((2, N)), s - ss
            kron = lambda a, b: np.array([a[i] * b[j] for i in range(2) for j in range(2)])       # noqa: E731
            y, i, *s = (rf.constant[rows][:, None] + gx @ h + rf.ghu[rows] @ e + 0.5 * gxx @ kron(h, h)
                        + 0.5 * guu @ kron(e, e) + gxu @ kron(h, e))
            lw = -0.5 * ((Y[1, t] - i) ** 2 / rf.H[1, 1] + np.log(2 * np.pi * rf.H[1, 1]))
            if not np.isnan(Y[0, t]):
                lw = lw - 0.5 * ((Y[0, t] - (y + y1 + y2) / 3) ** 2 / rf.H[0, 0] + np.log(2 * np.pi * rf.H[0, 0]))
            w = np.exp(lw - lw.max())
            ll += lw.max() + np.log(w.mean())
            c = np.cumsum(w)
            k = np.minimum(np.searchsorted(c, (np.arange(N) + rng.random()) / N * c[-1]), N - 1)
            y2, y1, s = y1[k], y[k], np.array(s)[:, k]
        out.append(ll)
    return np.array(out)


@needs_korder
def test_accumulator_variable_against_a_filter_that_averages_by_hand(example):
    """The example's quarterly average of output: the filters on the model with the accumulator against a particle filter on the
    model without it."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = model_of(example)
        got, se = {}, {}
        for name, n in (("sis", 40000), ("apf", 40000), ("cpf", 4000), ("nlkf", 1)):
            v = []
            for seed in range(1 if name == "nlkf" else 4):
                est = NonlinearEstimation(m, nobs=90, filter_algorithm=name, number_of_particles=n, rng="numpy", particle_seed=seed,
                                          cpf_weights="murrayjonesparslow")
                v.append(-est.run_filter(est.x0)[0])
            got[name], se[name] = np.mean(v), (np.std(v, ddof=1) / 2 if len(v) > 1 else 0.0)
        ref = averaged_by_hand(est, 200000, range(3)).mean()
    for name in ("sis", "apf", "cpf"):
        assert abs(got[name] - ref) < 4 * np.hypot(se[name], 0.1), (got, se, ref)
    assert abs(got["nlkf"] - ref) < 2.0, (got, ref)              # the Gaussian approximation: -1.0 (docs/NONLINEAR_FILTERS.md)


@needs_korder
def test_estimation_path_with_missing_data(example):
    m = model_of(example)
    with warnings.catch_warnings(record=True) as w, DB.run_scope():
        warnings.simplefilter("always")
        est = NonlinearEstimation(m, first_obs=7, nobs=60, presample=4)
    assert sum(issubclass(x.category, MissingObservationsNote) for x in w) == 1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        LIK, lik, rf = est.run_filter(est.x0)
        assert lik.shape == (60,) and LIK == pytest.approx(-np.sum(lik[4:]), abs=1e-9)
        md = est.mode(mode_compute=7, compute_hessian=False, optim={"MaxIter": 30})
        assert md.log_posterior >= est.log_posterior(est.x0)
        mc = est.sample(replic=30, nblocks=1, mode=md.x, cov=np.diag((0.02 * np.abs(md.x)) ** 2), seed=1)
        assert np.all(np.isfinite(mc.log_posterior))
    m._replicate_dynare_bugs = True
    with pytest.raises(NotImplementedError, match="does not support missing observations"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        NonlinearEstimation(m)


@needs_korder
def test_the_example_runs_through_dynare(example):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        pydyn.dynare(example / EXAMPLE.name)
    assert sum(issubclass(x.category, MissingObservationsNote) for x in w) == 1
    with warnings.catch_warnings(), pytest.raises(pydyn.ResultsError, match="does not support missing observations"):
        warnings.simplefilter("ignore")
        pydyn.dynare(example / EXAMPLE.name, replicate_dynare_bugs=True)


@needs_korder
@pytest.mark.parametrize("order", [2, 3])
def test_a_linear_model_at_higher_order_has_the_kalman_likelihood(tmp_path, order):
    """model(linear) with order > 1 (Dynare 7.2 crashes on the missing ghxx): the filters equal pydyn's Kalman filter, with gaps."""
    (tmp_path / "lin.mod").write_text(
        "var x z y1 y2; varexo e v; parameters r s; r=0.9; s=0.5;\nmodel(linear); x=r*x(-1)+e; z=s*z(-1)+0.3*x(-1)+v; y1=x+z; y2=x-0.5*z; end;\n"
        "steady_state_model; x=0; z=0; y1=0; y2=0; end;\nshocks; var e; stderr 0.1; var v; stderr 0.2; end;\n"
        "estimated_params; r, beta_pdf, 0.9, 0.05; stderr y1, inv_gamma_pdf, 0.05, 2; stderr y2, inv_gamma_pdf, 0.05, 2; end;\n"
        "varobs y1 y2;\nestimation(datafile=none, order=%d, mode_compute=0, mh_replic=0);\n" % order)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = pydyn.Model(pydyn.run_preprocessor(tmp_path / "lin.mod"))
        r = np.random.default_rng(0)
        data = R.gaps(0.3 * r.standard_normal((2, 40)), "mixed").T
        nl = {a: NonlinearEstimation(m, data=data, filter_algorithm=a) for a in ("nlkf", "gf")}
        ll = {a: -e.run_filter(e.x0)[0] for a, e in nl.items()}
        m.options["estimation"] = {}
        exact = -Estimation(m, data=data, order=1, riccati_tol=1e-14)._minus_loglik(nl["nlkf"].x0)
    for a, v in ll.items():
        assert v == pytest.approx(exact, abs=1e-7), a


@pytest.mark.parametrize("name", ["sis", "apf"])
def test_pruned_order_2_with_gaps_against_the_reference(name):
    m = R.make(3, 2, 2, 12, 0.4, curvature=0.2)
    Y = R.gaps(R.simulate(m, 60, np.random.default_rng(4), True), "mixed", 3)
    ref = np.mean([R.particle(m, Y, 60000, s, True).sum() for s in range(4)])
    got = np.mean([-run(name, m.reduced_form(), Y, s, number_of_particles=20000, pruning=True)[0] for s in range(3)])
    assert abs(got - ref) < 1.0, (got, ref)


@needs_korder
@pytest.mark.parametrize("pruning", [False, True])
def test_order_3_with_gaps_against_the_reference(example, pruning, tmp_path):
    text = EXAMPLE.read_text().replace("order=2", "order=3").replace("stderr 0.02", "stderr 0.05").replace("gam = 2", "gam = 8")
    (tmp_path / "m.mod").write_text(text)
    (tmp_path / "mixed_frequency_data.csv").write_bytes((example / "mixed_frequency_data.csv").read_bytes())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = pydyn.Model(pydyn.run_preprocessor(tmp_path / "m.mod"))

        def loglik(name, N, **kw):
            v = []
            for s in range(3):
                e = NonlinearEstimation(m, nobs=45, filter_algorithm=name, number_of_particles=N, rng="numpy", particle_seed=s,
                                        particle_pruning=pruning, **kw)
                v.append(-e.run_filter(e.x0)[0])
            return np.mean(v), e.reduced_form(e.x0), e.data.T
        got, rf, Y = loglik("sis", 20000)
        ref = np.mean([R.third_order_particle(rf, Y, 60000, s, pruning).sum() for s in range(3)])
        assert abs(got - ref) < 1.0
        assert abs(loglik("apf", 20000)[0] - ref) < 1.0
        if not pruning:
            assert abs(loglik("cpf", 2000, cpf_weights="murrayjonesparslow")[0] - ref) < 1.0
            assert abs(loglik("gf", 5000, distribution_approximation="montecarlo")[0] - ref) < 1.0


@pytest.mark.parametrize("name", list(nlf.FILTERS))
def test_periods_before_a_gap_are_bit_identical_to_the_complete_sample(name):
    m = R.make(3, 2, 2, 12, 0.3, True, curvature=0.05)
    Y = R.simulate(m, 21, np.random.default_rng(4))
    Z = Y.copy()
    Z[0, 19], Z[:, 20] = np.nan, np.nan
    a, b = (run(name, m.reduced_form(), y, number_of_particles=300)[1] for y in (Y, Z))
    assert np.array_equal(a[:19], b[:19]) and a[19] != b[19] and b[20] == 0.0


def test_monte_carlo_gaussian_filter_keeps_the_variance_over_a_long_gap():
    """s2 accumulates s1^2: refitting a normal distribution in every empty period would give -8.1 instead of -4.7."""
    gx, gu, gxx = np.array([[0.95, 0], [0, 0.9], [0, 0.9]]), np.array([[1.0, 0], [0, 0.3], [0, 0.3]]), np.zeros((3, 2, 2))
    gxx[1:, 0, 0] = 0.2
    m = R.Quadratic(gx, gu, np.eye(2), 0.1 * np.eye(1), gxx, np.zeros((3, 2, 2)), np.zeros((3, 2, 2)), np.zeros(3))
    m.P0 = 0.1 * np.eye(2)
    Y = np.full((1, 16), np.nan)
    Y[0, 0], Y[0, 15] = 0.3, 15.0
    ref = np.mean([R.particle(m, Y, 200000, s)[15] for s in range(3)])
    for name in ("sis", "apf", "gf"):
        got = run(name, m.reduced_form(), Y, number_of_particles=50000, distribution_approximation="montecarlo")[1][15]
        assert abs(got - ref) < 0.25, (name, got, ref)
