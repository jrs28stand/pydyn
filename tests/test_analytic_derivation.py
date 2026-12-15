"""Analytic score of the likelihood (``analytic_derivation``, pydyn.analytic_derivation) against Dynare 7.2 under Octave 8.4.

The reference (tests/data/ad/octave_reference.npz) holds, for each model, five parameter vectors visited by Dynare's
csminwel run with ``analytic_derivation`` (minus log posterior kernel and its analytic gradient as ``dsge_likelihood``
returns them) and the analytic Hessian ``analytic_Hessian='full'`` that Dynare computes at the end point.  The models are
fs2000 (Schorfheide's cash-in-advance model, 192 observations of the test suite) without and with measurement errors,
estimated standard deviations and correlations of the errors and of the shocks, with the multivariate and the univariate
(augmented state, for correlated errors) filters, and with ``lik_init=2``.
"""
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest

import pydyn
from pydyn import estimation, reflapack, analytic_derivation as ad

DATA = Path(__file__).resolve().parent / "data" / "ad"
REF = np.load(DATA / "octave_reference.npz")
pytestmark = pytest.mark.filterwarnings("ignore:statements not handled", "ignore:matrix singular",
                                        "ignore:Estimation does not act", "ignore")


@pytest.fixture(scope="module")
def workdir(tmp_path_factory):
    d = tmp_path_factory.mktemp("ad")
    for f in DATA.glob("*"):
        if f.suffix in (".mod", ".m"):
            shutil.copy(f, d)
    return d


def make(workdir, mod, bugs=False, **opts):
    m = pydyn.Model(pydyn.run_preprocessor(workdir / f"{mod}.mod"))
    m._replicate_dynare_bugs = bugs
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return estimation.Estimation(m, analytic_derivation=True, **opts)


CASES = [  # key, mod, options, replicate Dynare's mistakes
    ("fs2000", "ad_fs2000", {}, False),
    ("harvey", "ad_me_fixed", dict(lik_init=2, presample=2), False),
    ("me_diag", "ad_me_diag", dict(kalman_algo=1), False),
    ("me", "ad_me", dict(kalman_algo=1), False),
    ("me_uni", "ad_me", dict(kalman_algo=2), True),            # a correlation of the errors equal to 0 (see below)
    ("me_cal", "ad_me_cal", dict(kalman_algo=1), True),        # calibrated covariance of the errors (see below)
    ("me_diag_uni", "ad_me_cal", dict(kalman_algo=2), True),
]


@pytest.mark.parametrize("key, mod, opts, bugs", CASES, ids=[c[0] for c in CASES])
def test_score_matches_dynare(workdir, key, mod, opts, bugs):
    est = make(workdir, mod, bugs, **opts)
    X, F, G = REF[key + "_X"], REF[key + "_F"], REF[key + "_G"]
    for x, f, g in zip(X, F, G):
        fval, code, _, grad, _ = est.objective_score(x)
        assert code == 0
        assert abs(fval - f) <= 1e-11 * abs(f)
        tol = 1e-9 * max(1.0, np.max(np.abs(g))) + 1e-7
        assert np.max(np.abs(grad - g)) <= tol, (key, np.max(np.abs(grad - g)), tol)


@pytest.mark.skipif(not reflapack.available(), reason="Octave mode needs the reference BLAS/LAPACK")
@pytest.mark.parametrize("key, mod, opts, bugs", CASES, ids=[c[0] for c in CASES])
def test_score_is_octaves_bit_for_bit_in_octave_mode(workdir, key, mod, opts, bugs):
    """Octave mode (pydyn.analytic_derivation_octave): get_perturbation_params_derivs, sylvester3/sylvester3a, the
    derivative filters and priordens with Octave's operations give Dynare's objective and gradient to the last bit."""
    with reflapack.octave_exact():
        est = make(workdir, mod, bugs, **opts)
        X, F, G = REF[key + "_X"], REF[key + "_F"], REF[key + "_G"]
        for x, f, g in zip(X, F, G):
            fval, code, _, grad, _ = est.objective_score(x)
            assert code == 0
            assert fval == f
            np.testing.assert_array_equal(grad, g)


@pytest.mark.parametrize("key, mod, opts, bugs", CASES, ids=[c[0] for c in CASES])
def test_full_hessian_matches_dynares(workdir, key, mod, opts, bugs):
    """dynare_estimation_1.m's ``hh`` with analytic_derivation (dsge_likelihood with analytic_Hessian='full',
    pydyn.analytic_hessian): Octave's bit for bit in Octave mode, to rounding on the default path."""
    from pydyn import analytic_hessian as ah
    Ho = REF[key + "_H"]
    est = make(workdir, mod, bugs, **opts)
    H = ah.full_hessian(est, REF[key + "_Hx"])
    assert np.max(np.abs(H - Ho)) <= 1e-8 * np.max(np.abs(Ho))
    assert np.allclose(H, H.T, rtol=1e-10, atol=1e-10 * np.max(np.abs(H)))   # the univariate filters' Hessian is symmetric to rounding
    if reflapack.available():
        with reflapack.octave_exact():
            est = make(workdir, mod, bugs, **opts)
            np.testing.assert_array_equal(ah.full_hessian(est, REF[key + "_Hx"]), Ho)


@pytest.mark.parametrize("mod, key, opts", [("ad_me_cal", "me_cal", dict(kalman_algo=1)), ("ad_me_cal", "me_cal", dict(kalman_algo=2)),
                                            ("ad_me_fixed", "harvey", dict(lik_init=2, presample=2, Harvey_scale_factor=0))])
def test_corrected_full_hessian_is_the_derivative_of_the_corrected_score(workdir, mod, key, opts):
    """Where pydyn corrects Dynare's derivative inputs (ad-measurement-error-score, ad-calibrated-shock-covariance,
    ad-initial-covariance) the analytic Hessian is the derivative of the corrected score (differences of the score)."""
    from pydyn import analytic_hessian as ah
    est = make(workdir, mod, False, **opts)
    x = REF[key + "_Hx"]
    H = ah.full_hessian(est, x)
    Hn = est.analytic_hessian(x)
    assert np.max(np.abs(H - Hn)) <= 1e-7 * np.max(np.abs(Hn))


@pytest.mark.parametrize("mod, opts", [("ad_me_cal", dict(kalman_algo=1)), ("ad_me_cal", dict(kalman_algo=2)),
                                       ("ad_me", dict(kalman_algo=2)), ("ad_me", dict(kalman_algo=1))])
def test_corrected_score_is_the_gradient_of_the_objective(workdir, mod, opts):
    """Where Dynare's score is not the gradient of its own objective (calibrated covariances of the measurement errors; an
    estimated correlation of the errors that is exactly 0, in the univariate filter) pydyn's is."""
    est = make(workdir, mod, **opts)
    x = est.x0.copy()
    if "corr gp_obs, gy_obs" in est.names:
        x[est.names.index("corr gp_obs, gy_obs")] = 0.0                # the value that trips Dynare's diagonal branch
    f0, code, _, g, _ = est.objective_score(x)
    assert code == 0
    for i in range(est.n):
        h = 1e-5 * max(abs(x[i]), 1e-2)
        e = np.zeros(est.n)
        e[i] = h
        num = (-est.objective(x + 2 * e)[0] + 8 * est.objective(x + e)[0] - 8 * est.objective(x - e)[0]
               + est.objective(x - 2 * e)[0]) / (12 * h)
        assert abs(g[i] - num) <= 1e-5 * max(1.0, abs(num)), (est.names[i], g[i], num)


def test_dynares_mistakes_reproduced_on_request(workdir):
    est_fixed = make(workdir, "ad_me_cal", kalman_algo=1)
    est_dyn = make(workdir, "ad_me_cal", True, kalman_algo=1)
    x = REF["me_cal_X"][1]
    g_fixed = est_fixed.objective_score(x)[3]
    g_dyn = est_dyn.objective_score(x)[3]
    i = est_fixed.names.index("stderr gp_obs")
    assert abs(g_fixed[i] - g_dyn[i]) > 1.0                           # the mistake is large
    assert np.allclose(np.delete(g_fixed, [i, i + 1]), np.delete(g_dyn, [i, i + 1]), rtol=1e-9, atol=1e-7)


def test_opg_hessian_is_the_outer_product_of_period_scores(workdir):
    est = make(workdir, "ad_fs2000")
    x = REF["fs2000_X"][0]
    _, _, _, g, H = est.objective_score(x, hessian="opg")
    assert H.shape == (est.n, est.n) and np.allclose(H, H.T)
    assert np.all(np.linalg.eigvalsh(H) > -1e-6 * np.max(H))
    assert np.isfinite(H).all()


def test_prior_derivative_matches_differences():
    from pydyn.priors import Prior
    P = Prior([1, 2, 3, 4, 6, 8, 5], [.5, .3, .2, .1, .1, 1.5, 0.], [.1, .1, .3, .05, .05, .5, 1.])
    x = np.array([.4, .35, .1, .12, .09, 1.2, .3])
    num = np.zeros(7)
    for i in range(7):
        h = 1e-6
        xp, xm = x.copy(), x.copy()
        xp[i] += h
        xm[i] -= h
        num[i] = (P.logpdf_each(xp)[i] - P.logpdf_each(xm)[i]) / (2 * h)
    np.testing.assert_allclose(P.dlogpdf(x), num, rtol=1e-7, atol=1e-9)


@pytest.mark.parametrize("opts, message", [
    (dict(loglinear=True), "The analytic_derivation and loglinear options are not compatible"),
    (dict(endogenous_prior=True), "The analytic_derivation and endogenous_prior options are not compatible"),
    (dict(lik_init=3), "analytic derivation is incompatible with diffuse filter"),
    (dict(fast_kalman_filter=True), "analytic_derivation isn't available for fast_kalman_filter"),
    (dict(heteroskedastic_filter=True), "analytic_derivation isn't available for heteroskedastic_filter"),
    (dict(conditional_likelihood=True), "The analytic_derivation and conditional_likelihood are not compatible!"),
])
def test_dynares_refusals(workdir, opts, message):
    with pytest.raises(estimation.EstimationError, match=message):
        make(workdir, "ad_fs2000", **opts)


# ---------------------------------------------------------------------------------- analytic_derivation_mode = -2 (hessian_sparse)
REF2 = DATA / "octave_reference_mode2.npz"


def test_mode_minus_2_hessian_is_dynares_hessian_sparse_path(workdir):
    """fs2000 whose steady_state_model assigns a parameter (delp = del): dynare_estimation_init re-sets
    analytic_derivation_mode = -2 and Dynare differentiates the steady state and the dynamic Jacobian numerically, the second
    derivatives by identification.hessian_sparse (tests/data/ad/octave_reference_mode2.npz: dsge_likelihood with
    analytic_Hessian='full' at the prior mean).  It was the numerical derivative of the analytic score, with a warning."""
    from pydyn import analytic_hessian as ah
    ref = np.load(REF2)
    est = make(workdir, "ad_numderiv")
    assert ad._numerical_mode(est)
    H = ah.full_hessian(est, ref["x"])
    np.testing.assert_allclose(H, ref["H"], rtol=1e-10, atol=1e-10 * np.max(np.abs(ref["H"])))
    fval, code, _, grad, _ = est.objective_score(ref["x"])
    assert abs(fval - ref["F"]) <= 1e-9 and np.max(np.abs(grad - ref["G"])) <= 1e-7 * np.max(np.abs(ref["G"]))
    if reflapack.available():
        with reflapack.octave_exact():
            est = make(workdir, "ad_numderiv")
            np.testing.assert_array_equal(ah.full_hessian(est, ref["x"]), ref["H"])


def test_hessian_sparse_returns_the_lower_triangle_of_the_second_derivatives():
    from pydyn import analytic_hessian as ah
    x = np.array([0.7, 1.3, -0.4])
    f = lambda v: np.array([v[0] * v[1] * v[2], v[0] ** 2 + 3 * v[2] ** 2])
    H = ah.hessian_sparse(f, x, (1e-2, 1.0))
    n = 3
    ref = {(0, 1): x[2], (0, 2): x[1], (1, 2): x[0]}
    for i in range(n):
        for j in range(i + 1):
            exact = [ref.get((j, i), 0.0) if i != j else 0.0, (2.0 if i == j == 0 else 6.0 if i == j == 2 else 0.0)]
            np.testing.assert_allclose(H[:, i * n + j], exact, atol=1e-5)
    assert not np.any(H[:, [0 * n + 1, 0 * n + 2, 1 * n + 2]])          # the upper triangle is not filled
