"""init-state-draw-no-proposal-density: the draw of the initial states given the other parameters leaves their posterior invariant
(exact distribution from the smoother in linear models, a grid with OccBin), with Dynare's narrow spread in the other mode."""
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest

import pydyn
from pydyn.estimation import Estimation
from pydyn.init_states import InitStates
from pydyn.occbin_estimation import OccbinEstimation

BUG = "init-state-draw-no-proposal-density"
EIS = Path(__file__).resolve().parent / "data" / "init_states_eis"
PRIORS = ("estimated_params; stderr e, inv_gamma_pdf, 0.5, 0.2; stderr u, inv_gamma_pdf, 0.5, 0.2; rho, beta_pdf, 0.7, 0.15; "
          "a, beta_pdf, 0.5, 0.15; end; varobs y x;\n")
HEAD = "varexo e u; parameters rho a; rho=0.8; a=0.5;\n"
SHOCKS = "shocks; var e; stderr 0.5; var u; stderr 0.5; end;\n"
MODELS = {
    "linear": "var y x;" + HEAD + "model(linear); y=rho*y(-1)+e; x=a*x(-1)+0.3*y(-1)+u; end;\n" + SHOCKS + PRIORS,
    # w and s are exact functions of the other variables: three states, two of them free
    "singular": "var y x w s;" + HEAD + "model(linear); y=rho*w(-1)/2+e; x=a*x(-1)+0.3*(s(-1)+x(-1))+u; w=2*y; s=y-x; end;\n"
                + SHOCKS + PRIORS,
    "loglinear": "var y x;" + HEAD + "model; log(y)=0.5*(1-rho)+rho*log(y(-1))+e; log(x)=a*log(x(-1))+0.3*(log(y(-1))-0.5)+u; end;\n"
                 "initval; y=exp(0.5); x=1; end; steady;\n" + SHOCKS + PRIORS,
}
OBC = """var q r rlag rnot; varexo epsu epsr; parameters betap phip rhop rhor rlb sigmap;
betap=0.99; phip=0.2; rhop=0.5; rhor=0.8; rlb=-(1/betap-1); sigmap=5;
model; q = betap*(1-rhop)*q(1)+rhop*q(-1)-sigmap*r+epsu; rnot = (1-rhor)*phip*q+rhor*rlag(-1);
[name='R',relax='zlb'] r = rnot + epsr; [name='R',bind='zlb'] r = rlb + epsr;
[name='L',bind='zlb'] rlag = rnot; [name='L',relax='zlb'] rlag = r; end; steady;
shocks; var epsr; stderr 0.002; var epsu; stderr 0.15; end;
occbin_constraints; name 'zlb'; bind rnot<=rlb; end;
varobs q r; estimated_params; phip, 0.2, 0.01, 2, NORMAL_PDF, 0.2, 0.05; rhor, 0.8, 0.01, 0.9999, BETA_PDF, 0.8, 0.1; end;
"""
OBC_DATA = {"q": [-.45, -.5, -.35, -.42, -.3, -.1, .05, .1, -.02, .08],
            "r": [-.0121, -.0091, -.0101, -.009, -.0101, -.008, -.005, -.002, 0, .001]}
#: the constraint is slack in the periods that matter and the smoother's distribution is off: few independent proposals are accepted
OBC_DATA2 = {"q": [-.25, -.12, -.2, .05, .1, 0, .07, -.1, .03, .02],
             "r": [-.0111, -.009, -.0101, -.008, -.004, 0, .002, .001, 0, .001]}


class Source:
    def __init__(self, seed):
        self.g = np.random.default_rng(seed)

    def randn(self, n):
        return self.g.standard_normal(n)

    def rand(self):
        return self.g.uniform()


def _data(path, log=False, **series):
    if not series:
        g, T = np.random.default_rng(5), 40
        y, x = np.zeros(T + 1), np.zeros(T + 1)
        y[0], x[0] = 1.0, -1.0
        for t in range(1, T + 1):
            y[t] = 0.8 * y[t - 1] + 0.5 * g.standard_normal()
            x[t] = 0.5 * x[t - 1] + 0.3 * y[t - 1] + 0.5 * g.standard_normal()
        series = {"y": np.exp(y[1:] + 0.5), "x": np.exp(x[1:])} if log else {"y": y[1:], "x": x[1:]}
    path.write_text("".join(f"{k}=[{'; '.join(repr(float(v)) for v in vs)}];\n" for k, vs in series.items()))


def _states(tmp_path, text, log=False, series=None, sampler_bounds=None, cls=Estimation, **kw):
    _data(tmp_path / "dat.m", log, **(series or {}))
    (tmp_path / "m.mod").write_text(text)
    model = pydyn.Model(pydyn.run_preprocessor(tmp_path / "m.mod"))
    est = cls(model, datafile=str(tmp_path / "dat"), estimate_initial_states_endogenous_prior=True, posterior_sampling_method="slice", loglinear=log)
    b = est.prior.bounds(1e-10)
    st = InitStates(est, b, b if sampler_bounds is None else sampler_bounds(b), **kw)
    x = np.array(est.x0, float)
    x[st.index] = 1.0 if log else 0.0
    x, _ = st.set_init_state(x, st.ys_of(x))
    return est, st, x, b


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("name", list(MODELS))
def test_linear_models_against_the_exact_distribution(tmp_path, name):
    log, n = name == "loglinear", 1500
    est, st, x, b = _states(tmp_path, MODELS[name], log)
    a, V = st._smoothed_initial_state(x)
    ys = st.ys_of(x)[st.state_var]
    for call, evaluations in ((5, 6), (1, 2)):
        r, z, lp = Source(1), x, est.log_posterior(x, bounds=b)
        draws = np.empty((n, len(a)))
        for k in range(n):
            z, lp, neval = st.draw((False, call), z, lp, r)
            draws[k] = np.log(z[st.index] / ys) if log else z[st.index] - ys
            assert neval == evaluations
            proposed, accepted = st.last_draw["independent"]
            assert proposed == accepted                      # the proposal is the exact distribution
        assert lp == pytest.approx(est.log_posterior(z, bounds=b), abs=1e-9)
        assert np.array_equal(np.delete(z, st.index), np.delete(x, st.index))
        sd = np.sqrt(np.diag(V))
        assert np.all(np.abs(draws.mean(0) - a) < 4.5 * sd / np.sqrt(n))
        np.testing.assert_allclose(np.cov(draws.T) / np.outer(sd, sd), V / np.outer(sd, sd), atol=4.5 * np.sqrt(2 / n))


@pytest.mark.filterwarnings("ignore")
def test_dynares_rule_is_too_narrow(tmp_path):
    est, st, x, b = _states(tmp_path, MODELS["linear"], replicate_bugs=True)
    _, V = st._smoothed_initial_state(x)
    r, z, lp, draws = Source(1), x, est.log_posterior(x, bounds=b), []
    for _ in range(1500):
        z, lp, _ = st.draw((False, 5), z, lp, r)
        draws.append(z[st.index])
    np.testing.assert_allclose(np.std(draws, axis=0) / np.sqrt(np.diag(V)), 0.77, atol=0.05)


@pytest.mark.filterwarnings("ignore")
def test_bounds_truncate_the_distribution(tmp_path):
    """The sampler's bounds cut off a third and more of the smoother's distribution."""
    def cut(b):
        lb, ub = np.array(b[0], float), np.array(b[1], float)
        lb[2], ub[3] = -0.1, -0.4                             # init y, init x
        return lb, ub
    est, st, x, b = _states(tmp_path, MODELS["linear"], sampler_bounds=cut)
    x[st.index] = 0.1, -0.6
    a, V = st._smoothed_initial_state(x)
    ref = np.random.default_rng(0).multivariate_normal(a, V, 400000)
    ref = ref[(ref[:, 0] >= -0.1) & (ref[:, 1] <= -0.4)]
    r, z, lp, draws, n = Source(2), x, est.log_posterior(x, bounds=b), [], 2000
    for _ in range(n):
        z, lp, _ = st.draw((False, 5), z, lp, r)
        draws.append(z[st.index])
    draws = np.array(draws)
    assert draws[:, 0].min() >= -0.1 and draws[:, 1].max() <= -0.4
    sd = ref.std(0)
    assert np.all(np.abs(draws.mean(0) - ref.mean(0)) < 4.5 * sd / np.sqrt(n))
    np.testing.assert_allclose(draws.std(0) / sd, 1.0, atol=0.08)


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("data, n, tol", [(OBC_DATA, 1500, 0.12), (OBC_DATA2, 4000, 0.15)])
def test_occbin_against_a_grid(tmp_path, data, n, tol):
    est, st, x, b = _states(tmp_path, OBC, series=data, cls=OccbinEstimation)
    C = np.linalg.cholesky(st.get_pstar(x)[0][np.ix_(st.mf0, st.mf0)])
    grid = np.linspace(-4.5, 4.5, 46)
    pts = np.array([C @ (g, h) for g in grid for h in grid])
    lp = np.empty(len(pts))
    for k, p in enumerate(pts):
        z = x.copy()
        z[st.index] = p
        lp[k] = est.log_posterior(z, bounds=b)
    w = np.exp(lp - lp.max())
    w /= w.sum()
    mean = w @ pts
    sd = np.sqrt(w @ (pts - mean) ** 2)
    r, z, lp0, draws = Source(3), x, est.log_posterior(x, bounds=b), []
    for _ in range(n):
        z, lp0, neval = st.draw((False, 5), z, lp0, r)
        assert neval <= 7
        draws.append(z[st.index])
    draws = np.array(draws)[20:]
    assert np.all(np.abs(draws.mean(0) - mean) < tol * sd)
    np.testing.assert_allclose(draws.std(0) / sd, 1.0, atol=tol)


@pytest.mark.filterwarnings("ignore")
def test_occbin_early_rejection_gives_the_same_draws(tmp_path):
    out = []
    for fast in (False, True):
        est, st, x, b = _states(tmp_path, OBC, series=OBC_DATA2, cls=OccbinEstimation, fast_rejection=fast)
        r, z, lp = Source(3), x, est.log_posterior(x, bounds=b)
        for _ in range(60):
            z, lp, _ = st.draw((False, 5), z, lp, r)
        out.append(z)
    np.testing.assert_array_equal(*out)


@pytest.mark.parametrize("replicate", [False, True])
def test_mod_file_warns_once(tmp_path, replicate):
    """Dynare's bf.mod (OccBin); without Octave mode the run used to stop in the linear smoother of the starting point."""
    shutil.copy(EIS / "bf_eis.mod", tmp_path / "bf.mod")
    shutil.copy(EIS / "bf_datafile.mat", tmp_path / "datafile.mat")
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        res = pydyn.dynare(str(tmp_path / "bf.mod"), quiet=True, replicate_dynare_bugs=replicate)
    assert sum(BUG in str(w.message) for w in seen) == 1
    assert np.isfinite(float(res.oo_["posterior_mean"]["parameters"]["phip"]))
