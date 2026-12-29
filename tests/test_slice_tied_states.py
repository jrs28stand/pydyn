"""slice-initial-states-fixed-values: a slice step in one parameter, with initial states that obey exact relations, against the
exact posterior of that parameter (the likelihood of the usual estimation on a grid, the other parameters fixed)."""
import warnings

import numpy as np
import pytest

import pydyn
from pydyn.estimation import Estimation
from pydyn.init_states import InitStates
from pydyn.samplers import rotated_slice_iteration, slice_iteration
from test_init_state_draw import MODELS, Source, _data

BUG = "slice-initial-states-fixed-values"
HEAD = "varexo e u; parameters rho a k; rho=0.8; a=0.5; k=%s;\n"
END = "shocks; var e; stderr 0.5; var u; stderr 0.5; end;\nestimated_params; k, %s; end; varobs %s;\n"
CASES = {
    # the relation s = y - x + k has a constant: the steady state moves with k
    "constant": ("var y x s;" + HEAD % 0 + "model(linear); y=rho*y(-1)+e; x=a*x(-1)+0.3*(s(-1)+x(-1)-k)+u; s=y-x+k; end;\n"
                 "steady_state_model; y=0; x=0; s=k; end;\n" + END % ("normal_pdf, 0, 0.5", "y s"), False),
    # w = k*y: the space the states live in moves with k
    "slope": ("var y x w;" + HEAD % 1 + "model(linear); y=rho*w(-1)/k+e; x=a*x(-1)+0.3*y(-1)+u; w=k*y; end;\n"
              + END % ("inv_gamma_pdf, 1, 0.25", "x w"), False),
    "slope-loglinear": ("var y x w;" + HEAD % 1 + "model; log(y)=0.5*(1-rho)+rho*log(w(-1))/k+e; "
                        "log(x)=a*log(x(-1))+0.3*(log(y(-1))-0.5)+u; log(w)=k*log(y); end;\n"
                        "steady_state_model; y=exp(0.5); x=1; w=y^k; end;\n" + END % ("inv_gamma_pdf, 1, 0.25", "x w"), True),
}


def _estimations(tmp_path, name):
    text, log = CASES[name]
    _data(tmp_path / "dat.m")
    ns = {}
    for line in (tmp_path / "dat.m").read_text().splitlines():
        k, v = line.split("=")
        ns[k] = np.array([float(z) for z in v.strip("[];").split(";")])
    y, x = ns["y"], ns["x"]
    series = {"y": np.exp(y + 0.5), "x": np.exp(x), "w": np.exp(y + 0.5)} if log else {"y": y, "x": x, "w": y, "s": y - x + 0.7}
    _data(tmp_path / "dat.m", **series)
    (tmp_path / "m.mod").write_text(text)
    return [Estimation(pydyn.Model(pydyn.run_preprocessor(tmp_path / "m.mod")), datafile=str(tmp_path / "dat"), loglinear=log, **o)
            for o in ({}, dict(estimate_initial_states_endogenous_prior=True, posterior_sampling_method="slice"))]


def _chain(est, n, replicate=False, rotated=False):
    b = est.prior.bounds(1e-10)
    st = InitStates(est, b, b, replicate_bugs=replicate)
    k = est.names.index("k")
    r, z = Source(4), np.array(est.x0, float)
    z = st.draw(True, z, np.nan, r)[0]
    ref = InitStates(est, b, b)
    def logpost(v):
        return est.log_posterior(v, bounds=b)
    out = np.empty(n)
    for i in range(n):
        if rotated:
            v = np.zeros((est.n, 1))
            v[k] = 1.0
            z, lp, _ = rotated_slice_iteration(logpost, z, b[0], b[1], v, np.array([0.6]), r, init_states=st)
            z, lp, _ = ref.draw((False, 1), z, lp, r)
        else:
            z, lp, _, _ = slice_iteration(logpost, z, b[0], b[1], np.full(est.n, 0.6), r, None, False, None, None, init_states=st,
                                          replicate_bugs=replicate)
        assert lp == pytest.approx(logpost(z), abs=1e-8)
        out[i] = z[k]
    return out


def _exact(usual):
    grid = np.linspace(0.02, 2.6, 517) if usual.x0[0] > 0.5 else np.linspace(-1.5, 3.0, 901)
    b = usual.prior.bounds(1e-10)
    lp = np.array([usual.log_posterior(np.array([g]), bounds=b) for g in grid])
    w = np.exp(lp - lp.max())
    w /= w.sum()
    m = w @ grid
    return m, np.sqrt(w @ (grid - m) ** 2)


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("rotated", [False, True])
@pytest.mark.parametrize("name", list(CASES))
def test_against_the_usual_estimation(tmp_path, name, rotated):
    usual, est = _estimations(tmp_path, name)
    m, s = _exact(usual)
    draws = _chain(est, 2000, rotated=rotated)
    se = np.std(draws.reshape(20, -1).mean(1)) / np.sqrt(20)
    print(name, rotated, "exact", m, s, "draws", draws.mean(), draws.std(), "se", se)
    assert se < 0.08 * s
    assert abs(draws.mean() - m) < 4 * se
    assert draws.std() == pytest.approx(s, rel=0.12)


def test_dynares_rule_and_the_warning(tmp_path):
    """After Dynare's step in k the states contradict s = y - x + k; the corrected step keeps it.  (Dynare's next rotated step can then
    look for an acceptable point for ever, so each step starts from a new draw.)"""
    from pydyn.dynare_bugs import run_scope
    _, est = _estimations(tmp_path, "constant")
    b, n = est.prior.bounds(1e-10), est.names
    k, iy, ix, js = (n.index(v) for v in ("k", "init y", "init x", "init s"))
    v = np.zeros((est.n, 1))
    v[k] = 1.0
    for replicate in (True, False):
        st = InitStates(est, b, b, replicate_bugs=replicate)
        gap = []
        est.model._dynare_bug_seen = set()
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            with run_scope(est.model):
                r = Source(4)
                for _ in range(5):
                    z = st.draw(True, np.array(est.x0, float), np.nan, r)[0]
                    z, _, _ = rotated_slice_iteration(lambda t: est.log_posterior(t, bounds=b), z, b[0], b[1], v, np.array([0.6]), r,
                                                      init_states=st)
                    gap.append(abs(z[js] - (z[iy] - z[ix] + z[k])))
        assert sum(BUG in str(w.message) for w in seen) == 1
        assert max(gap) > 0.05 if replicate else max(gap) < 1e-12


def test_untied_models_are_not_concerned(tmp_path):
    _data(tmp_path / "dat.m")
    (tmp_path / "m.mod").write_text(MODELS["linear"])
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        est = Estimation(pydyn.Model(pydyn.run_preprocessor(tmp_path / "m.mod")), datafile=str(tmp_path / "dat"),
                         estimate_initial_states_endogenous_prior=True, posterior_sampling_method="slice")
        est.sample(replic=3, nblocks=1, seed=1)
    assert not any(BUG in str(w.message) for w in seen)


@pytest.mark.filterwarnings("ignore")
def test_occbin_early_rejection_gives_the_same_draws(tmp_path):
    from pydyn.occbin_estimation import OccbinEstimation
    from test_init_state_draw import OBC, OBC_DATA2, _states
    text = OBC.replace("var q r rlag rnot;", "var q r rlag rnot w;").replace("rhop*q(-1)", "rhop*(w(-1)/phip+q(-1))/2").replace(
        "end; steady;", "w = phip*q; end; steady;", 1)
    out = []
    for fast in (False, True):
        est, st, x, b = _states(tmp_path, text, series=OBC_DATA2, cls=OccbinEstimation, fast_rejection=fast)
        assert st.tied(x)
        r = Source(2)
        rejection = (lambda v, thr: est.rejection_log_posterior(v, thr, bounds=b)) if fast else None
        for _ in range(12):
            x, lp, _, _ = slice_iteration(lambda v: est.log_posterior(v, bounds=b), x, b[0], b[1], np.full(est.n, 0.2), r, None, False, None,
                                          rejection, init_states=st)
        assert lp == pytest.approx(est.log_posterior(x, bounds=b), abs=1e-8)
        w, phip, q = (x[est.names.index(v)] for v in ("init w", "phip", "init q"))
        assert w == pytest.approx(phip * q, abs=1e-10)
        out.append(x)
    np.testing.assert_allclose(*out, rtol=0, atol=1e-10)
