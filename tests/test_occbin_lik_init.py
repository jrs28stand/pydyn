"""``lik_init`` 4 (Riccati equation) and 5 with OccBin: the piecewise Kalman filter, its smoother and Dynare's particle filter (Dynare bug
``occbin-lik-init-4-predicted-twice``).  tests/data/occbin_lik_init/octave.npz: data d1 (complete), d2 (gaps, also in period 1), d3 (nothing
observed in period 1), and Dynare 7.2's numbers under Octave: ``lik`` with first_period_occbin_update 1 and 3 and of the linear filter; the
smoother (S, U in levels, declaration order, E shocks; lin, lin0 deviations, decision-rule order)."""
import warnings
from pathlib import Path

import numpy as np
import pytest
from scipy.io import savemat

import pydyn
from pydyn import kalman
from pydyn.occbin_estimation import OccbinEstimation

DATA = Path(__file__).parent / "data" / "occbin_lik_init"
REF = np.load(DATA / "octave.npz")
BUG = "occbin-lik-init-4-predicted-twice"
CASES = dict(bind={}, free=dict(lim=100), blk=dict(block=True), blkf=dict(block=True, lim=100), unitf=dict(unit=True, lim=100))


def _text(name):
    c = CASES[name]
    text = (DATA / "model.mod").read_text().replace("LIM", str(c.get("lim", 1.5)))
    text = text.replace("BLOCK", "filter_initial_state; x(0)=1; s(0)=0.5; end;" if "block" in c else "").replace("RHO", "1" if "unit" in c else "rho")
    return text.replace("EST", "stderr e, inv_gamma_pdf, 0.5, 0.2;" if "unit" in c else "rho, beta_pdf, 0.9, 0.05;")


def _est(tmp_path, name, d="d1", replicate=False, **kw):
    (tmp_path / "m.mod").write_text(_text(name))
    m = pydyn.Model(pydyn.run_preprocessor(tmp_path / "m.mod"))
    m._replicate_dynare_bugs = replicate
    return OccbinEstimation(m, {"y": REF[d][:, 0], "z": REF[d][:, 1]}, **kw), [0.5 if name == "unitf" else 0.9]


ALL = [k[:-4] for k in REF.files if k.endswith("_lik")]


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("case", ALL)
def test_likelihood(tmp_path, case):
    name, d, li = case.split("_")
    first, third, linear = REF[case + "_lik"]
    for update, value in ((1, first), (3, third)):
        e, x = _est(tmp_path, name, d, True, lik_init=int(li), occbin={"likelihood.first_period_occbin_update": update})
        assert e.log_likelihood(x) == pytest.approx(value, abs=1e-9)
    e, x = _est(tmp_path, name, d, lik_init=int(li))
    got = e.log_likelihood(x)
    if name in ("free", "blkf"):                             # no binding constraint: the ordinary Kalman filter's likelihood
        assert got == pytest.approx(linear, abs=1e-6)        # (which stops updating its gain at riccati_tol)
    e.linear_likelihood = True
    if name != "unitf":                                      # (there the linear filter has a bug of its own, lik-init-5-pstar-nunit)
        assert e.log_likelihood(x) == pytest.approx(linear, abs=1e-9)


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("case", [k[:-2] for k in REF.files if k.endswith("_S")])
def test_smoother(tmp_path, case):
    name, d, li = case.split("_")
    e, x = _est(tmp_path, name, d, True, lik_init=int(li))
    s = e.smoother(x)
    for ours, key in ((s.smoothed + s.ys, "S"), (s.shocks, "E"), (s.updated + s.ys, "U"), (s.dr["lin_alphahat"], "lin"), (s.dr["lin_alphahat0"], "lin0")):
        np.testing.assert_allclose(ours, REF[f"{case}_{key}"], atol=1e-12)


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("d", ["d1", "d2", "d3"])
@pytest.mark.parametrize("name", ["free", "blkf"])
def test_smoother_without_a_binding_constraint(tmp_path, name, d):
    """The linear smoother; the state of period 0 from the joint normal distribution of the state and the data."""
    e, x = _est(tmp_path, name, d, lik_init=4)
    s = e.smoother(x)
    np.testing.assert_allclose(s.smoothed, s.linear_smoothed, atol=1e-12)
    np.testing.assert_allclose(s.shocks, s.linear_shocks, atol=1e-12)
    ctx, Q, H = e._context(x)
    a, P0 = e._initial_state(ctx, 4)
    n, T = ctx.mm, len(REF[d])
    V = np.zeros((n * T, n * T))
    var, powers = P0, [np.eye(n)]
    for t in range(T):
        var = ctx.T0 @ var @ ctx.T0.T + ctx.R0 @ Q @ ctx.R0.T
        powers.append(ctx.T0 @ powers[-1])
        for k in range(t, T):                                # cov(x(k), x(t))
            c = np.linalg.matrix_power(ctx.T0, k - t) @ var
            V[k * n:(k + 1) * n, t * n:(t + 1) * n], V[t * n:(t + 1) * n, k * n:(k + 1) * n] = c, c.T
    Zb = np.kron(np.eye(T), ctx.Z)
    cov0 = np.hstack([P0 @ powers[t + 1].T for t in range(T)]) @ Zb.T
    mean = Zb @ np.concatenate([powers[t + 1] @ a for t in range(T)])
    y = REF[d].ravel()
    o = ~np.isnan(y)
    S = (Zb @ V @ Zb.T + np.kron(np.eye(T), H))[np.ix_(o, o)]
    exact = a + cov0[:, o] @ np.linalg.solve(S, (y - mean)[o])
    np.testing.assert_allclose(s.smoothed0[ctx.r], exact, atol=1e-9)


def test_the_warning(tmp_path):
    for li, name, update, n in ((4, "free", 1, 1), (4, "free", 3, 0), (5, "free", 1, 0)):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            e, x = _est(tmp_path, name, lik_init=li, occbin={"likelihood.first_period_occbin_update": update})
            e.log_likelihood(x)
        assert sum(BUG in str(i.message) for i in w) == n


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("replicate", [False, True])
def test_no_solution_of_the_riccati_equation(tmp_path, monkeypatch, capsys, replicate):
    e, x = _est(tmp_path, "blk", replicate=replicate, lik_init=1)
    one = e.log_likelihood(x)
    e, x = _est(tmp_path, "blk", replicate=replicate, lik_init=4)

    def fails(*a):
        raise kalman.KalmanSteadyStateError("Unknown problem!")
    monkeypatch.setattr(kalman, "kalman_steady_state", fails)
    assert e.log_likelihood(x) == one
    assert "I switch to lik_init=1!" in capsys.readouterr().out
    with pytest.raises(kalman.KalmanSteadyStateError):
        e.smoother(x)


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("name", ["free", "bind"])
@pytest.mark.parametrize("li", [1, 4, 5])
def test_early_rejection(tmp_path, name, li):
    """The bound of the likelihood that stops the filter early (_max_data_density), with data that have gaps: the same value above the
    threshold, and the densities at their maximum are those of the ordinary filter."""
    from pydyn import occbin_filter as of
    e, x = _est(tmp_path, name, "d2", lik_init=li)
    value = e.log_likelihood(x)
    ctx, _, H = e._context(x)
    a, P = e._initial_state(ctx, li)
    bound = of._max_data_density(ctx, P, e._data_index, 1, li, 10.0, 1e-14, int(e._no_more_missing) + 1)
    P = kalman.kalman_steady_state(ctx.T0, ctx.R0 @ ctx.Q @ ctx.R0.T, e._mf, H) if li == 4 else P
    for t, di in enumerate(e._data_index):
        S = ctx.Z[di] @ P @ ctx.Z[di].T + H[np.ix_(di, di)]
        assert bound[t] == pytest.approx(np.linalg.slogdet(S)[1] + len(di) * np.log(2 * np.pi), abs=1e-9)
        P = ctx.T0 @ (P - P @ ctx.Z[di].T @ np.linalg.solve(S, ctx.Z[di] @ P)) @ ctx.T0.T + ctx.R0 @ ctx.Q @ ctx.R0.T
    prior = e.log_prior(np.array(x))
    assert e.rejection_log_posterior(x, value + prior - 50) == pytest.approx(value + prior, abs=1e-9)
    assert e.last_result.rejected_at == 0
    assert e.rejection_log_posterior(x, value + prior + 8) < value + prior + 8 and e.last_result.rejected_at


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("li", [4, 5])
def test_dynares_particle_filter(tmp_path, li):
    e, x = _est(tmp_path, "free", "d2", lik_init=li)
    p, _ = _est(tmp_path, "free", "d2", lik_init=li, occbin={"filter.particle.status": True})
    assert p.log_likelihood(x) == pytest.approx(e.log_likelihood(x), abs=1e-9)


@pytest.mark.filterwarnings("ignore")
def test_other_filters_refuse(tmp_path):
    for li in (4, 5):
        with pytest.raises(NotImplementedError, match="lik_init = 1"):
            _est(tmp_path, "free", lik_init=li, obc_filter="enkf", obc_method="news")


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("replicate", [False, True])
def test_changing_variances(tmp_path, replicate):
    """heteroskedastic_filter: the prediction for period 1 has that period's variances; the ordinary filter's likelihood."""
    text = _text("free") + "heteroskedastic_shocks; var e; periods 1:3; scales 2; end;\n"
    (tmp_path / "m.mod").write_text(text)
    m = pydyn.Model(pydyn.run_preprocessor(tmp_path / "m.mod"))
    d = {"y": REF["d1"][:, 0], "z": REF["d1"][:, 1]}
    e = OccbinEstimation(m, d, lik_init=4, heteroskedastic_filter=True, occbin={"likelihood.first_period_occbin_update": 3 if replicate else 1})
    a = e.log_likelihood([0.9])
    e.linear_likelihood = True
    assert a == pytest.approx(e.log_likelihood([0.9]), abs=1e-8)


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("rep", [False, True])
def test_estimation_command(tmp_path, rep):
    savemat(tmp_path / "d1.mat", {"y": REF["d1"][:, :1], "z": REF["d1"][:, 1:]})
    (tmp_path / "m.mod").write_text(_text("bind") + "estimation(datafile=d1, mode_compute=0, mh_replic=0, nograph, smoother, lik_init=4) x s y z xb;\n")
    oo = pydyn.dynare(tmp_path / "m.mod", quiet=True, replicate_dynare_bugs=rep).oo_
    S = np.column_stack([np.ravel(oo["SmoothedVariables"][v]) for v in ("x", "s", "y", "z", "xb")])
    assert (np.abs(S - REF["bind_d1_4_S"]).max() < 1e-10) == rep
