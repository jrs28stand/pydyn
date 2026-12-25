"""The second user report on the lower-bound estimations: unknown option names are errors, the simulated OccBin filters at
order 1 need no k-order library, solution_and_rules with a Python steady state, pydyn.Estimation, progress and export of
chains, the convergence table, the regime table of the piecewise Kalman filter."""
import csv
import os

import numpy as np
import pytest

import pydyn
from pydyn import korder, posterior
from pydyn.occbin_filter import PKFResult

NK = """var y pi r rn; varexo e u; parameters beta kappa phi rho;
beta=0.99; kappa=0.1; phi=1.5; rho=0.8;
model(linear);
y = y(+1) - (r - pi(+1)) + rn;
pi = beta*pi(+1) + kappa*y;
[name='taylor', relax='zlb']
r = phi*pi + e;
[name='taylor', bind='zlb']
r = -0.01;
rn = rho*rn(-1) + u;
end;
occbin_constraints;
name 'zlb'; bind r <= -0.01; relax r > -0.01;
end;
steady_state_model; y=0; pi=0; r=0; rn=0; end;
shocks; var e; stderr 0.002; var u; stderr 0.01; end;
estimated_params;
rho, 0.8, beta_pdf, 0.7, 0.1;
stderr u, 0.01, inv_gamma_pdf, 0.01, inf;
end;
varobs y pi;
"""

FLOOR = """var x i; varexo u; parameters rho; rho=0.8;
model(linear);
x = rho*x(-1) + u;
[name='rule', relax='floor']
i = x;
[name='rule', bind='floor']
i = -0.01;
end;
occbin_constraints;
name 'floor'; bind i <= -0.01; relax i > -0.01;
end;
steady_state_model; x=0; i=0; end;
shocks; var u; stderr 0.01; end;
estimated_params; rho, 0.8, beta_pdf, 0.7, 0.1; end;
varobs x;
"""

AR = """var y; varexo e; parameters r m; r=0.5; m=1; model; y=(1-r)*m+r*y(-1)+e; end; shocks; var e; stderr 0.1; end;
estimated_params; r, 0.5, beta_pdf, 0.5, 0.2; end; varobs y;"""


def _model(tmp_path, text, **kw):
    (tmp_path / "m.mod").write_text(text)
    return pydyn.Model(pydyn.run_preprocessor(str(tmp_path / "m.mod")), **kw)


def _data():
    rng = np.random.default_rng(0)
    return {"y": rng.standard_normal(20) * 0.01, "pi": rng.standard_normal(20) * 0.005}


def test_unknown_names_are_errors(tmp_path):
    m = _model(tmp_path, NK)
    for occbin in ({"likelihood.nonsense_option": 1}, {"likelihood_nonsense": 1}, {"maxitt": 1}):
        with pytest.raises(KeyError, match="unknown option"):
            pydyn.OccbinEstimation(m, _data(), occbin=occbin)
    with pytest.raises(KeyError, match="did you mean 'likelihood.maxit'"):
        pydyn.OccbinEstimation(m, _data(), occbin={"likelihood.maxitt": 3})
    pydyn.OccbinEstimation(m, _data(), occbin={"likelihood_maxit": 20, "smoother.periods": 3}, presample=1)
    with pytest.raises(TypeError, match="did you mean 'presample'"):
        pydyn.OccbinEstimation(m, _data(), presampel=1)
    m.occbin_constraints = []
    with pytest.raises(TypeError, match="did you mean 'presample'"):
        pydyn.Estimation(m, _data(), presampel=1)
    with pytest.raises(TypeError, match="kernel_options.*did you mean 'bandwidth'"):
        posterior.posterior_moments(np.arange(20.0), density=True, kernel_options={"bandwith": 1})


def test_unknown_keyword_of_a_workspace_command(tmp_path):
    (tmp_path / "r.mod").write_text("var y; varexo e; parameters r; r=0.5; model(linear); y=r*y(-1)+e; end; "
                                    "shocks; var e; stderr 1; end;")
    ws = pydyn.dynare(str(tmp_path / "r.mod"), quiet=True)
    with pytest.raises(TypeError, match="did you mean 'irf'"):
        ws.stoch_simul(irff=3)
    ws.stoch_simul(irf=3, order=1)


@pytest.mark.parametrize("name, extra", [("enkf", {"obc_enkf_members": 50}), ("particle", {"obc_pf_particles": 50})])
def test_simulated_filters_at_order_1_need_no_library(tmp_path, monkeypatch, name, extra):
    m = _model(tmp_path, NK.replace("var u; stderr 0.01;", "var u; stderr 0.002; var y; stderr 0.002; var pi; stderr 0.001;")
               .replace("-0.01", "-0.05"))

    def make():
        return pydyn.OccbinEstimation(m, data, obc_method="news", obc_filter=name, obc_order=1, **extra)
    data = {k: 0.1 * v for k, v in _data().items()}
    have = any(c and os.path.exists(c) for c in korder.library_candidates())
    want = make().log_likelihood(make().x0) if have else None

    def missing(path=None):
        raise FileNotFoundError("libpydyn_korder.so not found")
    monkeypatch.setattr(korder, "_load", missing)
    est = make()
    got = est.log_likelihood(est.x0)
    assert np.isfinite(got)
    if have:                                # the rules agree to rounding; resampling then differs as between seeds
        assert got == pytest.approx(want, rel=2e-3)


def test_solution_with_a_python_steady_state(tmp_path):
    def steady(model, params, exo):
        return np.array([params[1]])
    m = _model(tmp_path, AR, steady_state_fn=steady)
    est = pydyn.Estimation(m, {"y": 1 + np.random.default_rng(0).standard_normal(30) * 0.1})
    for _ in range(2):                                      # the second time the likelihood has solved this point already
        sol = est.solution_and_rules(est.x0)
        np.testing.assert_allclose(sol.ghx, [[0.5]])
        assert sol.jacobian.shape == (1, 4)
        est.log_posterior(est.x0)


def test_chain_progress_export_and_table(tmp_path, capsys):
    m = _model(tmp_path, AR)
    est = pydyn.Estimation(m, {"y": 1 + np.random.default_rng(0).standard_normal(30) * 0.1})
    args = dict(replic=200, nblocks=2, jumping_covariance="identity_matrix", jscale=0.1)
    plain = est.sample(**args)
    assert capsys.readouterr().out == ""
    mc = est.sample(progress=100, parallel_workers=1, **args)
    out = capsys.readouterr().out.splitlines()
    assert len(out) == 4 and out[-1].startswith("chain 2: 200/200 draws, acceptance ")
    assert np.array_equal(mc.draws, plain.draws) and est.parallel_workers is None
    mc.to_csv(tmp_path / "d.csv")
    rows = list(csv.reader((tmp_path / "d.csv").open()))
    assert rows[0] == ["chain", "draw", "log_posterior", "r"] and len(rows) == 401
    assert float(rows[-1][3]) == mc.draws[1, -1, 0] and rows[-1][:2] == ["2", "200"]
    pytest.importorskip("pandas")
    assert list(mc.to_dataframe(drop=0.5).columns) == rows[0] and len(mc.to_dataframe(drop=0.5)) == 200


def test_convergence_table_on_known_series():
    rng = np.random.default_rng(1)
    iid = rng.standard_normal((2, 4000, 1))
    ar = np.zeros((2, 4000, 1))
    for t in range(1, 4000):
        ar[:, t] = 0.9 * ar[:, t - 1] + iid[:, t]
    a = posterior.convergence_table(iid, drop=0.0)["parameter 1"]
    b = posterior.convergence_table(ar, drop=0.0)["parameter 1"]
    assert abs(a["rhat"] - 1) < 0.01 and 6500 < a["ess"] <= 8000
    assert 14 < b["inefficiency"] < 24                      # (1 + 0.9) / (1 - 0.9) = 19
    apart = iid + np.array([0.0, 3.0])[:, None, None]
    assert posterior.convergence_table(apart, drop=0.0)["parameter 1"]["rhat"] > 1.5


def test_period_table_of_the_piecewise_filter(tmp_path):
    m = _model(tmp_path, FLOOR)
    x = np.zeros(20)
    x[8:11] = -0.03
    est = pydyn.OccbinEstimation(m, {"x": x})
    res = est.run_filter(est.x0)
    assert isinstance(res, PKFResult)
    t = res.period_table(["zlb"])
    assert list(t) == ["period", "log_likelihood", "binding_zlb", "quarters_zlb", "starts_in_zlb"]
    assert -sum(t["log_likelihood"]) == pytest.approx(res.LIK)
    assert any(t["binding_zlb"])
    for now, q, first in zip(t["binding_zlb"], t["quarters_zlb"], t["starts_in_zlb"]):
        assert (q > 0) == (first >= 0) and now == (first == 0)
    assert "binding_zlb" in str(t).splitlines()[0] and len(str(t).splitlines()) == 21
    hand = PKFResult(0.0, np.zeros(1), None, None, None, None, [((((0, 1, 0), (1, 3, 6)),))])
    assert hand.quarters_at_bound().tolist() == [[3]] and hand.period_table()["starts_in_1"] == [2]
