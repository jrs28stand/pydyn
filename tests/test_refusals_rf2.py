"""Fixes of the refused acceptance files (docs/REFUSALS.md, pass 'rf2')."""
import warnings

import numpy as np
import pytest

import pydyn

AR_EST = """var y; varexo e;
parameters rho;
rho = 0.5;
model;
y = rho*y(-1) + e;
end;
shocks; var e; stderr 0.1; end;
varobs y;
estimated_params;
rho, uniform_pdf,,, 0.01, 0.95;
stderr e, uniform_pdf,,, 0.01, 1;
end;
"""


def run(path):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pydyn.dynare(str(path))


def _data(tmp_path, n=60):
    rng = np.random.default_rng(3)
    y = np.zeros(n)
    for t in range(1, n):
        y[t] = 0.6 * y[t - 1] + 0.1 * rng.standard_normal()
    (tmp_path / "d.m").write_text("y = [" + "; ".join(f"{v:.8f}" for v in y) + "];\n")


@pytest.mark.parametrize("method", ["hssmc", "dsmh"])
def test_smc_sampler_results(tmp_path, method):
    """posterior_sampling_method hssmc / dsmh: no mode search (mode_compute and mh_replic are reset), the posterior statistics
    of the final particles (GetAllPosteriorDraws, no burn-in), oo_.MarginalDensity.<method>, oo_.posterior.metropolis.{mean,
    Variance} divided by the number of particles, and the parameters set to the posterior mean."""
    _data(tmp_path)
    opts = ("'steps',4,'particles',200,'lambda',2,'scale',.5,'target',.25" if method == "hssmc"
            else "'particles',16,'number_of_parallel_chains',2,'number_of_mh_steps_per_iteration',1,'number_of_iterations_with_particles_selection',2")
    (tmp_path / "s.mod").write_text(AR_EST + f"set_dynare_seed(7);\nestimation(datafile='d.m', mode_compute=4, mh_replic=2000, "
                                    f"posterior_sampling_method='{method}', posterior_sampler_options=({opts}), nograph);\n")
    res = run(tmp_path / "s.mod")
    oo = res.oo_
    assert np.isfinite(float(oo["MarginalDensity"][method]))
    assert "ModifiedHarmonicMean" not in oo["MarginalDensity"]
    pm = oo["posterior_mean"]
    rho, sd = float(pm["parameters"]["rho"]), float(pm["shocks_std"]["e"])
    assert 0.01 < rho < 0.95 and 0.01 < sd < 1
    mean = np.asarray(oo["posterior"]["metropolis"]["mean"], float).ravel()
    np.testing.assert_allclose(mean, [sd, rho], rtol=1e-10)           # xparam order: stderr first, then parameters
    assert np.asarray(oo["posterior"]["metropolis"]["Variance"]).shape == (2, 2)
    assert float(np.ravel(res.M_["params"])[0]) == pytest.approx(rho, rel=1e-12)


def test_smc_posterior_analyses_are_refused(tmp_path):
    _data(tmp_path)
    (tmp_path / "s.mod").write_text(AR_EST + "estimation(datafile='d.m', smoother, posterior_sampling_method='hssmc', "
                                    "posterior_sampler_options=('steps',4,'particles',200), nograph);\n")
    with pytest.raises(Exception, match="SMC sampler"):
        run(tmp_path / "s.mod")


TWO = """var y1 y2; varexo e1 e2;
parameters r1 r2 c;
r1 = 0.7; r2 = 0.4; c = 0.3;
model;
y1 = r1*y1(-1) + c*y2(-1) + e1;
y2 = r2*y2(-1) + e2;
end;
shocks; var e1; stderr 0.5; var e2; stderr 0.3; end;
varobs y1 y2;
"""


def test_filter_decomposition(tmp_path):
    """filter_decomposition: oo_.FilteredVariablesShockDecomposition (steps, variables, shocks, T + steps) of the multivariate
    and the univariate smoother agree (calib_smoother, two shocks, two observables)."""
    rng = np.random.default_rng(1)
    (tmp_path / "d.m").write_text("y1 = [" + "; ".join(f"{v:.8f}" for v in rng.standard_normal(40)) + "];\n"
                                  "y2 = [" + "; ".join(f"{v:.8f}" for v in rng.standard_normal(40)) + "];\n")
    outs = {}
    for algo in (0, 2):
        (tmp_path / f"s{algo}.mod").write_text(TWO + f"calib_smoother(datafile='d.m', filtered_vars, filter_step_ahead=[1,3], "
                                               f"filter_decomposition, kalman_algo={algo});\n")
        outs[algo] = np.asarray(run(tmp_path / f"s{algo}.mod").oo_["FilteredVariablesShockDecomposition"], float)
    a, b = outs[0], outs[2]
    assert a.shape == (2, 2, 2, 43)
    np.testing.assert_allclose(a, b, rtol=1e-8, atol=1e-10)
    assert np.all(a[:, :, :, 0] == 0) and np.any(a[:, :, :, 5] != 0)


def test_selected_variables_only_with_filter_covariance_and_decomposition(tmp_path):
    """selected_variables_only no longer refuses filter_covariance: the k-step variances and the decomposition of the listed
    variable are those of the full run."""
    rng = np.random.default_rng(2)
    (tmp_path / "d.m").write_text("y1 = [" + "; ".join(f"{v:.8f}" for v in rng.standard_normal(40)) + "];\n"
                                  "y2 = [" + "; ".join(f"{v:.8f}" for v in rng.standard_normal(40)) + "];\n")
    est = ("estimated_params; r1, 0.7, uniform_pdf,,, 0, 1; end;\n"
           "estimation(datafile='d.m', mode_compute=0, mh_replic=0, smoother, filtered_vars, filter_step_ahead=[1,3], filter_covariance, "
           "filter_decomposition{} nograph) {};\n")
    (tmp_path / "full.mod").write_text(TWO + est.format(",", "y2"))
    (tmp_path / "sel.mod").write_text(TWO + est.format(", selected_variables_only,", "y2"))
    full, sel = run(tmp_path / "full.mod").oo_, run(tmp_path / "sel.mod").oo_
    fv, sv = np.asarray(full["FilteredVariablesKStepAheadVariances"]), np.asarray(sel["FilteredVariablesKStepAheadVariances"])
    assert sv.shape == (2, 1, 1, 43)
    np.testing.assert_allclose(sv[:, 0, 0, :], fv[:, 1, 1, :], rtol=1e-10, atol=1e-14)
    fd, sd = np.asarray(full["FilteredVariablesShockDecomposition"]), np.asarray(sel["FilteredVariablesShockDecomposition"])
    np.testing.assert_allclose(sd[:, 0], fd[:, 1], rtol=1e-10, atol=1e-14)


RBC_PF = """var c k a; varexo e;
parameters beta delta alpha rho;
beta = 0.96; delta = 0.1; alpha = 0.35; rho = 0.9;
model;
c^(-2) = beta*c(+1)^(-2)*(alpha*exp(a(+1))*k^(alpha-1) + 1 - delta);
k = exp(a)*k(-1)^alpha + (1-delta)*k(-1) - c;
a = rho*a(-1) + e;
end;
steady_state_model;
a = 0;
k = ((1/beta - 1 + delta)/alpha)^(1/(alpha-1));
c = k^alpha - delta*k;
end;
initval; e = 0; end;
steady;
endval; e = 0; end;
shocks; var e; periods 1; values 0.05; end;
perfect_foresight_setup(periods=60);
perfect_foresight_solver;
r = perfect_foresight_problem(reshape(oo_.endo_simul(:, 2:end-1),[],1), oo_.endo_simul(:, 1), oo_.endo_simul(:, end), oo_.exo_simul, M_.params, oo_.steady_state, options_.periods, M_, options_);
r_wrong = perfect_foresight_problem(reshape(oo_.endo_simul(:, 2:end-1),[],1)*1.01, oo_.endo_simul(:, 1), oo_.endo_simul(:, end), oo_.exo_simul, M_.params, oo_.steady_state, options_.periods, M_, options_);
"""


def test_perfect_foresight_problem_function(tmp_path):
    """The stacked residual function the .mod code can call (lmmcp/sw_newton): zero at the solution, not elsewhere."""
    (tmp_path / "p.mod").write_text(RBC_PF)
    res = run(tmp_path / "p.mod")
    r, rw = np.asarray(res.vars["r"], float), np.asarray(res.vars["r_wrong"], float)
    assert r.shape == (180, 1) and np.max(np.abs(r)) < 1e-5
    assert np.max(np.abs(rw)) > 1e-3


TWO_VAR = """var x z; varexo e u;
parameters a b;
a = 0.5; b = 0.4;
model(linear);
x = a*x(-1) + e;
z = b*z(-1) + 0.3*x + u;
end;
shocks; var e; stderr 0.1; var u; stderr 0.1; end;
varobs x z;
estimated_params;
a, beta_pdf, 0.5, 0.2;
b, beta_pdf, 0.4, 0.2;
end;
"""


def test_dsge_var_bayesian_irf(tmp_path):
    """bayesian_irf with dsge_var: oo_.PosteriorIRF.bvardsge next to .dsge, one series per variable and shock."""
    rng = np.random.default_rng(5)
    n = 80
    x = np.zeros(n); z = np.zeros(n)
    for t in range(1, n):
        x[t] = 0.5 * x[t - 1] + 0.1 * rng.standard_normal()
        z[t] = 0.4 * z[t - 1] + 0.3 * x[t] + 0.1 * rng.standard_normal()
    (tmp_path / "d.m").write_text("x = [" + "; ".join(f"{v:.8f}" for v in x) + "];\nz = [" + "; ".join(f"{v:.8f}" for v in z) + "];\n")
    (tmp_path / "m.mod").write_text(TWO_VAR + "estimation(datafile=d, first_obs=3, dsge_var=1, dsge_varlag=1, mode_compute=4, silent_optimizer, "
                                    "mh_replic=200, mh_nblocks=1, mh_jscale=0.5, bayesian_irf, irf=8, nograph, nodisplay);\n")
    r = run(tmp_path / "m.mod")
    irf = r.oo_.PosteriorIRF
    for k in ("Mean", "Median", "Var", "deciles", "HPDinf", "HPDsup"):
        assert hasattr(irf.bvardsge, k)
    assert np.asarray(irf.bvardsge.Mean.x_e).size == 8
    assert np.asarray(irf.bvardsge.Mean.z_u).size == 8
    assert np.asarray(irf.dsge.Mean.x_e).size == 8
