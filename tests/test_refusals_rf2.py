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


VAREXP_EVAL = "\nvar foo z x y;\nvarexo e_x e_y e_z;\nparameters a b c d e f beta ;\n\na =  .9;\nb = -.2;\nc =  .3;\nf =  .8;\nd =  .5;\ne =  .4;\n\nbeta = 1/(1+.02);\n\n// Define a VAR model from a subset of equations in the model block.\nvar_model(model_name = toto, eqtags = [ 'X' 'Y' 'Z' ]);\n\n// Define a VAR_EXPECTATION_MODEL\nvar_expectation_model(model_name = varexp, expression = diff(log(x)), auxiliary_model_name = toto, horizon = 1, discount = beta)  ;\n\nmodel;\n[ name = 'X' ]\ndiff(log(x)) = a*diff(log(x(-1))) + b*diff(log(x(-2))) + c*diff(z(-2)) + e_x;\n[ name = 'Z' ]\ndiff(z) = f*diff(z(-1)) + e_z;\n[ name = 'Y' ]\nlog(y) = d*log(y(-2)) + e*diff(z(-1)) + e_y;\n\nfoo = var_expectation(varexp);\nend;\n\n// Initialize the VAR expectation model, will build the companion matrix of the VAR.\nvar_expectation.initialize('varexp')\n\n// Update VAR_EXPECTATION reduced form parameters\nvar_expectation.update('varexp');\n\n// Print expanded VAR_EXPECTATION expression in a file (to be included in substitution.mod).\nvar_expectation.print('varexp');\n\nshocks;\n  var e_x = .01;\n  var e_y = .01;\n  var e_z = .01;\nend;\n\nverbatim;\n  initialconditions =zeros(3,4);\n  initialconditions(3,1) = .1; % foo(-1)\n  initialconditions(:,2) = .2; % y(-1)\n  initialconditions(3,3) = .3; % z(-1)\n  initialconditions(2,3) = .4; % z(-2)\n  initialconditions(3,4) = .5; % x(-1)\n  initialconditions(2,4) = .6; % x(-2)\n  initialconditions(1,4) = .7; % x(-3)\n  initialconditions = ...\n  dseries(initialconditions, dates('2000Q1'), {'foo', 'y','z', 'x'});\n  \n  ts = simul_backward_model(initialconditions, 15);\n  foo = ts.foo.data;\n  % Evaluate the (VAR) expectation term\n  ts{'toto'} = example1.var_expectations.varexp.evaluate(ts);\n  % Check tthat the evaluation is correct.\n  range = dates('2000Q4'):dates('2004Q2');\n  if max(abs(ts(range).foo.data-ts(range).toto.data))>1e-5\n     error('Expectation term evaluations do not match!')\n  end\nend;"


def test_var_expectation_evaluate(tmp_path):
    """var_expectation.print then <model>.var_expectations.<name>.evaluate(dseries): the expectation term of the backward
    simulation equals the model's own `foo` (the .mod file checks it and stops with an error otherwise)."""
    (tmp_path / "example1.mod").write_text(VAREXP_EVAL)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pydyn.dynare(str(tmp_path / "example1.mod"))


def test_shock_decomposition_backward(tmp_path):
    """shock_decomposition_backward: the contributions of all the shocks of a linear backward model add up to the simulation
    (linearity), group labels work, and an unknown group is an error."""
    mod = """var x y; varexo ex ey;
parameters a b;
a = 0.5; b = 0.3;
model;
x = a*x(-1) + ex;
y = b*y(-1) + 0.2*x(-1) + ey;
end;
shocks; var ex = 1; var ey = 1; end;
shock_groups; gx = ex; gy = ey; end;
init = zeros(2, 4);
ic = dseries(init, dates('2000Q1'), {'x', 'y', 'ex', 'ey'});
ts = simul_backward_model(ic, 30);
d1 = shock_decomposition_backward(ts, ic, {'ex', 'ey'});
d2 = shock_decomposition_backward(ts, ic, {'gx', 'gy'});
yy = ts.y.data(3:end);
"""
    (tmp_path / "m.mod").write_text(mod)
    r = run(tmp_path / "m.mod")
    ws = r.vars
    d1, d2, yy = np.asarray(ws["d1"]), np.asarray(ws["d2"]), np.asarray(ws["yy"]).ravel()
    assert d1.shape == (2, 2, 30)
    assert np.abs(d1[1, 0] + d1[1, 1] - yy).max() < 1e-12
    assert np.abs(d1 - d2).max() < 1e-12
    assert np.all(d1[0, 1] == 0.0) and np.abs(d1[0, 0]).max() > 0
    with pytest.raises(pydyn.ResultsError, match="Unknown shock group"):
        (tmp_path / "m2.mod").write_text(mod.replace("{'gx', 'gy'}", "{'gx', 'zz'}"))
        run(tmp_path / "m2.mod")


def test_univariate_smoother_heteroskedastic_matches_multivariate():
    """The univariate smoother with a time-varying Q (heteroskedastic_filter) gives the multivariate smoother's states, shocks,
    updated states and filtered k-step-ahead values when the measurement errors are diagonal (the two filters are
    algebraically equal), including in a diffuse start."""
    from pydyn import smoother as S
    rng = np.random.default_rng(11)
    m, p, nsh, smpl, nk = 3, 2, 2, 25, 3
    T = np.array([[0.7, 0.1, 0.0], [0.0, 0.5, 0.2], [0.0, 0.0, 0.3]])
    R = rng.standard_normal((m, nsh))
    Z = np.zeros((p, m)); Z[0, 0] = 1.0; Z[1, 1] = 1.0
    Q = np.empty((nsh, nsh, smpl + 1))
    for t in range(smpl + 1):
        Q[:, :, t] = np.diag(0.2 + rng.random(nsh))
    Hd = np.array([0.05, 0.02])
    Y = rng.standard_normal((p, smpl))
    from scipy.linalg import solve_discrete_lyapunov as lyap
    Pstar = lyap(T, R @ Q[:, :, 0] @ R.T)
    di = [list(range(p)) for _ in range(smpl)]
    a = S._smoother_multivariate(T, Z, R, Q, np.diag(Hd), None, Pstar, Y, di, nk, 1e-10, 1e-10, True, True, False)
    b = S._smoother_univariate(T, Z, R, Q, Hd, None, Pstar, Y, di, nk, 1e-10, 1e-10, True, True, False)
    for k in ("alphahat", "etahat", "updated", "aK", "V", "PK"):
        np.testing.assert_allclose(b[k], a[k], rtol=1e-8, atol=1e-10, err_msg=k)


def test_theoretical_moments_with_correlated_measurement_errors(tmp_path):
    """stoch_simul with a correlated measurement-error block: the theoretical moments use diag(M_.H) only (disp_th_moments,
    conditional_variance_decomposition), so they equal those of the same model without the correlation."""
    base = """var x y; varexo e u;
parameters a;
a = 0.5;
model;
x = a*x(-1) + e;
y = 0.3*x(-1) + u;
end;
shocks; var e = 0.01; var u = 0.01; var x; stderr 0.1; var y; stderr 0.2; %s end;
varobs x y;
stoch_simul(order=1, irf=0, nograph, nodisplay);
"""
    (tmp_path / "a.mod").write_text(base % "")
    (tmp_path / "b.mod").write_text(base % "corr x, y = 0.3;")
    ra, rb = run(tmp_path / "a.mod"), run(tmp_path / "b.mod")
    np.testing.assert_allclose(np.asarray(ra.oo_.var), np.asarray(rb.oo_.var), rtol=1e-12)


def test_dr_full_rank_of_backward_models(tmp_path):
    """stochastic_solvers.m sets oo_.dr.full_rank = 1 in the simplified code of backward models (order 1) and
    dyn_first_order_solver.m does not set it for a model with leads at stoch_simul."""
    back = "var x; varexo e; parameters a; a = 0.5; model; x = a*x(-1) + e; end; shocks; var e = 1; end; stoch_simul(order=1, irf=0, nograph);\n"
    fwd = ("var x; varexo e; parameters a; a = 0.5; model; x = a*x(+1) + e; end; shocks; var e = 1; end; "
           "stoch_simul(order=1, irf=0, nograph);\n")
    (tmp_path / "b.mod").write_text(back)
    (tmp_path / "f.mod").write_text(fwd)
    rb, rf = run(tmp_path / "b.mod"), run(tmp_path / "f.mod")
    assert float(np.asarray(rb.oo_.dr.full_rank)) == 1.0
    assert not hasattr(rf.oo_.dr, "full_rank")
