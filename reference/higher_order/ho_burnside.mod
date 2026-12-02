// Higher-order pass: Burnside (1998) asset-pricing model (analytical policy function), Dynare 7.2 / Octave 8.4 reference.
// Orders 3 (unpruned: k_order_simul), 4 (pruned and not), 5 and 6: rules, simulations, GIRFs, simulated moments,
// simul_replic, forecasts; res.mat holds what tests/test_higher_order.py compares.
var y x;
varexo e;
parameters beta theta rho xbar;
xbar = 0.0179;
rho = -0.139;
theta = -1.5;
beta = 0.95;

model;
y = beta*exp(theta*x(+1))*(1+y(+1));
x = (1-rho)*xbar + rho*x(-1)+e;
end;

shocks;
var e; stderr 0.0348;
end;

initval;
x = xbar;
y = beta*exp(theta*xbar)/(1-beta*exp(theta*xbar));
end;
steady;

set_dynare_seed(2026);
stoch_simul(order=3, irf=6, replic=7, drop=20, periods=120, nograph, nofunctions, noprint);
o3_g3 = oo_.dr.g_3; o3_sim = oo_.endo_simul; o3_ex = oo_.exo_simul; o3_irf = oo_.irfs.y_e; o3_mean = oo_.mean; o3_var = oo_.var;
o3_ac = oo_.autocorr{2};

stoch_simul(order=4, irf=6, replic=5, drop=20, periods=150, nograph, nofunctions, noprint);
o4_g0 = oo_.dr.g_0; o4_g4 = oo_.dr.g_4; o4_sim = oo_.endo_simul; o4_irf = oo_.irfs.y_e; o4_mean = oo_.mean; o4_var = oo_.var;
o4_skew = oo_.skewness; o4_kurt = oo_.kurtosis;

stoch_simul(order=4, pruning, irf=6, replic=5, drop=20, periods=150, nograph, nofunctions, noprint);
o4p_sim = oo_.endo_simul; o4p_irf = oo_.irfs.y_e; o4p_pg4 = oo_.dr.pruning.g_4; o4p_pg2 = oo_.dr.pruning.g_2; o4p_mean = oo_.mean;

stoch_simul(order=5, irf=4, replic=3, drop=10, periods=0, nograph, nofunctions, noprint);
o5_g5 = oo_.dr.g_5; o5_irf = oo_.irfs.x_e; o5_has_mean = isfield(oo_, 'mean');

stoch_simul(order=6, irf=0, periods=60, drop=0, simul_replic=3, nograph, nofunctions, noprint);
o6_g6 = oo_.dr.g_6; o6_sim = oo_.endo_simul;

stoch_simul(order=4, irf=0, periods=0, nomoments, nograph, nofunctions, noprint);
forecast(periods=6);
f4_mean = oo_.forecast.Mean.y; f4_lb = oo_.forecast.HPDinf.y; f4_ub = oo_.forecast.HPDsup.y;

save('res.mat', 'o3_g3', 'o3_sim', 'o3_ex', 'o3_irf', 'o3_mean', 'o3_var', 'o3_ac', 'o4_g0', 'o4_g4', 'o4_sim', 'o4_irf', ...
     'o4_mean', 'o4_var', 'o4_skew', 'o4_kurt', 'o4p_sim', 'o4p_irf', 'o4p_pg4', 'o4p_pg2', 'o4p_mean', 'o5_g5', 'o5_irf', ...
     'o5_has_mean', 'o6_g6', 'o6_sim', 'f4_mean', 'f4_lb', 'f4_ub');
