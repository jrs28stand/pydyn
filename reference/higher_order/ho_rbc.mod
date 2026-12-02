// Higher-order pass: RBC with two shocks, a lag and a lead of two periods (auxiliary variables), Dynare 7.2 / Octave 8.4
// reference. Orders 3 and 5, pruned and not: rules, simulations, GIRFs, simulated moments with the variance decomposition
// (one-shock simulations), relative_irf, irf_shocks, simul_replic, histval start (order 4, still pruned: options_.pruning persists).
var c k a g y ylag2 cl2;
varexo ea eg;
parameters alpha beta delta rho rhog sig gbar;
alpha = 0.33; beta = 0.98; delta = 0.03; rho = 0.9; rhog = 0.8; sig = 2; gbar = 0.15;

model;
c^(-sig) = beta*c(+1)^(-sig)*(alpha*exp(a(+1))*k^(alpha-1) + 1 - delta);
k = exp(a)*k(-1)^alpha + (1-delta)*k(-1) - c - g;
a = rho*a(-1) + ea;
log(g) = (1-rhog)*log(gbar) + rhog*log(g(-1)) + eg;
y = exp(a)*k(-1)^alpha;
ylag2 = y(-2);
cl2 = c(+2);
end;

steady_state_model;
a = 0;
g = gbar;
k = ((1/beta - 1 + delta)/alpha)^(1/(alpha-1));
y = k^alpha;
c = y - delta*k - g;
ylag2 = y;
cl2 = c;
end;

shocks;
var ea; stderr 0.01;
var eg; stderr 0.005;
corr ea, eg = 0.3;
end;

steady;
set_dynare_seed(7);
stoch_simul(order=3, irf=5, replic=6, drop=15, periods=200, nograph, nofunctions, noprint);
r3_g3 = oo_.dr.g_3; r3_sim = oo_.endo_simul; r3_irf_c = oo_.irfs.c_ea; r3_irf_k = oo_.irfs.k_eg; r3_mean = oo_.mean;
r3_var = oo_.var; r3_vd = oo_.variance_decomposition;

stoch_simul(order=3, pruning, irf=5, replic=6, drop=15, periods=200, nograph, nofunctions, noprint);
r3p_sim = oo_.endo_simul; r3p_irf_y = oo_.irfs.y_ea; r3p_vd = oo_.variance_decomposition;

stoch_simul(order=5, irf=4, replic=4, drop=10, periods=120, relative_irf, irf_shocks=(eg), nograph, nofunctions, noprint);
r5_g5 = oo_.dr.g_5; r5_g0 = oo_.dr.g_0; r5_sim = oo_.endo_simul; r5_irf_c = oo_.irfs.c_eg; r5_vd = oo_.variance_decomposition;
r5_mean = oo_.mean;

stoch_simul(order=5, pruning, irf=0, periods=120, drop=10, nograph, nofunctions, noprint);
r5p_sim = oo_.endo_simul; r5p_pg5 = oo_.dr.pruning.g_5(:, 1:97:end);

histval;
k(0) = 3;
a(0) = 0.02;
end;
stoch_simul(order=4, irf=0, periods=50, drop=0, simul_replic=2, nograph, nofunctions, noprint);
r4h_sim = oo_.endo_simul;

save('res.mat', 'r3_g3', 'r3_sim', 'r3_irf_c', 'r3_irf_k', 'r3_mean', 'r3_var', 'r3_vd', 'r3p_sim', 'r3p_irf_y', 'r3p_vd', ...
     'r5_g5', 'r5_g0', 'r5_sim', 'r5_irf_c', 'r5_vd', 'r5_mean', 'r5p_sim', 'r5p_pg5', 'r4h_sim');
