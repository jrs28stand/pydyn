// Tier-2 benchmark: fs2000 posterior mode with analytic_derivation. The pair fs2000_ad_on / fs2000_ad_off differs only
// in that option; model, priors, data (Dynare's fsdat_simul, 192 observations) and optimiser (csminwel, mode_compute=4) are the same.

@#include "fs2000.inc"

shocks;
var e_a; stderr 0.014;
var e_m; stderr 0.005;
end;

steady;

estimated_params;
alp, beta_pdf, 0.356, 0.02;
bet, beta_pdf, 0.993, 0.002;
gam, normal_pdf, 0.0085, 0.003;
mst, normal_pdf, 1.0002, 0.007,1.0002-3*0.007,1.0002+3*0.007;
rho, beta_pdf, 0.129, 0.05;
psi, beta_pdf, 0.65, 0.05;
del, beta_pdf, 0.01, 0.005;
stderr e_a, inv_gamma_pdf, 0.035449, inf;
stderr e_m, inv_gamma_pdf, 0.008862, inf;
end;

varobs gp_obs gy_obs;

options_.solve_tolf = 1e-12;

estimation(order=1,mode_compute=4,silent_optimizer,analytic_derivation,kalman_algo=1,datafile=fsdat_simul,nobs=192,mh_replic=0,plot_priors=0,prior_trunc=0,frequentist_smoother=false,nograph,nodiagnostic);
