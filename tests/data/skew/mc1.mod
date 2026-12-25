@#include "ireland2004_model.inc"
OMEGA  = 0.15356; RHO_PI = 0.28761; RHO_G  = 0.33795; RHO_X  = 0.28325; RHO_A  = 0.91704; RHO_E  = 0.98009;
shocks;
var eta_a; stderr 2.5232;
var eta_e; stderr 0.021228;
var eta_z; stderr 0.79002;
var eta_r; stderr 0.28384;
skew eta_a = -0.1948;
skew eta_e = -0.2140;
skew eta_z = -0.9950;
skew eta_r = 0.8128;
end;
estimated_params; stderr eta_e, 0.0212,,,inv_gamma_pdf,0.05,0.5; OMEGA,0.15,,,beta_pdf,0.15,0.05; skew eta_a,-0.19,,,normal_pdf,0,0.3; skew eta_r,0.8,,,uniform_pdf,,,-0.99,0.99; end;
estimated_params_init; stderr eta_e, 0.0212; end; estimation(datafile='ireland2004_post1980.csv',kalman_algo=5,nobs=12,mode_compute=8,optim=('MaxIter',2),cova_compute=0,mh_replic=40,mh_nblocks=2,consider_all_endogenous,mh_drop=0.5,skewed_kalman_prune_tol=0.1,mh_jscale=0.3,posterior_max_subsample_draws=20,sub_draws=10,nograph,mcmc_jumping_covariance=prior_variance,tex);
