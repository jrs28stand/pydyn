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
estimated_params;
stderr eta_e, 0.021228, 0, 10;
skew eta_a, -0.1948;
skew eta_r, 0.8128;
OMEGA, 0.15356, 0, 1;
end;
estimation(datafile='ireland2004_post1980.csv',mode_compute=0,kalman_algo=5,nobs=20,skewed_kalman_prune_tol=0.05,cova_compute=0,nograph,consider_all_endogenous,smoother,presample=4,rescale_prediction_error_covariance,prefilter=1);

