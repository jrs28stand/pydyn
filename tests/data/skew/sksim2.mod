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
stoch_simul(order=2,periods=300,irf=4,simul_replic=2,pruning,nograph,tex);
x = get_shock_skew_by_name('eta_r'); y = get_shock_skew_by_name('eta_r','eta_e','eta_r');
set_shock_skew_value('eta_e', 0); set_shock_skew_value('eta_z','eta_z','eta_z', 0.3);
stoch_simul(order=1,periods=150,irf=0,nograph) xhat pihat;
