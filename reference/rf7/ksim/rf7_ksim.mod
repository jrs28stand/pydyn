@#include "first_spec_common.inc"

varobs q ca;

shocks;
var eeps = 0.04^2;
var nnu = 0.03^2;
var q = 0.01^2;
var ca = 0.01^2;
end;

stoch_simul(order=3,periods=150, irf=0, nograph);
send_endogenous_variables_to_workspace;
save('my_data.mat','q','ca');

estimation(datafile='my_data.mat',order=2,mode_compute=0,mh_replic=0,filter_algorithm=sis,nonlinear_filter_initialization=2,cova_compute=0,nograph,number_of_particles=300);

xdraw = randn(1,3);
stoch_simul(order=2, periods=2, irf=0, drop=0, nograph, k_order_solver);
g2 = oo_.dr.g_2;
g1 = oo_.dr.g_1;
g0 = oo_.dr.g_0;
ghxx = oo_.dr.ghxx;
ghxu = oo_.dr.ghxu;
ghuu = oo_.dr.ghuu;
save('res.mat','xdraw','g0','g1','g2','ghxx','ghxu','ghuu');
