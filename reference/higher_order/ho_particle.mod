// Higher-order pass: nonlinear filters at order 3 (local_state_space_iteration_3, pruned and not), Dynare 7.2 / Octave 8.4
// reference: the likelihood at the initial values (initial_estimation_checks) for sis, sis with pruning, apf, gf, nlkf, and
// nonlinear_filter_initialization=2 (options_.debug: oo_.likelihood_at_initial_parameters). particle.pruning persists from one
// estimation statement to the next: apf with pruning at order 3 stops in Dynare 7.2 ('ghx' undefined), hence the reset.
@#include "first_spec_common.inc"

varobs q ca;

shocks;
var eeps = 0.04^2;
var nnu = 0.03^2;
var q = 0.01^2;
var ca = 0.01^2;
end;

options_.debug = true;
set_dynare_seed(5);
stoch_simul(order=3, periods=60, drop=0, irf=0, nograph, noprint);
send_endogenous_variables_to_workspace;
save('my_data.mat','q','ca');

estimation(datafile='my_data.mat',order=3,mode_compute=0,mh_replic=0,filter_algorithm=sis,number_of_particles=300,cova_compute=0,nograph);
l_sis = oo_.likelihood_at_initial_parameters;
estimation(datafile='my_data.mat',order=3,mode_compute=0,mh_replic=0,filter_algorithm=sis,number_of_particles=300,cova_compute=0,nograph,particle_filter_options=('pruning',true));
l_sisp = oo_.likelihood_at_initial_parameters;
estimation(datafile='my_data.mat',order=3,mode_compute=0,mh_replic=0,filter_algorithm=apf,number_of_particles=300,cova_compute=0,nograph,particle_filter_options=('pruning',false));
l_apf = oo_.likelihood_at_initial_parameters;
estimation(datafile='my_data.mat',order=3,mode_compute=0,mh_replic=0,filter_algorithm=gf,cova_compute=0,nograph);
l_gf = oo_.likelihood_at_initial_parameters;
estimation(datafile='my_data.mat',order=3,mode_compute=0,mh_replic=0,filter_algorithm=nlkf,cova_compute=0,nograph);
l_nlkf = oo_.likelihood_at_initial_parameters;
estimation(datafile='my_data.mat',order=3,mode_compute=0,mh_replic=0,filter_algorithm=sis,number_of_particles=200,nonlinear_filter_initialization=2,cova_compute=0,nograph,particle_filter_options=('pruning',true));
l_sis2p = oo_.likelihood_at_initial_parameters;
xdraw = randn(1,2);
save('res.mat', 'l_sis', 'l_sisp', 'l_apf', 'l_gf', 'l_nlkf', 'l_sis2p', 'xdraw');
