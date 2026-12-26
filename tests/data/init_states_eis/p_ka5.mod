@#include "fs2000.inc"
stoch_simul(order=1,periods=200,nomoments,nofunctions,irf=0);
send_endogenous_variables_to_workspace;
datatomfile('fsdat_simul',{'gp_obs','gy_obs'})
estimation(order=1,datafile=fsdat_simul,nobs=192,mh_replic=0,mode_compute=0,mode_file=ka5_mode,posterior_sampling_method='slice',estimate_initial_states_endogenous_prior,smoother,kalman_algo=5) y m P;
