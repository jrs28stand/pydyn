@#include "fs2000.inc"
stoch_simul(order=1,periods=200,nomoments,nofunctions,irf=0);
send_endogenous_variables_to_workspace;
datatomfile('fsdat_simul',{'gp_obs','gy_obs'})
estimation(order=1,datafile=fsdat_simul,nobs=192,mh_replic=20,mh_nblocks=1,mh_drop=0.2,mode_compute=0,posterior_sampling_method='slice',estimate_initial_states_endogenous_prior,smoother,filtered_vars,consider_all_endogenous);
estimation(order=1,datafile=fsdat_simul,nobs=192,mh_replic=2,mh_nblocks=1,mh_drop=0.2,mode_compute=0,posterior_sampling_method='slice',estimate_initial_states_endogenous_prior,smoother,filtered_vars,consider_all_endogenous,load_mh_file,posterior_sampler_options=('rotated',1,'use_mh_covariance_matrix',1));
