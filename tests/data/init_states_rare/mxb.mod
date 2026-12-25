@#include "fs2000.inc"
stoch_simul(order=1,periods=200,nomoments,nofunctions,irf=0);
send_endogenous_variables_to_workspace;
datatomfile('fsdat_simul',{'gp_obs','gy_obs'})
estimation(order=1,datafile=fsdat_simul,nobs=60,mh_replic=12,mh_nblocks=1,mh_drop=0.2,mode_compute=0,posterior_sampling_method='slice');
estimation(order=1,datafile=fsdat_simul,nobs=60,mh_replic=2,mh_nblocks=1,mh_drop=0.2,mode_compute=0,posterior_sampling_method='slice',load_mh_file,posterior_sampler_options=('maximize',1,'maximize_using_mh_bounds',1,'mode_compute',4));
