@#include "gnk.inc"
sensitivity(nodisplay,Nsam=60,datafile=gnk_data,nobs=60,rmse=1,prior_range=0,presample=3);
sensitivity(nodisplay,Nsam=60,datafile=gnk_data,nobs=40,first_obs=11,rmse=1,kalman_algo=2);
