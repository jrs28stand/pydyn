@#include "gnk.inc"
sensitivity(nodisplay,prior_range=0,Nsam=100,datafile=gnk_data,nobs=60,first_obs=5,rmse=1,pfilt_rmse=0.2,alpha_rmse=0.05,alpha2_rmse=0.01,var_rmse=(yobs,robs));
sensitivity(nodisplay,datafile=gnk_data,nobs=60,first_obs=5,rmse=1,load_stab=1,stab=0,load_rmse=1,pfilt_rmse=0.3,alpha_rmse=0.05,var_rmse=(yobs,robs),istart_rmse=4);
