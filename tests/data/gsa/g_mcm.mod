@#include "gnk.inc"
estimation(datafile=gnk_data,nobs=60,mode_compute=4,mh_replic=0,nodisplay,silent_optimizer);
sensitivity(nodisplay,Nsam=80,pprior=0,mode_file='g_mcm/Output/g_mcm_mode',datafile=gnk_data,nobs=60,rmse=1,alpha_rmse=0.1);
