@#include "gnk.inc"
options_.TeX=1;
estimation(datafile=gnk_data,nobs=60,mode_compute=4,mh_replic=0,nodisplay,silent_optimizer);
sensitivity(nodisplay,Nsam=80,pprior=0,mode_file='g_mct/Output/g_mct_mode',alpha2_stab=0.3,pvalue_corr=0.1,pvalue_ks=0.1);
sensitivity(nodisplay,Nsam=80,pprior=0,mode_file='g_mct/Output/g_mct_mode',datafile=gnk_data,nobs=60,rmse=1,stab=0,alpha_rmse=0.1);
sensitivity(nodisplay,Nsam=70,pprior=0,neighborhood_width=0.3,mode_file='g_mct/Output/g_mct_mode',redform=1,namendo=(y),namexo=(ea),threshold_redform=[-1 1]);
