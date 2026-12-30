@#include "gnk.inc"
options_.TeX=1;
estimation(datafile=gnk_data,nobs=60,mode_compute=4,mh_replic=600,mh_nblocks=2,mh_drop=0.5,mh_jscale=0.4,nodisplay,silent_optimizer,bayesian_irf,irf=8,filtered_vars,smoother,sub_draws=80) yobs piobs;
irf_calibration;
yobs(1), ea, [0, 2];
end;
sensitivity(nodisplay,stab=0,ppost=1,datafile=gnk_data,nobs=60,rmse=1,alpha_rmse=0.1,alpha2_rmse=0.05);
sensitivity(nodisplay,stab=0,ppost=1,pprior=0,redform=1,namendo=(y),namexo=(ea),threshold_redform=[-1 1.7]);
