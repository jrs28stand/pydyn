@#include "gnk.inc"
irf_calibration;
yobs(1:3), ea, [0.1, 0.8];
piobs, er, -;
end;
moment_calibration;
yobs,yobs(1), +;
yobs,robs(-(1:2)), [-0.5, inf];
end;
options_.prior_mc=60;
prior simulate;
prior moments moments(distribution);
estimation(datafile=gnk_data,nobs=60,mode_compute=4,mh_replic=0,nodisplay,silent_optimizer);
options_gsa.Nsam=50; options_gsa.prior_range=0; options_gsa.pvalue_ks=0.3; options_gsa.nodisplay=1;
gsa.run(M_,oo_,options_,bayestopt_,estim_params_,options_gsa);
[H,P,d]=gsa.smirnov_test((1:9)'/9,([2 4 4 7 8]'/9).^2,0.1);
