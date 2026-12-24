@#include "gnk.inc"
irf_calibration;
yobs(1:3), ea, [0.2, 1.1];
yobs(6), ea, [0, 0.4];
piobs, er, -;
robs(4), eu, [0.01, inf];
robs(2), eu, [0.02, 0.4];
end;
moment_calibration;
yobs,yobs(2), [0.3, 0.8];
yobs,yobs(1), +;
yobs,yobs, [0.2, 6];
yobs,robs(-2:1), +;
robs,piobs, [0.1, 0.9];
end;
sensitivity(nodisplay,Nsam=200,prior_range=0,pvalue_ks=0.2);
sensitivity(nodisplay,load_stab=1,pvalue_ks=0.2,alpha2_stab=0.4,pvalue_corr=0.01);
