@#include "gnk.inc"
observation_trends;
yobs (kappa/10);
end;
sensitivity(nodisplay,prior_range=0,Nsam=40,datafile=gnk_data,nobs=50,rmse=1);
