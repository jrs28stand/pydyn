@#include "gnk.inc"
heteroskedastic_shocks;
var ea; periods 5:9; scales 3;
var er; periods 20; values 0.05;
end;
sensitivity(nodisplay,prior_range=0,Nsam=40,datafile=gnk_data,nobs=50,rmse=1,heteroskedastic_filter);
