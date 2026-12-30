@#include "gnk.inc"
sensitivity(nodisplay,prior_range=0,Nsam=50,datafile=gnk_data,nobs=60,rmse=1);
options_gsa.glue=1; options_gsa.load_stab=1; options_gsa.load_rmse=1;
gsa.run(M_,oo_,options_,bayestopt_,estim_params_,options_gsa);
