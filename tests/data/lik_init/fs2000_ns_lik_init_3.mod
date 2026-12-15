
@#include "fs2000_ns_common.inc"

options_.debug=1;
options_.lik_init = 3;

oo_ = initial_estimation_checks(str2func('dsge_likelihood'),xparam1,dataset_,dataset_info,M_,estim_params_,options_,bayestopt_,bounds,oo_);
