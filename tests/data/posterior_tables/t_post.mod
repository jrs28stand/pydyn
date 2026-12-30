@#include "gnk.inc"
options_.TeX=1;
estimation(datafile=gnk_data,nobs=60,mode_compute=4,mode_check,mh_replic=600,mh_nblocks=2,mh_drop=0.5,mh_jscale=0.4,nodisplay,silent_optimizer,bayesian_irf,irf=8,filtered_vars,smoother,sub_draws=80,moments_varendo,forecast=5,raftery_lewis_diagnostics,conditional_variance_decomposition=[1 4],tex) yobs piobs;
generate_trace_plots(1);
