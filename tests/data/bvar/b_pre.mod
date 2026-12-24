var aa bb cc;
varobs aa bb cc;
options_.irf=6;
bvar_forecast(datafile=bv3,first_obs=12,nobs=52,forecast=4,bvar_replic=50,prefilter=1,bvar_prior_lambda=0,bvar_prior_flat,bvar_prior_train=8) 2;
bvar_irf(2,'Cholesky');
