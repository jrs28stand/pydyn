var aa;
varobs aa;
options_.irf=5;
bvar_density(datafile=bv3,first_obs=6,bvar_prior_train=3) 2;
bvar_forecast(nobs=50,forecast=6,bvar_replic=25) 1;
bvar_irf(1,'Cholesky');
