var aa bb cc;
varobs aa bb cc;
options_.irf=5;
bvar_forecast(datafile=bv3,first_obs=4,nobs=14,forecast=3,bvar_replic=80,bvar_prior_tau=0.1,bvar_prior_lambda=0,bvar_prior_mu=0,bvar_prior_train=2,bvar_prior_omega=3) 1;
bvar_irf(1,'Cholesky');
