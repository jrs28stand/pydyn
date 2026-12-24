var aa bb cc;
varobs aa bb cc;
bvar_density(datafile=bv3,first_obs=9,presample=3,nobs=50,bvar_prior_tau=2,bvar_prior_decay=1.5,bvar_prior_lambda=-3,bvar_prior_mu=1.5,bvar_prior_omega=2,bvar_prior_train=6) 3;
bvar_forecast(forecast=5,bvar_replic=60,conf_sig=0.8) 2;
bvar_irf(2,'Cholesky');
bvar_density 2;
