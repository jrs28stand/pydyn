var aa bb cc;
varobs aa bb cc;
options_.irf=7;
bvar_forecast(datafile='bv3.csv',first_obs=6,nobs=60,forecast=3,bvar_replic=41,noconstant,bvar_prior_mu=0,bvar_prior_omega=1,bvar_prior_train=4) 1;
bvar_irf(1,'SquareRoot');
