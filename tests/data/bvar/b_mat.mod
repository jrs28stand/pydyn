var aa bb cc;
varobs aa bb cc;
bvar_density(datafile=bv3,first_obs=8,bvar_prior_train=5) 1;
options_.bvar_replic=30; options_.irf=4; options_.forecast=3; options_.nobs=50;
[ny,nx,p,q,f]=bvar.toolbox(2);
bvar.density(2);
bvar.forecast(2);
bvar.irf(2);
bvar.irf(1,'squareroot');
