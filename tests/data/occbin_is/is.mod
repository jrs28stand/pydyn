var y pi r u inot; varexo e_u e_r; parameters bet kap sig phi rho rlb;
bet=0.99; kap=0.1; sig=1; phi=1.5; rho=0.7; rlb=-0.01;
model;
y = y(+1) - sig*(r - pi(+1));
pi = bet*pi(+1) + kap*y + u;
inot = phi*pi + 0.5*inot(-1) + e_r;
u = rho*u(-1) + e_u;
[name='taylor', relax='zlb']
r = inot;
[name='taylor', bind='zlb']
r = rlb;
end;
occbin_constraints;
name 'zlb'; bind inot<rlb; relax inot>rlb;
end;
steady_state_model; y=0; pi=0; r=0; u=0; inot=0; end;
shocks; var e_u; stderr 0.01; var e_r; stderr 0.005; var y; stderr 0.005; var pi; stderr 0.002; end;
varobs y pi;
estimated_params;
stderr e_u, 0.01, , , uniform_pdf, , , 0.001, 0.05;
stderr e_r, 0.005, , , uniform_pdf, , , 0.001, 0.03;
rho, 0.7, , , normal_pdf, 0.6, 0.1;
end;
options_.occbin.likelihood.status=false;
estimation(datafile='simdata', mode_compute=5, nobs=60, mcmc_jumping_covariance='prior_variance', mh_replic=100, mh_nblocks=1, mh_jscale=0.05, nograph, nodiagnostic);
options_.occbin.posterior_importance_sampling.sub_draws=10;
oo_ = occbin.posterior_importance_sampling(M_, estim_params_, oo_, options_, bayestopt_);
