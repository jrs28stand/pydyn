var y pi i u;
varexo e eu;
parameters beta kappa phi rho;
beta = 0.99; kappa = 0.1; phi = 1.5; rho = 0.5;
model(linear);
pi = beta*pi(+1) + kappa*y + u;
y = y(+1) - (i - pi(+1)) + e;
i = phi*pi;
u = rho*u(-1) + eu;
end;
shocks; var e; stderr 0.01; var eu; stderr 0.01; end;
varobs y pi;
estimated_params;
phi, 1.5, normal_pdf, 1.5, 0.25;
rho, 0.5, normal_pdf, 0.5, 0.2;
end;
@#if PHASE == 1
estimation(datafile=nkdat, lik_init=2, mode_compute=4, mcmc_jumping_covariance=prior_variance, mh_replic=20, mh_nblocks=1, mh_jscale=0.3, nograph, nodiagnostic);
@#else
estimation(datafile=nkdat, lik_init=2, mode_compute=0, mode_file='nkq/Output/nkq_mode', mcmc_jumping_covariance=prior_variance, load_mh_file, mh_replic=0, mh_nblocks=1, mh_drop=0, sub_draws=20, smoother, nograph, nodiagnostic) y pi i u;
@#endif
