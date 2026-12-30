var y pi r x; varexo e u; parameters rho beta kappa phi;
rho=0.8; beta=0.99; kappa=0.1; phi=1.5;
model(linear); y = y(+1) - (r - pi(+1)) + x; pi = beta*pi(+1) + kappa*y; r = phi*pi + u; x = rho*x(-1) + e; end;
shocks; var e; stderr 0.5; var u; stderr 0.2; end;
estimated_params;
rho, beta_pdf, 0.6, 0.15;
kappa, gamma_pdf, 0.2, 0.1;
stderr e, inv_gamma_pdf, 0.6, inf;
phi, normal_pdf, 1.5, 0.1, 1.01, 3;
end;
varobs y pi;
estimation(order=1, datafile='dat.csv', posterior_sampling_method='dime_mcmc',
  posterior_sampler_options=('niter',60,'tune',30,'nchain',9,'gamma',0.7,'aimh_prob',0.3,'rho',0.9), nograph, mh_nblocks=1, sub_draws=40, bayesian_irf, irf=8, smoother, moments_varendo, forecast=4) y pi;
