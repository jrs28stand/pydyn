var y pi r u inot w; varexo e_u e_r; parameters bet kap sig phi rho rlb;
bet=0.99; kap=0.1; sig=1; phi=1.5; rho=0.7; rlb=-0.01;
model;
y = y(+1) - sig*(r - pi(+1));
pi = bet*pi(+1) + kap*y + u;
inot = phi*pi + 0.5*inot(-1) + e_r;
u = rho*u(-1) + e_u;
w = 2 + 0.5*w(-1) + u;
[name='taylor', relax='zlb']
r = inot;
[name='taylor', bind='zlb']
r = rlb;
end;
occbin_constraints;
name 'zlb'; bind inot<rlb; relax inot>rlb;
end;
steady_state_model; y=0; pi=0; r=0; u=0; inot=0; w=4; end;
shocks; var e_u; stderr 0.01; var e_r; stderr 0.005; end;
observation_trends;
y (0.001);
end;
varobs y;
estimated_params;
rho, 0.7, beta_pdf, 0.7, 0.1;
end;
occbin_setup(likelihood_piecewise_kalman_filter, smoother_piecewise_kalman_filter);
estimation(datafile='simdata', mode_compute=4, optim=('MaxIter',1), mcmc_jumping_covariance=identity_matrix, mh_replic=16, mh_nblocks=1, mh_jscale=0.05, sub_draws=5, nobs=40, smoother, smoothed_state_uncertainty, nograph, plot_priors=0) y r;
