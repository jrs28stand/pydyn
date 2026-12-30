// a lower bound whose posterior draws all have periodic regimes; data simulated from the model
var y pi r u g inot; varexo e_u e_r e_g; parameters bet kap sig phi rho rhog rhoi rlb;
bet=0.99; kap=0.1; sig=1; phi=1.5; rho=0.7; rhog=0.8; rhoi=0.6; rlb=-0.005;
model;
y = y(+1) - sig*(r - pi(+1) - g);
pi = bet*pi(+1) + kap*y + u;
inot = (1-rhoi)*(phi*pi+0.2*y) + rhoi*inot(-1) + e_r;
u = rho*u(-1) + e_u; g = rhog*g(-1) + e_g;
[name='taylor', relax='zlb']
r = inot;
[name='taylor', bind='zlb']
r = rlb;
end;
occbin_constraints;
name 'zlb'; bind inot<rlb; relax inot>rlb;
end;
steady_state_model; y=0; pi=0; r=0; u=0; g=0; inot=0; end;
shocks; var e_u; stderr 0.002; var e_r; stderr 0.002; var e_g; stderr 0.006; end;
set_dynare_seed(2);
varobs y pi r;
estimated_params;
phi, 1.5, 1.05, 4, normal_pdf, 1.5, 0.2; rho, 0.7,,, beta_pdf, 0.7, 0.1; rhog,0.8,,,beta_pdf,0.8,0.07; rhoi,0.6,,,beta_pdf,0.6,0.1; kap,0.1,,,gamma_pdf,0.1,0.03;
stderr e_u,0.002,,,inv_gamma_pdf,0.002,0.002; stderr e_r,0.002,,,inv_gamma_pdf,0.002,0.001; stderr e_g,0.006,,,inv_gamma_pdf,0.006,0.002;
stderr y,0.001,,,inv_gamma_pdf,0.001,0.0005; stderr pi,0.0005,,,inv_gamma_pdf,0.0005,0.0002; stderr r,0.0003,,,inv_gamma_pdf,0.0003,0.0001;
end;
occbin_setup(likelihood_piecewise_kalman_filter,smoother_periods=150,smoother_check_ahead_periods=300,likelihood_check_ahead_periods=300);
estimation(datafile='dat.mat',mode_compute=4,optim=('MaxIter',1),mcmc_jumping_covariance=prior_variance,mh_replic=20,mh_nblocks=1,mh_jscale=0.15,sub_draws=5,nograph,plot_priors=0,smoother);

