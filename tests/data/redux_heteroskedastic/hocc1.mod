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
shocks; var e_u; stderr 0.01; var e_r; stderr 0.005; end;
observation_trends;
y (0.001);
end;
heteroskedastic_shocks;
var e_u; periods 1:20; scales 3;
end;
varobs y;
occbin_setup(smoother_periods=100, smoother_first_period_occbin_update=60);
options_.occbin.smoother.plot=false;
calib_smoother(datafile='sd', smoother_redux, heteroskedastic_filter, filter_step_ahead=[1 2 8], filter_covariance, smoothed_state_uncertainty);
