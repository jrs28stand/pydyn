var y pi r u inot; varexo e_u e_r e_v; parameters bet kap sig phi rho rlb;
bet=0.99; kap=0.1; sig=1; phi=1.5; rho=0.7; rlb=-0.01;
model;
y = y(+1) - sig*(r - pi(+1)) + e_v;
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
shocks; var e_u; stderr 0.01; var e_r; stderr 0.005; var e_v; stderr 0.003; end;
heteroskedastic_shocks;
var e_u; periods 10:20; scales 3;
end;
varobs y pi;
occbin_setup;
options_.occbin.likelihood.first_period_occbin_update=30;
options_.occbin.smoother.first_period_occbin_update=30;
estimated_params;
stderr e_u, 0.01;
end;
estimation(datafile='simdata', heteroskedastic_filter, mode_compute=0, mh_replic=0) y pi r inot;
