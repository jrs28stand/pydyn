var y pi r; varexo e u v;
parameters rho kappa phi;
rho=0.7; kappa=0.2; phi=1.5;
model(linear);
y = rho*y(-1) - (r - pi(+1)) + e;
pi = 0.9*pi(+1) + kappa*y + u;
[name='rule', relax='zlb']
r = phi*pi + v;
[name='rule', bind='zlb']
r = -0.1;
end;
shocks; var e; stderr 0.5; var u; stderr 0.3; var v; stderr 0.2; end;
varobs y pi r;
occbin_constraints; name 'zlb'; bind r < -0.1; relax r > -0.1; end;
steady;
shocks(surprise); var e; periods 2:4; values -1; end;
occbin_setup;
occbin_solver(simul_periods=12);
occbin_write_regimes;
occbin_write_regimes(filename='sub', periods=[5 6 7]);

