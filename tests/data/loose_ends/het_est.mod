var y pi r x; varexo e u; parameters rho beta kappa phi;
rho=0.8; beta=0.99; kappa=0.1; phi=1.5;
model; y = y(+1) - (r - pi(+1)) + x; pi = beta*pi(+1) + kappa*y; r = phi*pi + u; x = rho*x(-1) + e; end;
shocks; var e; stderr 0.5; var u; stderr 0.2; end;
heteroskedastic_shocks; var e; periods 3:5; scales 2; var e; periods 5; values 0.7; end;
estimated_params; rho, 0.5; stderr e, 0.5; end;
varobs y pi;
estimation(datafile='dat.csv', heteroskedastic_filter, mh_replic=0);
