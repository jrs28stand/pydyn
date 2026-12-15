// AIM (dr=aim): a solved case and the failures of AIM_first_order_solver.m
var y pi i u;
varexo e eu;
parameters beta kappa phi rho;
beta = 0.99; kappa = 0.1; phi = 1.5; rho = 0.5;
@#if CASE == 2
phi = 0.5;
@#endif
@#if CASE == 3
rho = 1.1;
@#endif
@#if CASE == 4
rho = 0.9995;
@#endif
model(linear);
pi = beta*pi(+1) + kappa*y + u;
y = y(+1) - (i - pi(+1)) + e;
i = phi*pi + 0.5*i(-1);
u = rho*u(-1) + eu;
end;
shocks; var e; stderr 0.01; var eu; stderr 0.01; end;
@#if CASE == 4
stoch_simul(dr=aim, order=1, irf=0, qz_criterium=0.999, nomoments, nocorr);
@#else
stoch_simul(dr=aim, order=1, irf=0, nomoments, nocorr);
@#endif
