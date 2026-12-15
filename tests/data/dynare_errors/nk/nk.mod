var y pi i;
varexo e u;
parameters beta kappa phi;
beta = 0.99; kappa = 0.1; phi = 1.5;
model(linear);
pi = beta*pi(+1) + kappa*y + u;
y = y(+1) - (i - pi(+1)) + e;
i = phi*pi;
end;
shocks; var e; stderr 0.01; var u; stderr 0.01; end;
varobs y pi;
estimated_params;
phi, @{PHI0}, normal_pdf, 1.5, 0.25;
kappa, 0.1, normal_pdf, 0.1, 0.05;
end;
@#ifdef NP
stoch_simul(order=1, irf=0, nomoments, noprint);
@#endif
estimation(datafile=nkdat, mode_compute=4, mh_replic=0, nograph);
