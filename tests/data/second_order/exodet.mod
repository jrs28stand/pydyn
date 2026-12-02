// a small model with a varexo_det variable and deterministic shocks on it (stochastic_solvers.m: ghud, ghxud, ghuud, ghudud)
var c k a;
varexo e;
varexo_det x;
parameters beta alpha delta rho gam;
beta = 0.99; alpha = 0.33; delta = 0.025; rho = 0.9; gam = 0.05;

model;
c^(-2) = beta*c(+1)^(-2)*(alpha*exp(a(+1))*k^(alpha-1)+1-delta);
k = exp(a)*k(-1)^alpha + (1-delta)*k(-1) - c + gam*x;
a = rho*a(-1) + e;
end;

initval;
a = 0; k = 30; c = 2.5; e = 0; x = 0;
end;
steady;

shocks;
var e; stderr 0.01;
var x; periods 1 2 4; values 0.1 0.2 0.1;
end;

stoch_simul(order=2,irf=0,nomoments,noprint,nograph@@OPTS@@);
