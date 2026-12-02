var y c k a;
varexo e;
parameters alp bet rho del sig;

alp = 0.35;
bet = 0.99;
rho = 0.8;
del = 0.025;
sig = 1;

model;
1/c = bet*(1/c(+1))*(alp*a(+1)*k^(alp-1)+1-del);
k = a*k(-1)^alp + (1-del)*k(-1) - c;
y = a*k(-1)^alp;
log(a) = rho*log(a(-1)) + sig*e;
end;

steady_state_model;
  a = 1;
  k = ((1/bet-1+del)/alp)^(1/(alp-1));
  c = k^alp - del*k;
  y = k^alp;
end;

shocks;
var e; stderr 0.01;
end;

steady;

estimated_params;
alp, beta_pdf, 0.35, 0.03;
bet, normal_pdf, 0.99, 0.004;
rho, uniform_pdf, , , 0.3, 0.95;
del, weibull_pdf, 0.025, 0.01;
sig, inv_gamma2_pdf, 1, 0.3;
stderr e, inv_gamma_pdf, 0.01, 0.005;
end;

varobs y c;

options_.prior_mc = 120;
prior table;
options_.irf = 8;
prior simulate moments(distribution) irfs(distribution);
prior moments;
options_.order = 1;
oo_ = compute_moments_varendo('prior', options_, M_, oo_, estim_params_, {'y';'c';'k'});
