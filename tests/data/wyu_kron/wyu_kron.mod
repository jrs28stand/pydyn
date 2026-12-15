// Planner objective at order 2 with three predetermined variables (k, a, b) and two correlated shocks (e1, e2): the cross term Wyu of
// evaluate_planner_objective.m mixes the u(x)y and y(x)u layouts (Dynare bug planner-objective-order2-wyu-kron).
var c k a b;
varexo e1 e2;
parameters alpha beta delta rho1 rho2 gam phi;
alpha = 0.36; beta = 0.96; delta = 0.1; rho1 = 0.8; rho2 = 0.6; gam = 2; phi = 0.05;

model;
c + k = exp(a+b)*k(-1)^alpha + (1-delta)*k(-1) - phi*k(-1)^2;
c^(-gam) = beta*c(+1)^(-gam)*(alpha*exp(a(+1)+b(+1))*k^(alpha-1) + 1 - delta - 2*phi*k);
a = rho1*a(-1) + e1;
b = rho2*b(-1) + e2;
end;

initval;
k = 3; c = 1; a = 0; b = 0;
end;
steady;

shocks;
var e1; stderr 0.02;
var e2; stderr 0.03;
var e1, e2 = 0.0002;
end;

histval;
k(0) = 3.2;
a(0) = 0.05;
b(0) = -0.04;
end;

planner_objective c^(1-gam)/(1-gam);

osr_params phi;
osr(opt_algo=4, planner_discount=beta, order=2, nograph, noprint) c;
oo_.exo_simul = [0.03 -0.02];
evaluate_planner_objective;
