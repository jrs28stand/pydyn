// Higher-order pass: Ramsey policy in a growth model with two shocks and two instruments, welfare at orders 3 and 4
// (k_order_welfare, k_order_mean), Dynare 7.2 / Octave 8.4 reference.
var k z c U h;
varexo e eh;
parameters beta gamma alpha delta rho s rhoh sh;
beta = 0.987; gamma = 1; delta = 0.012; alpha = 0.4; rho = 0.95; s = 0.07; rhoh = 0.8; sh = 0.02;

model;
k = exp(z)*k(-1)^(alpha) - c + (1-delta)*k(-1) - h;
z = rho*z(-1) + s*e;
h = (1-rhoh)*0.01 + rhoh*h(-1) + sh*eh;
U = ln(c);
end;

steady_state_model;
z = 0;
h = 0.01;
U = ln(c);
end;

planner_objective ln(c) - 0.5*h^2;
ramsey_model(instruments=(k,c), planner_discount=beta);

initval;
k = ((1/beta-(1-delta))/alpha)^(1/(alpha-1));
c = k^alpha-delta*k - 0.01;
h = 0.01;
end;
steady;

shocks;
var e; stderr 1;
var eh; stderr 0.5;
end;

set_dynare_seed(11);
stoch_simul(order=3, irf=0, nograph, nofunctions, noprint);
evaluate_planner_objective(periods=3000, drop=300);
w3_unc = oo_.planner_objective_value.unconditional;
w3_c0 = oo_.planner_objective_value.conditional.zero_initial_multiplier;
w3_css = oo_.planner_objective_value.conditional.steady_initial_multiplier;
W3 = k_order_welfare(oo_.dr, M_, options_);
w3_W2 = W3.W_2; w3_W3 = W3.W_3;

histval;
k(0) = 40;
end;
stoch_simul(order=4, irf=0, nograph, nofunctions, noprint);
evaluate_planner_objective(periods=2000, drop=100);
w4_unc = oo_.planner_objective_value.unconditional;
w4_c0 = oo_.planner_objective_value.conditional.zero_initial_multiplier;
w4_css = oo_.planner_objective_value.conditional.steady_initial_multiplier;
W4 = k_order_welfare(oo_.dr, M_, options_);
w4_W4 = W4.W_4; w4_W0 = W4.W_0;
save('res.mat', 'w3_unc', 'w3_c0', 'w3_css', 'w3_W2', 'w3_W3', 'w4_unc', 'w4_c0', 'w4_css', 'w4_W4', 'w4_W0');
