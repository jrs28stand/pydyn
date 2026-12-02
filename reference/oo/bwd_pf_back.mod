// perfect_foresight_solver of a purely backward model with solve_algo 14 and 12 (sim1_purely_backward.m with the time-recursive
// block decomposition: recursive equations evaluated, the simultaneous block (t, s) solved); the model of Dynare's
// tests/solve_algo_12_14 with n = 2 repetitions, 30 periods
var x1, y1, z1, t1, s1, x2, y2, z2, t2, s2;
varexo e_x1, e_y1, e_z1, e_t1, e_s1, e_x2, e_y2, e_z2, e_t2, e_s2;
model;
x1 = 0.1*x1(-1) + 0.2*log(y1(-1)) + 0.3*diff(log(z1(-1))) + e_x1;
log(y1) = 0.4*x1(-1) + 0.5*log(y1(-1)) + 0.6*diff(log(z1(-1))) + e_y1;
diff(log(z1)) = -0.8*(log(z1(-1)) - log(0.5)) + 0.1*x1(-1) + 0.2*log(y1(-1)) - 0.3*diff(log(z1(-1))) + e_z1;
t1 = x1 + 2*log(y1) + 3*diff(log(z1)) + s1 + e_t1;
s1 = 4*x1(-1) + 3*t1 + e_s1;
x2 = 0.1*x2(-1) + 0.2*log(y2(-1)) + 0.3*diff(log(z2(-1))) + e_x2;
log(y2) = 0.4*x2(-1) + 0.5*log(y2(-1)) + 0.6*diff(log(z2(-1))) + e_y2;
diff(log(z2)) = -0.8*(log(z2(-1)) - log(0.5)) + 0.1*x2(-1) + 0.2*log(y2(-1)) - 0.3*diff(log(z2(-1))) + e_z2;
t2 = x2 + 2*log(y2) + 3*diff(log(z2)) + s2 + e_t2;
s2 = 4*x2(-1) + 3*t2 + e_s2;
end;
initval;
y1 = 1; z1 = 0.5; y2 = 1; z2 = 0.5;
end;
shocks;
var e_x1; periods 1; values 0.05;
var e_y1; periods 2; values 0.1;
var e_z1; periods 3; values 0.15;
var e_t1; periods 4; values 0.2;
var e_s1; periods 5; values 0.25;
var e_x2; periods 2; values 0.05;
var e_y2; periods 3; values 0.1;
var e_z2; periods 4; values 0.15;
var e_t2; periods 5; values 0.2;
var e_s2; periods 6; values 0.25;
end;
perfect_foresight_setup(periods = 30);
perfect_foresight_solver(solve_algo = 14);
endo14 = oo_.endo_simul;
perfect_foresight_solver(solve_algo = 12);
endo12 = oo_.endo_simul;
