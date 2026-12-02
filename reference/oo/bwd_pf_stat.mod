// perfect_foresight_solver of a static model with solve_algo 14 and 12 (sim1_purely_static.m with the block decomposition),
// with a nonlinear simultaneous block (a, b) behind recursive equations; 30 periods
var x1, t1, s1, a, b, c;
varexo e_x1, e_t1, e_s1, e_a;
model;
x1 = e_x1;
t1 = x1 + s1 + e_t1;
s1 = 3*t1 + e_s1;
a = 0.5*exp(b/10) + e_a + 1;
b = 2*log(a) + 0.1*x1;
log(c) = 0.2*a + 0.1*b;
end;
shocks;
var e_x1; periods 1, 2, 3; values 0.1, 0.2, 0.3;
var e_t1; periods 2; values 0.05;
var e_s1; periods 3; values 0.1;
var e_a; periods 4, 5, 6; values 0.1, 0.3, 0.2;
end;
perfect_foresight_setup(periods = 30);
perfect_foresight_solver(solve_algo = 14);
endo14 = oo_.endo_simul;
perfect_foresight_solver(solve_algo = 12);
endo12 = oo_.endo_simul;
