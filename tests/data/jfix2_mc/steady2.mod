var x y; varexo e;
model;
x = 1 + 0.5*x(-1) + e;
y = log(x);
end;
initval; x=0; y=0; end;
options_.solve_randomize_initial_guess=false;
steady(solve_algo=2);

