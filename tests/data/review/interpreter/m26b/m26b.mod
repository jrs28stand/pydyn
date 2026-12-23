var y z; varexo e; parameters a b; a=0.5; b=0.8;
model;
y = a(-1)*y(-1) + b*z + e;
z = 0.4*z(-1) + b(+1)*e;
end;
shocks; var e; periods 1; values 1; end;
perfect_foresight_setup(periods=10);
perfect_foresight_solver;
