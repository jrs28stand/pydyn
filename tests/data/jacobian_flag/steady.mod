var y c z;
model;
exp(y) = 3 + 0.1*c;
c = 0.5*y^3 + 0.2*c(-1);
z = 0.5*z(-1) + sqrt(c+y);
end;
options_.jacobian_flag = false;
options_.solve_tolf = 1e-3;
initval; y=3; c=1; z=1; end;
