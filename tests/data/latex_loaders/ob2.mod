var x i e v0 v1 v2 v3 v4 v5 v6;
varexo eps;
parameters rho phi ibar;
rho = 0.8; phi = 1.5; ibar = -0.02;
model;
[name='taylor', relax='zlb']
i = phi*x;
[name='taylor', bind='zlb']
i = ibar;
x = 0.5*x(+1) - 0.2*(i - 0) + e;
e = rho*e(-1) + eps;
v0 = 0.5*v0(-1) + 0.00*e;
v1 = 0.5*v1(-1) + 0.01*e;
v2 = 0.5*v2(-1) + 0.02*e;
v3 = 0.5*v3(-1) + 0.03*e;
v4 = 0.5*v4(-1) + 0.04*e;
v5 = 0.5*v5(-1) + 0.05*e;
v6 = 0.5*v6(-1) + 0.06*e;
end;
occbin_constraints;
name 'zlb'; bind i <= ibar; relax i > ibar;
end;
shocks; var eps; stderr 0.01; end;
shocks(surprise); var eps; periods 1; values -0.03; end;
steady;
options_.TeX = 1;
occbin_setup;
occbin_solver;
occbin_graph x i e v0 v1 v2 v3 v4 v5 v6 eps;
