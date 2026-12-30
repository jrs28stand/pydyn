var x q w z xb y;
varexo e v u;
parameters rho;
rho=0.9;
model;
q = v + 0.5*e;
x = rho*x(-1) + e + 0.5*q(-1);
w = q(-1) + 0.2*x(-1) + 0.3*e;
MARK_XB
y = xb + u;
z = 0.5*x + q;
end;
MARK_CON
steady_state_model; x=0; q=0; w=0; z=0; xb=0; y=0; end;
shocks; var e; stderr 0.5; var v; stderr 0.3; var u; stderr 0.3; var z; stderr 0.2; var y; stderr 0.25; MARK_COV end;
estimated_params; rho, beta_pdf, 0.9, 0.05; end;
varobs y z;
