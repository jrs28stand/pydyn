var x s y z xb;
varexo e v u;
parameters rho lim;
rho=0.9; lim=LIM;
model;
x = RHO*x(-1) + 0.3*s(-1) + e;
s = 0.6*s(-1) + v;
[name='c', relax='bnd']
xb = x;
[name='c', bind='bnd']
xb = lim;
y = xb + u;
z = s;
end;
occbin_constraints;
name 'bnd'; bind x > lim; relax x < lim;
end;
steady_state_model; x=0; s=0; xb=0; y=0; z=0; end;
shocks; var e; stderr 0.5; var v; stderr 0.3; var u; stderr 0.3; var z; stderr 0.2; var y; stderr 0.25; end;
estimated_params; EST end;
varobs y z;
BLOCK
occbin_setup;
