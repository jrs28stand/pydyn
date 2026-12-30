// Three equations, a lower bound and a very persistent slump: with a demand shock of -0.22 the bound is in force for 82 quarters, the backward
// recursion of the pegged rate explodes, and OccBin accepts a path on which x is -3e9.  SCALE: units of z.  EXTRA: more variables.
@#ifndef EXTRA
  @#define EXTRA = 0
@#endif
@#ifndef SCALE
  @#define SCALE = 1
@#endif
var x p r rnot g z
@#for i in 1:EXTRA
  w@{i}
@#endfor
;
varexo eg er;
parameters sig kap rho phi rhog flr lift scale;
sig = 1; kap = 0.1; rho = 0.5; phi = 1.5; rhog = 0.99; flr = -0.25; lift = -0.2; scale = @{SCALE};
model;
x = x(+1) - sig*(r - p(+1)) + g;
p = 0.99*p(+1) + kap*x;
rnot = rho*r(-1) + (1-rho)*(phi*p + 0.5*x) + er;
[name='rate', relax='zlb']
r = rnot;
[name='rate', bind='zlb']
r = flr;
g = rhog*g(-1) + eg;
z = 0.9*z(-1) + scale*x;
@#for i in 1:EXTRA
w@{i} = 0.@{i}*w@{i}(-1) + x - r;
@#endfor
end;
occbin_constraints;
name 'zlb'; bind rnot < flr; relax rnot > lift;
end;
steady_state_model;
x = 0; p = 0; r = 0; rnot = 0; g = 0; z = 0;
@#for i in 1:EXTRA
w@{i} = 0;
@#endfor
end;
shocks;
var eg; stderr 0.1;
var er; stderr 0.05;
end;
estimated_params;
rho, beta_pdf, 0.5, 0.05;
lift, normal_pdf, -0.2, 0.5;
end;
varobs x r;
occbin_setup;
