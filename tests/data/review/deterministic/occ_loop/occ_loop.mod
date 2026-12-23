var c r y k;
varexo e u;
parameters rho rlb sig;
rho=0.8; rlb=-0.04; sig=1;
model;
c = c(+1) - (r - 0.1*c) + u;
[name='pol',bind='ZLB'] r = rlb;
[name='pol',relax='ZLB'] r = 1.5*c + 0.2*y;
y = rho*y(-1) + e;
k = 0.9*k(-1) + c;
end;
occbin_constraints;
name 'ZLB'; bind r < rlb - 1e-9; relax 1.5*c+0.2*y > rlb;
end;
initval; c=0; r=0; y=0; k=0; end;
steady;
shocks; var e; stderr 0.05; var u; stderr 0.02; end;
shocks(surprise);
var u; periods 1,3; values -0.2,-0.1;
end;
occbin_setup(simul_periods=20);
b=[-0.02 -0.04 -0.06];
for i=1:3
  set_param_value('rlb',b(i));
  [oo_.dr,oo_.occbin.simul]=occbin.solver(M_,options_,oo_.dr,oo_.steady_state,oo_.exo_steady_state,oo_.exo_det_steady_state);
  oo_.path(:,i)=oo_.occbin.simul.piecewise(:,2);
end
[M_, options_] = occbin.setup(M_, options_, struct('simul',struct('periods',7)));
occbin_solver;
