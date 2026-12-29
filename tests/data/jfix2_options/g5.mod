var y pi r u inot; varexo e_u e_r e_v; parameters bet kap sig phi rho rlb;
bet=0.99; kap=0.1; sig=1; phi=1.5; rho=0.7; rlb=-0.01;
model;
y = y(+1) - sig*(r - pi(+1)) + e_v;
pi = bet*pi(+1) + kap*y + u;
inot = phi*pi + 0.5*inot(-1) + e_r;
u = rho*u(-1) + e_u;
[name='taylor', relax='zlb']
r = inot;
[name='taylor', bind='zlb']
r = rlb;
end;
occbin_constraints;
name 'zlb'; bind inot<rlb; relax inot>rlb;
end;
steady_state_model; y=0; pi=0; r=0; u=0; inot=0; end;
shocks; var e_u; stderr 0.01; var e_r; stderr 0.005; var e_v; stderr 0.003; end;
varobs y pi;
occbin_setup;
options_.occbin.smoother.plot=false;
bi=false(150,1); bi([2 3 5 8 9 12])=true;
h=struct('regime',{},'regimestart',{}); for t=1:150, if mod(t,3)==0, h(t).regime=[1 0]; h(t).regimestart=[1 2+mod(t,4)]; elseif t==4, h(t).regime=[0 1 0]; h(t).regimestart=[1 2 4]; else, h(t).regime=0; h(t).regimestart=1; end; end
options_.occbin.likelihood.first_period_occbin_update=12; options_.occbin.smoother.first_period_occbin_update=12;
options_.occbin.likelihood.init_binding_indicator=bi; options_.occbin.smoother.init_binding_indicator=bi;
options_.occbin.likelihood.init_regime_history=h; options_.occbin.smoother.init_regime_history=h;
estimated_params;
stderr e_u, 0.01;
end;
estimation(datafile='simdata', mode_compute=0, mh_replic=0, smoother, nograph) y pi r inot;
