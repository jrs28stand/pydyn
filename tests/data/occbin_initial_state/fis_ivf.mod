var x y xb;
varexo e;
parameters rho lim;
rho=0.9; lim=100;
model;
x = rho*x(-1) + e;
[name='c', relax='bnd']
xb = x;
[name='c', bind='bnd']
xb = lim;
y = xb;
end;
occbin_constraints;
name 'bnd'; bind x > lim; relax x < lim;
end;
steady_state_model; x=0; xb=0; y=0; end;
shocks; var e; stderr 0.5; end;
estimated_params; rho, beta_pdf, 0.9, 0.05; end;
varobs y;
filter_initial_state; x(0)=3; end;
occbin_setup(likelihood_inversion_filter,smoother_inversion_filter);
estimation(datafile=fisdat,mode_compute=4,mh_replic=0,nograph,smoother,lik_init=1) x xb y;
