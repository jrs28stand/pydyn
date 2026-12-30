var g x y xb s w q;
varexo e u es;
parameters rho lim;
rho=0.9; lim=2;
model;
x = rho*x(-1) + e;
s = es;
[name='c', relax='bnd']
xb = x;
[name='c', bind='bnd']
xb = lim;
[name='d', relax='bnd']
w = 0.7*s(-1)+0.2*e;
[name='d', bind='bnd']
w = 0.4+0.5*s(-1)+0.2*e;
q = x+w(+1); g=g(-1)+0.1*es;
y = xb + g + u+0.5*s;
end;
occbin_constraints;
name 'bnd'; bind x > lim; relax x < lim;
end;
steady_state_model; g=0; x=0; xb=0; y=0; s=0; w=0; q=0; end;
shocks; var e; stderr 0.5; var es; stderr 0.8; var u; stderr 0.4; end;
estimated_params; rho, beta_pdf, 0.9, 0.05; end;
varobs y;
occbin_setup;
options_.occbin.smoother.plot=false; options_.plot_priors=0; options_.nograph=true;
calib_smoother(datafile=fisdat,diffuse_filter,smoother_redux,filter_step_ahead=[1,2]) x xb y s w q;
