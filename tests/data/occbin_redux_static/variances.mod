var x y xb s w q;
varexo e u es;
parameters rho lim;
rho=0.9; lim=1.5;
model;
x = rho*x(-1) + e + 0.3*s(-1);
s = es;
[name='c', relax='bnd']
xb = x;
[name='c', bind='bnd']
xb = lim;
[name='d', relax='bnd']
w = 0.7*s(-1)+0.2*e;
[name='d', bind='bnd']
w = 0.4+0.5*s(-1)+0.2*e;
q = x+w(+1);
y = xb + u+0.1*w;
end;
occbin_constraints;
name 'bnd'; bind x > lim; relax x < lim;
end;
steady_state_model; x=0; xb=0; y=0; s=0; w=0; q=0; end;
shocks; var e; stderr 0.5; var es; stderr 0.8; var u; stderr 0.4; end;
heteroskedastic_shocks; var e; periods 1:3; values 0.9; var u; periods 5; scales 2; end;
estimated_params; rho, beta_pdf, 0.9, 0.05; end;
varobs y;
occbin_setup;
options_.occbin.smoother.plot=false;
estimation(datafile=fisdat,mode_compute=0,mh_replic=0,nograph,smoother,smoother_redux,lik_init=1,heteroskedastic_filter,filter_step_ahead=[1,2]) x xb y s w q;
