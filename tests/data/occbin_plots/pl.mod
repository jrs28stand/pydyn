var y pi r u inot; varexo e_u e_r; parameters bet kap sig phi rho rlb;
bet=0.99; kap=0.1; sig=1; phi=1.5; rho=0.7; rlb=-0.01;
model;
y = y(+1) - sig*(r - pi(+1));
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
shocks; var e_u; stderr 0.01; var e_r; stderr 0.005; end;
varobs y pi;
occbin_setup(smoother_periods=100);
calib_smoother(datafile='simdata') y pi r inot;
occbin.plot_regimes(oo_.occbin.smoother.regime_history, M_, options_);
options_.occbin.irf.exo_names=M_.exo_names;
options_.occbin.irf.t0=0;
options_.irf=20;
irfs = occbin.irf(M_,oo_,options_);
options_.occbin.plot_irf.ncols=2;
options_.occbin.plot_irf.nrows=2;
occbin.plot_irfs(M_,irfs,options_,{'y';'pi';'r'});
