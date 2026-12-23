var tau z yo xo; varexo et ez; parameters rhoz lam; rhoz=0.6; lam=0.5;
model(linear); tau=tau(-1)+et; z=rhoz*z(-1)+ez; yo=tau; xo=lam*tau+z; end;
shocks; var et; stderr 0.3; var ez; stderr 0.2; var yo; stderr 0.2; var xo; stderr 0.1; corr yo,xo=0.3; end;
varobs yo xo;
stoch_simul(order=1,irf=0,nograph,periods=0);
oo_.e1=oo_.dr.eigval;
calib_smoother(datafile=urdat,diffuse_filter);
oo_.e2=oo_.dr.eigval;
