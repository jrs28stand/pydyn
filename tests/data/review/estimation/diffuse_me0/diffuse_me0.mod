var tau z yo xo; varexo et ez; parameters rhoz lam; rhoz=0.6; lam=0.5;
model(linear); tau=tau(-1)+et; z=rhoz*z(-1)+ez; yo=tau; xo=lam*tau+z; end;
shocks; var et; stderr 0.3; var ez; stderr 0.2; var yo; stderr 0.2; var xo; stderr 0.1; corr yo,xo=0.3; end;
varobs yo xo;
estimated_params; rhoz, 0.6, normal_pdf, 0.6, 0.1; lam, 0.5, normal_pdf, 0.5, 0.1; end;
estimation(datafile=urdat,diffuse_filter,kalman_algo=0,mode_compute=4,mh_replic=0,nograph) yo xo;
