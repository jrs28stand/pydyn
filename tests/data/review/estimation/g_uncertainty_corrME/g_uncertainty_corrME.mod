var y pi x; varexo e u; parameters a b; a=0.7; b=0.4;
model(linear); y=a*y(-1)+e; pi=b*pi(-1)+0.3*y+u; x=y+pi; end;
shocks; var e; stderr 0.3; var u; stderr 0.2; var y; stderr 0.1; var pi; stderr 0.1; corr y,pi=0.3; end;
varobs y pi;
calib_smoother(datafile='ds.csv',kalman_algo=2,smoothed_state_uncertainty);
