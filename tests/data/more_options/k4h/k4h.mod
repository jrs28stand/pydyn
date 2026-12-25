var y x; varexo e u; parameters rho; rho=0.5;
model(linear); y = y(-1) + e; x = rho*x(-1) + 0.5*y - 0.5*y(-1) + u; end;
shocks; var e; stderr 0.1; var u; stderr 0.1; var y; stderr 0.05; var x; stderr 0.05; corr y, x = 0.4; end;
heteroskedastic_shocks; var e; periods 5:10; scales 3; end;
varobs y x;
calib_smoother(datafile=d, diffuse_filter, kalman_algo=4, heteroskedastic_filter) y x;
