// per-observation densities of the univariate diffuse filter (lik_init=3, kalman_algo=4): xo is a random walk, the first
// observation of xo and the sixth of yo are missing
var x y xo yo;
varexo e_x e_y;
parameters rho a;
rho = 0.5; a = 0.3;
model;
x = x(-1) + e_x;
y = rho*y(-1) + a*x + e_y;
xo = x;
yo = y;
end;
shocks;
var e_x; stderr 0.1;
var e_y; stderr 0.05;
end;
varobs xo yo;
estimated_params;
stderr e_x, 0.1, 0.01, 1, normal_pdf, 0.1, 0.05;
stderr e_y, 0.05, 0.01, 1, normal_pdf, 0.05, 0.05;
rho, 0.5, 0.01, 0.99, normal_pdf, 0.5, 0.2;
end;
estimation(datafile=diffdata, nobs=40, mode_compute=0, lik_init=3, kalman_algo=4, order=1, nograph, silent_optimizer);
