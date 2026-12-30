var y pi r a u yobs piobs robs;
varexo ea ${\varepsilon_a}$ eu er;
parameters beta ${\beta}$ kappa ${\kappa}$ phipi phiy rhoa rhou rhor sig pibar rbar;

beta = 0.99; kappa = 0.1; phipi = 1.5; phiy = 0.25; rhoa = 0.8; rhou = 0.5; rhor = 0.7;
sig = 1.5; pibar = 0.5; rbar = 0;

model;
y = y(+1) - (1/sig)*(r - pi(+1)) + a;
pi = beta*pi(+1) + kappa*y + u;
r = rhor*r(-1) + (1-rhor)*(phipi*pi + phiy*y) + er;
a = rhoa*a(-1) + ea;
u = rhou*u(-1) + eu;
yobs = y;
piobs = pibar + pi;
robs = rbar + pibar + r;
end;

steady_state_model;
// rbar is a parameter that depends on the estimated parameter beta
rbar = 100*(1/beta - 1);
y = 0; pi = 0; r = 0; a = 0; u = 0;
yobs = 0;
piobs = pibar;
robs = rbar + pibar;
end;

shocks;
var ea; stderr 0.5;
var eu; stderr 0.3;
var er; stderr 0.2;
corr ea, eu = 0.1;
var yobs; stderr 0.1;
end;

estimated_params;
stderr ea, 0.5, 0.01, 2;
stderr er, 0.2, 0.01, 2;
kappa, 0.1, 0.01, 0.5;
phipi, 1.6, 0.2, 4;
rhoa, 0.7, 0, 0.99;
end;

varobs yobs piobs robs;


sensitivity(nodisplay,Nsam=60,prior_range=0,datafile=gnk_data,nobs=50,rmse=1);
