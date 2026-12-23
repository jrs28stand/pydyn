var x g s q; varexo e u; parameters rho kap b; rho=0.6; kap=0.4; b=0.5;
model; x = x(-1) + g; g = rho*g(-1) + e; s = x + u; q = b*q(+1) + kap*(s - x(-1)); end;
initval; x=1; g=0; s=1; q=0.8; end;
shocks; var e; stderr 0.01; var u; stderr 0.01; end;
steady;
stoch_simul(order=1,irf=0);
varobs s g;
calib_smoother(datafile=data_0);
