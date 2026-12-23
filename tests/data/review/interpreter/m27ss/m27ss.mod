var x; varexo e; parameters rho; rho=0.5;
model(linear); x=rho*x(-1)+e; end;
shocks; var e; stderr 1; end;
steady;
stoch_simul(order=1, irf=0, noprint, nograph);
