var x; varexo e; parameters rho; rho=0.5;
model(linear); x=rho*x(-1)+e; end;
shocks; var e; stderr 1; end;
stoch_simul(order=1, irf=5, noprint, nograph);
figure; h = plot(1:3); legend(h,'a');
oo_.done = 1;
