var y x; varexo e; parameters a r; a=0.5; r=0.8;
model; y = a*y(+1) + x + 0.1*y(+1)^2; x = r*x(-1) + e; end;
shocks; var e; stderr 0.1; end;
stoch_simul(order=2, pruning, irf=0);
