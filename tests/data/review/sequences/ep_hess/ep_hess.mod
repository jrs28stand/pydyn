var y x; varexo e; parameters a r; a=0.5; r=0.8;
model; y = a*y(+1) + x + 0.3*y(+1)^2 + 0.5*x^2; x = r*x(-1) + e; end;
initval; y=0; x=0; end;
shocks; var e; stderr 0.1; end;
stoch_simul(order=2,irf=0);
extended_path(periods=3);
