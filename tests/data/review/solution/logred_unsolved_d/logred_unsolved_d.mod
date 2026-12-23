var x y; varexo e;
model(linear); x+y=0.5*x(-1)+e; x+y=-0.5*y(+1); end;
shocks; var e; stderr 1; end;
stoch_simul(order=1, dr=logarithmic_reduction, irf=3, nograph);
