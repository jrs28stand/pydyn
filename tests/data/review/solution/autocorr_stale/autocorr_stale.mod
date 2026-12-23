var y x; varexo e;
model(linear); y=0.8*y(-1)+e; x=0.5*x(-1)+y; end;
shocks; var e; stderr 1; end;
stoch_simul(order=1,irf=0,ar=4,nograph);
stoch_simul(order=1,irf=0,ar=2,nograph);
oo_.cells=length(oo_.autocorr);
