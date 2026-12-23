var tau x z; varexo e u; parameters r c; r=0.5; c=0.3;
model(linear); tau=tau(-1)+e; x=r*x(-1)+c+u; z=x+tau; end;
initval; tau=0; x=0.1; z=0.1; end;
steady(nocheck);
shocks; var e; stderr 0.1; var u; stderr 0.1; end;
stoch_simul(order=1,irf=5,nograph);
