var x y; varexo e; model; x+0.1*x^2=e; y=x^2+exp(e); end;
initval; x=0; y=1; end;
steady;
shocks; var e; stderr 0.3; end;
stoch_simul(order=3,irf=0);
