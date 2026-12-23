var y mu; varexo e u; model; y=mu+0.5*y(-1)+e; mu=0.9*mu(-1)+u; end; initval; y=0; mu=0; end;
steady;
shocks; var e; stderr 0.1; var u; stderr 0.1; end;
stoch_simul(order=1,irf=0,noprint,dr=cycle_reduction); oo_.k1=oo_.dr;
stoch_simul(order=1,irf=0,noprint,dr=logarithmic_reduction);
