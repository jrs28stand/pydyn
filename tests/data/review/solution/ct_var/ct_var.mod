var y; varexo e; parameters r t; r=0.5; t=0.4;
change_type(var) t;
model; y=r*y(-1)+t+e; t=0.3*t(-1)+0.7; end; initval; y=2; t=1; end;
steady;
shocks; var e; stderr 0.1; end;
stoch_simul(order=1,irf=0,noprint);
