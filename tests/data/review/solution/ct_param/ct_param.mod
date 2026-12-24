var y; varexo e; parameters r t q;
r=0.5; q=0.8; t=0.4;
change_type(var) t;
model; y=r*y(-1)+q*t(-1)+e; t=0.3*t(-1)+0.7; end;
initval; y=2; t=1; end;
steady;
shocks; var e; stderr 0.1; end;
stoch_simul(order=1,irf=4,nograph,noprint);
