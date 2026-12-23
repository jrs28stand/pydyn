var y c k z; varexo e; parameters bet alp del rhz; bet=0.99; alp=0.33; del=0.05; rhz=0.8;
model; 1/c=bet/c(+1)*(alp*y(+1)/k+1-del); y=z*k(-1)^alp; k=(1-del)*k(-1)+y-c; log(z)=rhz*log(z(-1))+e; end;
initval; z=1; k=5; y=1.7; c=1.4; end;
steady; shocks; var e; stderr 0.01; end;
stoch_simul(order=1,irf=0,aim_solver) y;
forecast(periods=4) y;
