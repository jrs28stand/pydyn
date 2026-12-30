var y; varexo_det d; varexo e; parameters r; r=0.5;
model; log(y)=r*log(y(-1))+0.3*log(y(+1))+e+d; end;
initval; y=1; end;
shocks; var e; stderr 0.1; var d; periods 1:2; values 0.1; end;
stoch_simul(order=1,irf=0,loglinear);
forecast(periods=4,nograph);
