var y c; varexo_det d; varexo e; parameters r; r=0.5;
model; log(y/2)=r*log(y(-1)/2)+0.3*log(y(+1)/2)+e+d; c=0.5*y+0.1*c(-1)+0.2*d; end;
initval; y=2; c=1.2; d=0; end;
shocks; var e; stderr 0.1; var d; periods 1:3; values 0.1; end;
stoch_simul(order=1,irf=0,loglinear) y c;
forecast(periods=4,nograph);
