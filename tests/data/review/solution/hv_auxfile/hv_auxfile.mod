var y z; varexo e; parameters r; r=0.5;
model; y=r*y(-1)+0.2*y(-3)+e+0.3*e(-2); z=0.4*z(-1)+diff(y)+0.1*z(+1); end;
initval; y=0; z=0; end;
steady;
hh=dseries(reshape(0.1*sin(1:30),10,3),'1Y',{'y','z','e'});
histval_file(series=hh,last_obs=6);
shocks; var e; stderr 0.1; end;
stoch_simul(order=1,irf=0,periods=120,noprint,nomoments);
forecast(periods=5);
