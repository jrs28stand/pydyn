var y z w; varexo e; varexo_det tau; parameters r; r=0.5;
model; y=r*y(-1)+0.2*y(-3)+e+0.3*e(-2)+0.1*tau; z=0.4*z(-1)+diff(y)+0.1*EXPECTATION(-1)(y(+1)); w=0.3*w(+1)+0.2*w(-1)+z+0.1*y(+2); end;
initval; y=0; z=0; w=0; end;
steady;
histval; y(0)=1; y(-1)=0.5; y(-2)=0.2; z(0)=0.3; e(0)=0.1; e(-1)=0.2; w(0)=0.1; end;
shocks; var e; stderr 0.1; end;
stoch_simul(order=1,irf=0,periods=120,noprint,nomoments);
forecast(periods=5);
