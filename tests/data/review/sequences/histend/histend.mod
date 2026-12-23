var y x; varexo e; parameters a r; a=0.5; r=0.8;
model; y = a*y(+1)/(1+0.1*y(+1)^2) + x; x = r*x(-1) + e; end;
initval; y=0; x=0; end;
shocks; var e; stderr 0.1; end;
stoch_simul(order=1,irf=0);
endval; y=0; x=0; end;
histval; x(0)=0.1; end;
forecast(periods=4);
