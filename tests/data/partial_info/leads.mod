var c k a y; varexo e n; parameters ro; ro=0.9;model(linear); c = 0.4*c(+2)+0.3*a(-2)+0.1*e(-1)+0.2*k(-1); k=0.5*k(-1)+a-0.1*c+n;y=c+EXPECTATION(-1)(a(+1));a=ro*a(-1)+e; end;
shocks; var e; stderr 1; var n; stderr 1; end; varobs y;
stoch_simul(order=1,partial_information,irf=8,contemporaneous_correlation,nograph) ;
