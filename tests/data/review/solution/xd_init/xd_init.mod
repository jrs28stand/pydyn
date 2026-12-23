var y c k a; varexo x; varexo_det tau; parameters g alpha beta delta rho sig;
alpha=0.33; beta=0.99; delta=0.025; rho=0.9; sig=2; g=0.2;
model; c^(-sig)=beta*c(+1)^(-sig)*((1-tau)*alpha*exp(a(+1))*x*k^(alpha-1)+1-delta);
 y=exp(a)*x*k(-1)^alpha; k=y-c+(1-delta)*k(-1); a=rho*a(-1)+0.1*g-0.02; end;
initval; x=1; tau=0.1; k=25; c=2; y=3; a=0; end;
steady;
shocks; var x; stderr 0.01; var tau; periods 1:2; values 0.2; end;
stoch_simul(order=2,irf=0,noprint);
forecast(periods=4);
