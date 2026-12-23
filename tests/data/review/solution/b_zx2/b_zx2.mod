var y c k a; varexo e xx; parameters alpha beta delta rho sig;
alpha=0.33; beta=0.99; delta=0.025; rho=0.9; sig=2;
model;
 c^(-sig)=beta*c(+1)^(-sig)*(alpha*(1.2+xx(+1))*exp(a(+1))*k^(alpha-1)+1-delta);
 y=(1.2+xx)*exp(a)*k(-1)^alpha; k=y-c+(1-delta)*k(-1); a=rho*a(-1)+e;
end;
initval; xx=0; y=4; c=3; k=40; a=0; end;
steady;
shocks; var e; stderr 0.01; var xx; stderr 0.02; end;

stoch_simul(order=2,irf=0,noprint) y c; oo_.k2=oo_.dr;
stoch_simul(order=2,k_order_solver,irf=0,noprint) y c; oo_.k3=oo_.dr;
stoch_simul(order=3,irf=0,noprint,periods=150) y c;
