var y k c a; varexo e u; parameters al be de rho; al=0.36; be=0.99; de=0.025; rho=0.9;
model; 1/c = be*1/c(+1)*(al*exp(a(+1))*k^(al-1)+1-de); y=exp(a)*k(-1)^al; c+k=y+(1-de)*k(-1)+0.1*u; a=rho*a(-1)+e; end;
steady_state_model; a=0; k=((1/be-1+de)/al)^(1/(al-1)); y=k^al; c=y-de*k; end;
shocks; var e; stderr 0.05; var u; stderr 0.3; skew e = -0.9; skew u = 0.7; end;
stoch_simul(order=2,periods=300,irf=5,nograph,replic=20);
