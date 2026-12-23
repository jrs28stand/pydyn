var x p r; varexo e u; parameters beta kappa sigma phi rr;
beta=0.99; kappa=0.1; sigma=1; phi=1.5; rr=0.5;
model; x=x(+1)-sigma*(r-p(+1))+e; p=beta*p(+1)+kappa*x+u; r=rr*r(-1)+(1-rr)*phi*p; end;
initval; x=0; p=0; r=0; end;
shocks; var e; stderr 0.1; var u; stderr 0.2; corr e,u=0.5; end;
steady;
shocks; var e; stderr 0; end;
stoch_simul(order=1,irf=0);
