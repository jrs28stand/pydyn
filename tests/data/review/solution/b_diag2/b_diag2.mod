var x p r; varexo e u; parameters beta kappa sigma phi rr;
beta=0.99; kappa=0.1; sigma=1; phi=1.5; rr=0.5;
model; x=x(+1)-sigma*(r-p(+1))+e; p=beta*p(+1)+kappa*x+u; r=rr*r(-1)+(1-rr)*phi*p; end;
initval; x=0; p=0; r=0; end;
shocks; var e; stderr 0.1; var u; stderr 0.2; end;
steady;
M_.Sigma_e(1,2)=0.012; M_.Sigma_e(2,1)=0.012;
stoch_simul(order=1,irf=0,noprint,conditional_variance_decomposition=[1 4]); oo_.k1=M_.sigma_e_is_diagonal;
