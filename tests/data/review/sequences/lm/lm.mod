var c k; varexo x; parameters alph delta bet; alph=0.36; delta=0.1; bet=0.96;
model; c+k = x*k(-1)^alph+(1-delta)*k(-1); 1/c = bet/c(+1)*(alph*x(+1)*k^(alph-1)+1-delta); end;
initval; x=1; k=3; c=1; end; steady;
shocks; var x; periods 1:3; values 1.1; end;
perfect_foresight_setup(periods=20);
perfect_foresight_solver(lmmcp);
