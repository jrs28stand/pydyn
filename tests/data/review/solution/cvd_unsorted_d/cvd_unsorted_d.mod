var a b; varexo e u; parameters r; r=0.8;
model; a=r*a(-1)+e; b=0.5*b(-1)+0.3*a+u; end;
steady_state_model; a=0; b=0; end;
shocks; var e; stderr 1; var u; stderr 1; var a; stderr 0.5; end;
varobs a;
stoch_simul(order=1,irf=0,nograph,noprint,conditional_variance_decomposition=[8,1,4]);
