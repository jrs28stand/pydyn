var x y; varexo e u; model; x=x(-1)+e; y=0.5*y(-1)+0.1*y(+1)+u+e; end;
steady; shocks; var e; stderr 0.1; var u; stderr 0.2; end;
stoch_simul(order=1,irf=2,conditional_variance_decomposition=[1 4]) x;
