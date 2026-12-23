var pai x i; varexo u; parameters b k s; b=0.99; k=0.1; s=1;
model; pai=b*pai(+1)+k*x+u; x=x(+1)-1/s*(i-pai(+1)); end;
steady_state_model; pai=0; x=0; i=0; end;
shocks; var u; stderr 0.1; end;
planner_objective pai^2+0.3*x^2;
ramsey_model(planner_discount=0.99);
steady;
stoch_simul(order=1,irf=0,noprint);
