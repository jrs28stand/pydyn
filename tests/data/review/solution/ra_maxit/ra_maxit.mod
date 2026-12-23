var c k x; varexo e; parameters aa alph delt bet tt; alph=.5; delt=.02; bet=.05; aa=.5; tt=2;
model; c+k=aa*x*k(-1)^alph+(1-delt)*k(-1); x=0.9*x(-1)+0.1+e; end;
initval; k=3; end;
steady_state_model; x=1; c=aa*x*k^alph-delt*k; end;
shocks; var e; stderr 0.02; end;
planner_objective ln(c);
ramsey_model(planner_discount=0.95,instruments=(k));
options_.ramsey.maxit=2;
steady;
