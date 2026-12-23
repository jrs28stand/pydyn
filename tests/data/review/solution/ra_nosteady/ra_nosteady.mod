var c k x; varexo e; parameters aa alph delt bet; alph=.5; delt=.02; bet=.05; aa=.5;
model; c+k=aa*x*k(-1)^alph+(1-delt)*k(-1); x=0.9*x(-1)+0.1+e; end;
initval; x=1; k=12; c=1.5; end;
shocks; var e; stderr 0.02; end;
planner_objective ln(c);
ramsey_policy(planner_discount=0.95,instruments=(c),order=1,irf=0,noprint) c;
