var c k x; varexo e; parameters aa alph delt bet; alph=.5; delt=.02; bet=.05; aa=.5;
model; c+k=aa*x*k(-1)^alph+(1-delt)*k(-1); x=0.9*x(-1)+0.1+e; end;
initval; x=1; k=12; c=1.5; end;
shocks; var e; stderr 0.02; end;
planner_objective ln(c);
ramsey_model(planner_discount=0.95,instruments=(c));
steady;
stoch_simul(order=2,irf=0,noprint) c;
o2=options_; o2.order=1; p=evaluate_planner_objective(M_,o2,oo_); oo_.p1=p; M2=M_; M2.Sigma_e=4*M_.Sigma_e; oo_.p2=evaluate_planner_objective(M2,options_,oo_);
