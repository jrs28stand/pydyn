var y infl r; varexo e u; parameters beta kappa sig lam; beta=0.99; kappa=0.2; sig=1; lam=0.3;
model; y=y(+1)-sig*(r-infl(+1))+e; infl=beta*infl(+1)+kappa*y+0.3*infl(-2)+u; end;
initval; y=0; infl=0; r=0; end;
histval; infl(0)=0.1; infl(-1)=0.2; end;
shocks; var e; stderr 0.1; var u; stderr 0.1; end;
planner_objective infl^2+lam*y^2;
discretionary_policy(instruments=(r),planner_discount=0.99,irf=0,periods=120,noprint,nomoments) y infl;
