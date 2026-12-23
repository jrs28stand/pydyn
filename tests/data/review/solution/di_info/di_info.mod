var pai y i r; varexo u; parameters beta kappa sigma lam rho; beta=0.99; kappa=0.2; sigma=1; lam=0.3; rho=0.8;
model; r=rho*r(-1)+u; y=y(+1)-(i-pai(+1))/sigma+r; pai=beta*pai(+1)+kappa*y+0.5*r; end;
initval; pai=0; y=0; i=0; r=0; end;
shocks; var u; stderr 0.1; end;
planner_objective pai^2+lam*y^2;
options_.dp.maxit=2; options_.noprint=true;
discretionary_policy(order=1,irf=0,noprint,planner_discount=0.99,instruments=(i)) y;
evaluate_planner_objective;
