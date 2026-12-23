var pi y r a; varexo e; parameters bet kap sig rh;
bet=.99; kap=.1; sig=1; rh=.8;
model;
pi=bet*pi(+1)+kap*y+a;
y=y(+1)-(r-pi(+1))/sig;
a=rh*a(-1)+e;
end;
planner_objective pi^2+0.25*y^2+0.1*(r-0.01)^2;
ramsey_model(planner_discount=.98);
histval; a(0)=0.1; end;
initval; pi=0;y=0;r=0;a=0; end;
steady;

perfect_foresight_setup(periods=60);
perfect_foresight_solver;
evaluate_planner_objective;
