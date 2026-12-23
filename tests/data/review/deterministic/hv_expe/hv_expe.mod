var y d ; varexo e;
model;
y=0.5*y(-1)+0.2*y(+1)+e;
d=EXPECTATION(-2)(y(+1))+y(-1);

end;
initval; y=0; d=0; end;
steady;
histval; y(0)=1; y(-1)=0.5; end;
shocks; var e; periods 1; values 0.5; end;
perfect_foresight_setup(periods=20);
perfect_foresight_solver;
