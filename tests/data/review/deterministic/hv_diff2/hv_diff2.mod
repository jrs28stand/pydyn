var y d ; varexo e;
model;
y=0.5*y(-1)+0.2*y(+1)+e;
d=diff(diff(y));

end;
initval; y=0; d=0; end;
steady;
histval; y(0)=1; y(-1)=0.4; y(-2)=0.1; end;
shocks; var e; periods 1; values 0.5; end;
perfect_foresight_setup(periods=20);
perfect_foresight_solver;
