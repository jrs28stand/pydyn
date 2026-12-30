var y; varexo x; parameters r; r=0.5;
model; y = r*y(-1) + (1-r)*y(+1)*0.5 + x; end;
initval; x=1; y=4; end;
perfect_foresight_setup(periods=10, datafile='dat.csv');
perfect_foresight_solver;
verbatim;
oo_.z2 = oo_.initval_series.data; oo_.z3 = Simulated_time_series.data;
end;
