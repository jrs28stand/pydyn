var y; varexo x; parameters r; r=0.5;
model; y = r*y(-1) + (1-r)*y(+1)*0.5 + x; end;
initval_file(datafile='dat.m');
perfect_foresight_setup(periods=10);
perfect_foresight_solver;
verbatim;
oo_.z1 = isempty(oo_.initval_series); oo_.z2 = oo_.initval_series.data; oo_.z3 = Simulated_time_series.data;
end;
