var y pi x; varexo e u; parameters a b; a=0.7; b=0.4;
model; y=a*y(-1)+e; pi=b*pi(-1)+0.3*y+u; x=y+pi+0.1*y^2; end;
shocks; var e; stderr 0.3; var u; stderr 0.2;  end;
varobs y pi;
shock_decomposition(datafile='ds.csv',parameter_set=calibration) y;
