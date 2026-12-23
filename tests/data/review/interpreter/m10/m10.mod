var x $x_t$ (long_name='output'), y; varexo e $\varepsilon$; parameters rho $\rho$ (long_name='persistence'), a; rho=0.5; a=2;
model(linear); x=rho*x(-1)+e; y=a*x; end;
shocks; var e; stderr 1; end;
write_latex_definitions;
write_latex_parameter_table;
collect_latex_files;
stoch_simul(order=1, irf=0, noprint, nograph);
