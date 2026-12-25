var x y; varexo e u; parameters r; r=0.6; model(linear); x=r*x(-1)+e+0.4*e(-1)+0.2*u(+1); y=0.5*y(+1)+x+0.3*u(-2); end;
shocks; var e; stderr 1; var u; stderr 0.4; end; varobs y;
stoch_simul(order=1,partial_information,irf=8,contemporaneous_correlation,nograph) ;
