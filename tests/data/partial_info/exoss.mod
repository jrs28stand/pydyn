var x y; varexo e u; parameters r; r=0.6; model; x=r*x(-1)+e; y=0.5*y(+1)+x^2+u; end;
initval; e=0.5; u=1; x=1.2; y=3; end; steady;
shocks; var e; stderr 0.1; var u; stderr 0.4; end; varobs y;
stoch_simul(order=1,partial_information,irf=8,contemporaneous_correlation,nograph) ;
