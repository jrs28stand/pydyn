var y x; varexo e u; parameters r; r=0.7; model(linear); y=r*y(+1)+e; x=0.3*x(+1)+0.2*y+u; end;
shocks; var e; stderr 1; var u; stderr 2; end; varobs x;
stoch_simul(order=1,partial_information,irf=8,contemporaneous_correlation,nograph) ;
