var y; varexo e; parameters r; r=0.7; model(linear); y=0.5*y(+1)+0.3*y(-1)+e; end;
shocks; var e; stderr 1; end; varobs y;
stoch_simul(order=1,partial_information,irf=8,contemporaneous_correlation,nograph) ;
