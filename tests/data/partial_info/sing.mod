var p i m; varexo e u; parameters ph; ph=0.5; model(linear); i = p(+1)-p + 0.1*m(+1); 0 = ph*p+0.2*m - u; m = 0.5*m(-1)+0.3*i(-1)+e; end;
shocks; var e; stderr 1; var u; stderr 0.5; end; varobs p;
stoch_simul(order=1,partial_information,irf=8,contemporaneous_correlation,nograph) ;
