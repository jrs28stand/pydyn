var c k a y; varexo e n; parameters al be de ro; al=0.33; be=0.99; de=0.025; ro=0.9;
model; 1/c = be/c(+1)*(al*exp(a(+1)-1)*k^(al-1)+1-de); c+k-(1-de)*k(-1)=y; y=exp(a-1)*k(-1)^al; a=(1-ro)+ro*a(-1)+e+n; end;
steady_state_model; a=1; k=((1/be-1+de)/al)^(1/(al-1)); y=k^al; c=y-de*k; end;
shocks; var e; stderr 0.01; var n; stderr 0.02; end; varobs y;
stoch_simul(order=1,partial_information,irf=8,loglinear,contemporaneous_correlation,nograph) ;
