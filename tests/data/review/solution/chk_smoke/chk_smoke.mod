var y k; varexo e; parameters r m; r=0.5; m=2;
model; y=m*(1-r)+r*y(-1)+e; k=0.3*y(+1)+0.2*k(-1); end;
steady_state_model; y=m; k=0.3*m/0.8; end;
shocks; var e; stderr 1; end;
steady;
stoch_simul(order=1,irf=4,noprint,nograph);
M2=M_; M2.params(1)=1.2; [ev,res,info]=check(M2,options_,oo_); oo_.z1=[sort(abs(ev(1:2)))' res info]; [i2,oo2,o2,M3]=stoch_simul(M2,options_,oo_,{'y'}); oo_.z2=i2; oo_.z3=oo2.dr; M2.params(1)=0.8; [i2,oo2]=stoch_simul(M2,options_,oo_,{'y'}); oo_.z4=oo2.dr; oo_.z5=i2;
M2.params(2)=NaN; [ys,pp,i3]=evaluate_steady_state(oo_.steady_state,oo_.exo_steady_state,M2,options_,true); oo_.z6=i3; oo_.z7=[ys' pp']; [d,i4,p4]=resol(0,M2,options_,oo_.dr,oo_.steady_state,oo_.exo_steady_state,oo_.exo_det_steady_state); oo_.z8=i4; oo_.z9=d;
stoch_simul(order=1,irf=2,noprint,nograph);
