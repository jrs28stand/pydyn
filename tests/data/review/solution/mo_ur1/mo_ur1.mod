var s y x; varexo e; parameters a; a=0.8;
model; s=a*s(-1)+e; y=0.3*y(-1)+0.5*s^2+0.2*s(+1); x=x(-1)+e; end;
initval; s=0; y=0; x=0; end;
steady;
shocks; var e; stderr 0.1;  end;
stoch_simul(order=1,irf=0,noprint) x;
