var y pi_ x; varexo e u; parameters a b c;
c=0; a=0.7; b=0.4;
model(linear); y=a*y(-1)+0.0001*x(+1)+e; pi_=b*pi_(-1)+0.3*y+u; x=y+pi_; end;
steady_state_model; y=0; pi_=0; x=0; end;
shocks; var e; stderr 0.1; var u; stderr 0.1; end;
varobs y pi_;
osr_params b; optim_weights; y 1; pi_ 1; end;
osr(order=1,opt_algo=4,nograph,irf=0);
calib_smoother(datafile=ardat);
