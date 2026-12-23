var y pi_ x; varexo e u; parameters a b c;
c=0; a=0.7; b=0.4;
model(linear); y=a*y(-1)+e; pi_=b*pi_(-1)+0.3*y+u; x=y+pi_; end;
steady_state_model; y=0; pi_=0; x=0; end;
shocks; var e; stderr 0.1; var u; stderr 0.1; var y; stderr 0.05; var pi_; stderr 0.05; corr y,pi_=0.3; end;
varobs y pi_;
filter_initial_state; y(0)=0.2; pi_(0)=-0.1; end;
calib_smoother(datafile=ardat,kalman_algo=2);
