var y pi_ x s w; varexo e u; parameters a b c;
c=0; a=0.7; b=0.4;
model(linear); y=y(-1)+e; pi_=b*pi_(-1)+0.3*y+u; x=y+pi_; s=2*y-pi_+3*u; w=y+0.5*pi_(-1); end;
steady_state_model; y=0; pi_=0; x=0; s=0; w=0; end;
shocks; var e; stderr 0.1; var u; stderr 0.1; var y; stderr 0.05; var pi_; stderr 0.05; end;
varobs y pi_;
options_.lik_init=5;
calib_smoother(datafile=ardat,smoother_redux,smoothed_state_uncertainty,filter_covariance,filter_step_ahead=[1 2]);
