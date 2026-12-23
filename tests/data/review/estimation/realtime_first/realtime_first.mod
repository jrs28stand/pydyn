var y pi_ x; varexo e u; parameters a b c;
c=0; a=0.7; b=0.4;
model(linear); y=a*y(-1)+e; pi_=b*pi_(-1)+0.3*y+u; x=y+pi_; end;
steady_state_model; y=0; pi_=0; x=0; end;
shocks; var e; stderr 0.1; var u; stderr 0.1; end;
varobs y pi_;
stoch_simul(order=1,irf=0,nograph);
options_.datafile='ardat'; options_.nobs=30;
realtime_shock_decomposition(parameter_set=calibration,forecast=2,save_realtime=[20 30]);
