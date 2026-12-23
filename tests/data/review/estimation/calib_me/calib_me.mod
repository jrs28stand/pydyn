var y pi_ x; varexo e u; parameters a b c;
c=0; a=0.7; b=0.4;
model(linear); y=a*y(-1)+e; pi_=b*pi_(-1)+0.3*y+u; x=y+pi_; end;
steady_state_model; y=0; pi_=0; x=0; end;
shocks; var e; stderr 0.1; var u; stderr 0.1; end;
varobs y pi_;
estimated_params; a, 0.6, normal_pdf, 0.7, 0.05; stderr y, 0.05, normal_pdf, 0.05, 0.01; end;
calib_smoother(datafile=ardat);
