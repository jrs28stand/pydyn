var y pi_ x; varexo e u; parameters a b c;
c=0; a=0.7; b=0.4;
model(linear); y=y(-1)+a*0+e; pi_=b*pi_(-1)+0.3*y+u; x=y+pi_; end;
steady_state_model; y=0; pi_=0; x=0; end;
shocks; var e; stderr 0.1; var u; stderr 0.1; end;
varobs y pi_;
estimated_params; b, 0.3, normal_pdf, 0.4, 0.05; end;
filter_initial_state; y(0)=0.2; pi_(0)=-0.1; end;
estimation(datafile=ardat,mode_compute=4,mh_replic=0,nograph,diffuse_filter,kalman_algo=4,smoother) y pi_ x;
