var y pi_ x s w; varexo e u; parameters a b c;
c=0; a=0.7; b=0.4;
model(linear); y=a*y(-1)+e; pi_=b*pi_(-1)+0.3*y+u; x=y+pi_; s=2*y+3*u; w=y+0.5*pi_(-1); end;
steady_state_model; y=0; pi_=0; x=0; s=0; w=0; end;
shocks; var e; stderr 0.1; var u; stderr 0.1; var y; stderr 0.05; var pi_; stderr 0.05; end;
varobs y pi_;
estimated_params; a, 0.6, normal_pdf, 0.7, 0.05; b, 0.3, normal_pdf, 0.4, 0.05; end;
estimation(datafile=ardat,mode_compute=0,mh_replic=0,nograph,smoother,selected_variables_only,smoothed_state_uncertainty) y w;
