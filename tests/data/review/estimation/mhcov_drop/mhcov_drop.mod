var y pi_ x; varexo e u; parameters a b c;
c=0; a=0.7; b=0.4;
model(linear); y=a*y(-1)+e; pi_=b*pi_(-1)+0.3*y+u; x=y+pi_; end;
steady_state_model; y=0; pi_=0; x=0; end;
shocks; var e; stderr 0.1; var u; stderr 0.1; end;
varobs y pi_;
estimated_params; a, 0.6, normal_pdf, 0.7, 0.05; b, 0.3, normal_pdf, 0.4, 0.05; end;
estimation(datafile=ardat,mode_compute=4,mh_replic=400,mh_nblocks=2,mh_jscale=0.8,mh_drop=0.1,sub_draws=100,nodiagnostic,nograph,moments_varendo) y pi_ x;
estimation(datafile=ardat,mode_compute=0,mode_file='mhcov_drop/Output/mhcov_drop_mode',load_mh_file,mh_replic=200,mh_nblocks=2,mh_jscale=0.8,mh_drop=0.5,sub_draws=100,posterior_sampler_options=('use_mh_covariance_matrix',1),nodiagnostic,nograph,moments_varendo) y pi_ x;
