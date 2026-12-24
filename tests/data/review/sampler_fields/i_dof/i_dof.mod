var y pi_ x; varexo e u; parameters a b c;
c=0; a=0.7; b=0.4;
model(linear); y=a*y(-1)+e; pi_=b*pi_(-1)+0.3*y+u; x=y+pi_; end;
steady_state_model; y=0; pi_=0; x=0; end;
shocks; var e; stderr 0.1; var u; stderr 0.1; end;
varobs y pi_;
estimated_params; a, 0.6, normal_pdf, 0.7, 0.05; b, 0.3, normal_pdf, 0.4, 0.05; end;
options_.posterior_sampler_options.imh.proposal_distribution='rand_multivariate_student'; options_.posterior_sampler_options.imh.student_degrees_of_freedom=5;
estimation(datafile=ardat,mode_compute=4,mh_replic=60,mh_nblocks=1,nodiagnostic,nograph,posterior_sampling_method='independent_metropolis_hastings') y;
