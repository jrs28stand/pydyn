var y; varexo e; parameters rho; rho=0.6;
model(linear); y=rho*y(-1)+e; end;
shocks; var e; stderr 0.02; end;
estimated_params;
rho, 0.55, 0.45, 0.65, uniform_pdf, , , 0, 0.999;
stderr e, 0.02, 0.019, 0.022, uniform_pdf, , , 0.001, 0.1;
end;
varobs y;
estimation(datafile='d.m', mode_compute=4, posterior_sampling_method='dsmh', posterior_sampler_options=('H',5,'N',20,'G',5,'M',5,'K',3,'tau',2), nograph);
