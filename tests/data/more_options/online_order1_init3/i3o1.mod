var y pi r x; varexo e u; parameters rho beta kappa phi;
rho=0.8; beta=0.99; kappa=0.1; phi=1.5;
model; y = y(+1) - (r - pi(+1)) + x - 0.05*y(+1)^2; pi = beta*pi(+1) + kappa*y; r = phi*pi + u; x = rho*x(-1) + e; end;
steady_state_model; y=0; pi=0; r=0; x=0; end;
shocks; var e; stderr 0.5; var u; stderr 0.2; var y; stderr 0.1; var pi; stderr 0.1; end;
estimated_params;
rho, 0.5, uniform_pdf, , , 0, 0.99;
kappa, 0.1, uniform_pdf, , , 0.01, 0.5;
stderr e, 0.5, uniform_pdf, , , 0.1, 1;
stderr u, 0.3, uniform_pdf, , , 0.05, 1;
end;
varobs y pi;

estimation(order=1, datafile='dat.csv', posterior_sampling_method='online', posterior_sampler_options=('particles',120,'second_resampling',1), nograph, nonlinear_filter_initialization=3, filter_algorithm=sis, number_of_particles=100);
