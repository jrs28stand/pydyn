var x y z k; varexo e; parameters r; r=0.8; model; x=r*x(-1)+e+0.1*x(-1)^2; k=0.5*k(-1)+x; y=x+0.2*k^2+0.1*z(+1); z=x-0.1*x^2; end;
steady_state_model; x=0; y=0; z=0; k=0; end;
shocks; var e; stderr 0.3; var y; stderr 0.3; end;
varobs y;
estimated_params; r, 0.8, , , normal_pdf, 0.8, 0.05; end;
options_.debug=true;
estimation(datafile=gdat,order=2,mode_compute=0,mh_replic=0,cova_compute=0,nograph,number_of_particles=200,filter_algorithm=gf,distribution_approximation=montecarlo);
