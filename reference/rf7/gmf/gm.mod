@#include "dsge_base.inc"
options_.debug=1;
estimation(order=2,nograph,filter_algorithm=gmf,number_of_particles=1000,mh_replic=0,mode_compute=0,mh_posterior_mode_estimation);
l1=oo_.likelihood_at_initial_parameters;
estimation(order=2,nograph,filter_algorithm=gmf,number_of_particles=1000,mh_replic=0,mode_compute=0,mh_posterior_mode_estimation,proposal_approximation=cubature);
l2=oo_.likelihood_at_initial_parameters;
estimation(order=2,nograph,filter_algorithm=gmf,number_of_particles=1000,mh_replic=0,mode_compute=0,mh_posterior_mode_estimation,proposal_approximation=unscented,distribution_approximation=cubature);
l3=oo_.likelihood_at_initial_parameters;
lik=[l1 l2 l3];
save('res.mat','lik');
printf('LIK %.17g %.17g %.17g\n',l1,l2,l3);
