// monthly data, all options of the estimation, file tags, one regime, filtered probabilities, medians, no error bands
var Y Pie R; varobs Y Pie R;
svar_identification; upper_cholesky; exclusion constants; end;
markov_switching(chain=1,number_of_regimes=2,duration=3);
svar(variances, chain=1);
set_dynare_seed(11);
options_.graph_save_formats.eps = 0;
ms_estimation(datafile=msdata,freq=monthly,initial_year=1990,initial_subperiod=3,final_year=1998,final_subperiod=7,nlags=3,specification=none,file_tag=aa,output_file_tag=bb,convergence_starting_value=1e-2,convergence_ending_value=1e-4,convergence_increment_value=0.05,max_iterations_starting_value=30,max_iterations_increment_value=3,max_block_iterations=20,max_repeated_optimization_runs=2,function_convergence_criterion=0.2,parameter_convergence_criterion=0.3,number_of_large_perturbations=2,number_of_small_perturbations=1,number_of_posterior_draws_after_perturbation=2,max_number_of_stages=1,random_function_convergence_criterion=0.2,random_parameter_convergence_criterion=0.2);
ms_simulation(file_tag=bb,output_file_tag=cc,mh_replic=40,drop=50,adaptive_mh_draws=300);
ms_simulation(file_tag=bb,mh_replic=250,drop=50,adaptive_mh_draws=300);
ms_compute_mdd(file_tag=bb,proposal_draws=500,output_file_tag=gg);
ms_irf(file_tag=bb,simulation_file_tag=cc,regime=2,parameter_uncertainty,output_file_tag=dd);
ms_irf(file_tag=bb,filtered_probabilities,median,shock_draws=100);
ms_forecast(file_tag=bb,regime=1,median,horizon=3,shock_draws=100);
ms_forecast(file_tag=bb,data_obs_nbr=4,horizon=8,shock_draws=100,output_file_tag=ee);
ms_variance_decomposition(file_tag=bb,filtered_probabilities,horizon=4,shock_draws=50);
ms_variance_decomposition(file_tag=bb,regime=1,no_error_bands,horizon=4);
ms_variance_decomposition(file_tag=bb,no_error_bands,regimes,horizon=4,output_file_tag=ff);
