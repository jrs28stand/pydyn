// contemporaneous reduced form, LaTeX files, a second estimation from the files of the first, names in another order than the data
var R Pie Y; varobs Y Pie R;
svar_identification; lower_cholesky; end;
markov_switching(chain=1,number_of_regimes=2,duration=3);
svar(variances, equations=[2,3], chain=1);
set_dynare_seed(3);
options_.TeX = 1;
ms_estimation(datafile=msdata,freq=4,initial_year=1959,final_year=1980,max_repeated_optimization_runs=1,max_number_of_stages=0,number_of_large_perturbations=1,number_of_small_perturbations=1,nlags=1,contemp_reduced_form);
ms_estimation(datafile=msdata,freq=4,initial_year=1959,final_year=1980,max_repeated_optimization_runs=1,max_number_of_stages=0,number_of_large_perturbations=1,number_of_small_perturbations=1,nlags=1,no_create_init,output_file_tag=second);
ms_compute_probabilities;
ms_forecast(shock_draws=50);
