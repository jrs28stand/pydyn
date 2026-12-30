var Y Pie R; varobs Y Pie R; svar_identification; upper_cholesky; end;
set_dynare_seed(4);
sbvar(datafile=msdata,freq=4,initial_year=1959,nlags=1,contemp_reduced_form,indxgimfhat=0);
