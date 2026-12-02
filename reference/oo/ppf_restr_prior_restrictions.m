function log_prior_val = ppf_restr_prior_restrictions(M_, dr, endo_steady_state, exo_steady_state, exo_det_steady_state, options_, dataset_, dataset_info)
% a system prior on a function of the parameters (the capital share times the discount factor), as Gali_2015_prior_restrictions.m
% of Dynare's test suite does for the slope of the Phillips curve
NumberOfParameters = M_.param_nbr;
for ii = 1:NumberOfParameters
  paramname = M_.param_names{ii};
  eval([ paramname ' = M_.params(' int2str(ii) ');']);
end
x = alp*bet;
log_prior_val = log(normpdf(x, 0.33, 0.01));
end
