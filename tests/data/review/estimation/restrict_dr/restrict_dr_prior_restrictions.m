function log_prior_val=restrict_dr_prior_restrictions(M_, dr, endo_steady_state, exo_steady_state, exo_det_steady_state, options_, dataset_, dataset_info)
log_prior_val=-abs(dr.ghx(1,1))-10*(M_.params(1)-0.5)^2;
end
