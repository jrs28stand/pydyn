function output_cell = ppf_prior_fn(xparam1,M_,options_,oo_,estim_params_,bayestopt_,dataset_,dataset_info)
% the user function of fs2000_prior_posterior_function.mod of Dynare's test suite (posterior_function_demo.m), with the
% parameters of the draw and the shock variances as further columns
output_cell{1,1}=mean(xparam1);
M_ = set_all_parameters(xparam1,estim_params_,M_);
[ys,params,info] = evaluate_steady_state(oo_.steady_state,[oo_.exo_steady_state; oo_.exo_det_steady_state],M_,options_,~options_.steadystate.nocheck);
output_cell{1,2}=ys';
output_cell{1,3}=M_.params';
output_cell{1,4}=diag(M_.Sigma_e)';
end
