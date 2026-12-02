% Octave reference of tests/test_newrat_hessian.py::test_diffuse_univariate_filter_density_per_observation (Dynare 7.2 in the path):
%     octave --no-gui --quiet r_dlik.m          (from this folder)
% DLIK = [-lnprior; lik(start:end,:)(:)] of dsge_likelihood.m for diffdlik.mod (kalman_algo=4, lik_init=3, missing data) at x0.
warning('off', 'Octave:shadowed-function');
zz_here = pwd;
zz_d = tempname; mkdir(zz_d); copyfile([zz_here '/diffdlik.mod'], zz_d); copyfile([zz_here '/diffdata.m'], zz_d); cd(zz_d);
evalc('dynare diffdlik nograph noclearall');
global M_ oo_ options_ estim_params_ bayestopt_ dataset_ dataset_info
x0 = [0.1; 0.05; 0.5];
if isempty(options_.qz_criterium), options_.qz_criterium = 1+1e-9; end      % what dynare_estimation_init sets for a diffuse start
BoundsInfo = prior_bounds(bayestopt_, options_.prior_trunc);
[fval, info, exit_flag, DLIK] = dsge_likelihood(x0, dataset_, dataset_info, options_, M_, estim_params_, bayestopt_, BoundsInfo, oo_.dr, oo_.steady_state, oo_.exo_steady_state, oo_.exo_det_steady_state, []);
save('-mat7-binary', [zz_here '/diffdlik_ref.mat'], 'x0', 'fval', 'DLIK');
cd(zz_here);
