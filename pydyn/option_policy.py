# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""Which options of each Dynare statement pydyn acts on: nothing is silently ignored.

Every option the Dynare 7.2 preprocessor can emit for a statement is in exactly one of three sets of ``SPECS[statement]``:

* ``honoured``: pydyn reads it and the results depend on it (verified by tools/options_probe.py and the sweep, or by review);
* ``harmless``: it cannot change a number or a field pydyn computes (printing, figures, the name of an output folder, the
  choice of a numerical algorithm that gives the same solution), with the reason in ``HARMLESS_REASONS``;
* ``refused``: Dynare would act on it and pydyn does not; ``pydyn.dynare()`` stops with a ``ResultsError`` naming the
  statement and the option (``refused_options``).

An option that is in none of them (not known to the grammar of Dynare 7.2 for that statement) is refused as well, so a new
option of a later Dynare is refused until someone classifies it.  tools/options_audit.py rebuilds the ground truth from
DynareBison.yy and reports options missing from, or extra in, these tables (tests/test_option_policy.py runs it when the
preprocessor sources are available).  Statements that are not listed here either have no options pydyn reads (declarations
whose options the model layer handles) or are refused as a whole.

Plain-API users (pydyn.Model and the functions of the package) get an ``UnsupportedOptionWarning`` at load time for the
refused options of the statements in the .mod file (``warn_model``) instead of an error, since they may use only the
parts of the file pydyn supports.
"""
from __future__ import annotations

HARMLESS_REASONS = {
    'TeX': 'LaTeX output only',
    'block_dynamic': 'printing only',
    'block_static': 'printing only',
    'console_mode': 'printing only',
    'debug': 'printing only',
    'dr_display_tol': 'printing only',
    'graph_format': 'figure file format only',
    'graph_save_formats': 'figure file format only',
    'impulse_responses.plot_threshold': 'figures only',
    'incidence': 'printing only',
    'irf_plot_threshold': 'figures only',
    'no_graph.plot_shock_decomposition': 'no figures',
    'no_graph.posterior': 'no figures',
    'no_graph.shock_decomposition': 'no figures',
    'nodisplay': 'no figures are shown',
    'nofunctions': 'printing only',
    'nograph': 'no figures are made',
    'nomodelsummary': 'printing only',
    'noprint': 'printing only',
    'parallel_info.use_pct.estimation.': 'parallel execution does not change the results',
    'plot_priors': 'figures only',
    'silent_optimizer': 'printing only',
    'simul.debug': 'printing only',
    'steady.non_zero': 'printing only (non-zero residuals)',
    'tex': 'LaTeX output only',
    'verbosity': 'printing only',
    'dr_cycle_reduction': 'numerical algorithm or its tuning; the same solution when it converges',
    'dr_cycle_reduction_maxiter': 'numerical algorithm or its tuning; the same solution when it converges',
    'dr_cycle_reduction_tol': 'numerical algorithm or its tuning; the same solution when it converges',
    'dr_logarithmic_reduction': 'numerical algorithm or its tuning; the same solution when it converges',
    'dr_logarithmic_reduction_maxiter': 'numerical algorithm or its tuning; the same solution when it converges',
    'dr_logarithmic_reduction_tol': 'numerical algorithm or its tuning; the same solution when it converges',
    'lyapunov_db': 'numerical algorithm or its tuning; the same solution when it converges',
    'lyapunov_fixed_point_tol': 'numerical algorithm or its tuning; the same solution when it converges',
    'lyapunov_fp': 'numerical algorithm or its tuning; the same solution when it converges',
    'lyapunov_srs': 'numerical algorithm or its tuning; the same solution when it converges',
    'simul.block_diagonal_lu_maxlu': 'numerical algorithm or its tuning; the same solution when it converges',
    'simul.block_diagonal_lu_nlu': 'numerical algorithm or its tuning; the same solution when it converges',
    'simul.block_diagonal_lu_nperiods': 'numerical algorithm or its tuning; the same solution when it converges',
    'simul.block_diagonal_lu_relu': 'numerical algorithm or its tuning; the same solution when it converges',
    'simul.gmres_restart': 'numerical algorithm or its tuning; the same solution when it converges',
    'simul.iter_maxit': 'numerical algorithm or its tuning; the same solution when it converges',
    'simul.iter_tol': 'numerical algorithm or its tuning; the same solution when it converges',
    'simul.preconditioner': 'numerical algorithm or its tuning; the same solution when it converges',
}
#: figure options of plot_shock_decomposition / initial_condition_decomposition (the figures are not what pydyn computes)
HARMLESS_PREFIXES = {'irf_opt.': 'accepted by the preprocessor but read by no code of Dynare 7.2 (no consumer of options_.irf_opt in matlab/; Octave gives identical IRFs at order 2 with and without them)', 'plot_shock_decomp.': 'figure option only', 'initial_condition_decomp.': 'figure option only'}

SPECS = {
    'steady': dict(
        honoured=frozenset({
            'homotopy_force_continue', 'homotopy_mode', 'homotopy_steps', 'solve_algo', 'solve_tolf',
            'solve_tolx', 'steady.maxit', 'steadystate.nocheck', 'markowitz', 'fsolve_options'
        }),
        harmless=frozenset({
            'noprint', 'steady.non_zero'
        }),
        refused=frozenset(),
    ),
    'check': dict(
        honoured=frozenset({
            'homotopy_force_continue', 'homotopy_mode', 'homotopy_steps', 'qz_zero_threshold', 'solve_algo', 'solve_tolf', 'solve_tolx', 'steady.maxit', 'steadystate.nocheck', 'markowitz', 'fsolve_options'
        }),
        harmless=frozenset({
            'noprint', 'steady.non_zero'
        }),
        refused=frozenset(),
    ),
    'stoch_simul': dict(
        honoured=frozenset({
            'SpectralDensity.trigger', 'aim_solver', 'ar', 'bandpass.indicator', 'bandpass.passband', 'conditional_variance_decomposition', 'contemporaneous_correlation', 'drop', 'filtered_theoretical_moments_grid', 'hp_filter', 'irf', 'irf_shocks', 'k_order_solver', 'loglinear', 'nocorr', 'nodecomposition', 'nomoments', 'one_sided_hp_filter', 'order', 'partial_information', 'periods', 'pruning', 'qz_criterium', 'qz_zero_threshold', 'relative_irf', 'replic', 'simul_replic', 'solve_algo'
        }),
        harmless=frozenset({
            'TeX', 'dr_cycle_reduction', 'dr_cycle_reduction_maxiter', 'dr_cycle_reduction_tol', 'dr_display_tol', 'dr_logarithmic_reduction', 'dr_logarithmic_reduction_maxiter', 'dr_logarithmic_reduction_tol', 'graph_format', 'impulse_responses.plot_threshold', 'irf_opt.EM.drop', 'irf_opt.EM.iter', 'irf_opt.EM.tolf', 'irf_opt.analytical_GIRF', 'irf_opt.diagonal_only', 'irf_opt.ergodic_mean_irf', 'irf_opt.percent', 'irf_opt.stderr_multiples', 'nodisplay', 'nofunctions', 'nograph', 'nomodelsummary', 'noprint'
        }),
        refused=frozenset(),
    ),
    'calib_smoother': dict(
        honoured=frozenset({
            'skewed_kalman.mvnlogcdf', 'skewed_kalman.prune_tol', 'skewed_kalman.rank_deficiency_transform',
            'datafile', 'diffuse_filter', 'diffuse_kalman_tol', 'filter_covariance', 'filter_decomposition',
            'filter_step_ahead', 'filtered_vars', 'first_obs', 'heteroskedastic_filter', 'kalman_algo',
            'kalman_tol', 'lik_init', 'loglinear', 'nobs', 'parameter_set', 'prefilter',
            'smoothed_state_uncertainty', 'smoother_redux',
            'use_univariate_filters_if_singularity_is_detected',
            'use_univariate_smoother_if_singularity_is_detected', 'xls_range', 'xls_sheet'
        }),
        harmless=frozenset(),
        refused=frozenset({
            'updated_covariance'
        }),
    ),
    'estimation': dict(
        honoured=frozenset({
            'skewed_kalman.mvnlogcdf', 'skewed_kalman.prune_tol', 'skewed_kalman.rank_deficiency_transform',
            'load_results_after_load_mh',
            'MCMC_jumping_covariance', 'additional_optimizer_steps', 'aim_solver', 'analytic_derivation', 'ar', 'bayesian_irf', 'conditional_variance_decomposition', 'contemporaneous_correlation', 'convergence.brooksgelman.plotrows', 'convergence.geweke.geweke_interval', 'convergence.geweke.taper_steps', 'convergence.rafterylewis.indicator', 'convergence.rafterylewis.qrs', 'cova_compute', 'datafile', 'diffuse_filter', 'diffuse_kalman_tol', 'dirname', 'dsge_var', 'dsge_varlag', 'endo_vars_for_moment_computations_in_estimation', 'endogenous_prior', 'estimate_initial_states_endogenous_prior', 'estimation.moments_posterior_density.indicator', 'filter_covariance', 'filter_decomposition', 'filter_step_ahead', 'filtered_vars', 'first_obs', 'forecast', 'forecasts.conf_sig', 'frequentist_smoother', 'hessian.use_penalized_objective', 'heteroskedastic_filter', 'huge_number', 'irf', 'irf_shocks', 'kalman_algo', 'kalman_tol', 'lik_init', 'load_mh_file', 'logdata', 'loglinear', 'lyapunov_doubling_tol', 'mh_conf_sig', 'mh_drop', 'mh_initialize_from_previous_mcmc.directory', 'mh_initialize_from_previous_mcmc.prior', 'mh_initialize_from_previous_mcmc.record', 'mh_initialize_from_previous_mcmc.status', 'mh_init_scale', 'mh_init_scale_factor', 'mh_jscale', 'mh_nblck', 'mh_posterior_mode_estimation', 'mh_recover', 'mh_replic', 'mh_tune_jscale.guess', 'mh_tune_jscale.status', 'mh_tune_jscale.target', 'mode_check.neighbourhood_size', 'mode_check.number_of_points', 'mode_check.status', 'mode_check.symmetric_plots', 'mode_compute', 'mode_file', 'moments_varendo', 'no_init_estimation_check_first_obs', 'nobs', 'noconstant', 'nodecomposition', 'nodiagnostic', 'optim_opt', 'order', 'partial_information', 'posterior_max_subsample_draws', 'posterior_sampler_options.posterior_sampling_method', 'posterior_sampler_options.sampling_opt', 'prefilter', 'presample', 'prior_trunc', 'pruning', 'qz_zero_threshold', 'relative_irf', 'rescale_prediction_error_covariance', 'smoothed_state_uncertainty', 'smoother', 'smoother_redux', 'solve_algo', 'sub_draws', 'use_univariate_filters_if_singularity_is_detected', 'use_univariate_smoother_if_singularity_is_detected', 'xls_range', 'xls_sheet'
        }),
        harmless=frozenset({
            'TeX', 'dr_cycle_reduction', 'dr_cycle_reduction_maxiter', 'dr_cycle_reduction_tol', 'dr_logarithmic_reduction', 'dr_logarithmic_reduction_maxiter', 'dr_logarithmic_reduction_tol', 'graph_format', 'impulse_responses.plot_threshold', 'irf_opt.EM.drop', 'irf_opt.EM.iter', 'irf_opt.EM.tolf', 'irf_opt.analytical_GIRF', 'irf_opt.diagonal_only', 'irf_opt.ergodic_mean_irf', 'irf_opt.percent', 'irf_opt.stderr_multiples', 'lyapunov_db', 'lyapunov_fixed_point_tol', 'lyapunov_fp', 'lyapunov_srs', 'no_graph.posterior', 'nodisplay', 'nograph', 'parallel_info.use_pct.estimation.', 'plot_priors', 'silent_optimizer'
        }),
        refused=frozenset({
            'conditional_likelihood.status', 'fast_kalman_filter', 'particle.cpf_weights_method.amisanotristani', 'particle.cpf_weights_method.murrayjonesparslow', 'particle.distribution_approximation.cubature', 'particle.distribution_approximation.montecarlo', 'particle.distribution_approximation.unscented', 'particle.filter_algorithm', 'particle.initialization', 'particle.number_of_particles', 'particle.particle_filter_options', 'particle.proposal_approximation.cubature', 'particle.proposal_approximation.montecarlo', 'particle.proposal_approximation.unscented', 'particle.resampling.method.kitagawa', 'particle.resampling.method.multinomial', 'particle.resampling.method.residual', 'particle.resampling.method.smooth', 'particle.resampling.method.stratified', 'particle.resampling.status.generic', 'particle.resampling.status.none', 'particle.resampling.status.systematic', 'particle.resampling.threshold', 'posterior_sampler_options.posterior_sampling_method.proposal_distribution', 'selected_variables_only', 'updated_covariance'
        }),
    ),
    'forecast': dict(
        honoured=frozenset({
            'forecasts.conf_sig', 'periods'
        }),
        harmless=frozenset({
            'graph_format', 'nodisplay', 'nograph'
        }),
        refused=frozenset(),
    ),
    'conditional_forecast': dict(
        honoured=frozenset({
            'conditional_forecast.conf_sig', 'controlled_varexo', 'parameter_set', 'periods', 'replic'
        }),
        harmless=frozenset(),
        refused=frozenset(),
    ),
    'shock_decomposition': dict(
        honoured=frozenset({
            'skewed_kalman.mvnlogcdf', 'skewed_kalman.prune_tol', 'skewed_kalman.rank_deficiency_transform',
            'datafile', 'diffuse_filter', 'diffuse_kalman_tol', 'filter_covariance', 'filter_decomposition',
            'first_obs', 'heteroskedastic_filter', 'kalman_algo', 'kalman_tol', 'lik_init', 'loglinear',
            'nobs', 'parameter_set', 'plot_shock_decomp.use_shock_groups', 'prefilter',
            'shock_decomp.forecast_type', 'shock_decomp.init_state', 'shock_decomp.with_epilogue',
            'smoothed_state_uncertainty', 'smoother_redux',
            'use_univariate_filters_if_singularity_is_detected',
            'use_univariate_smoother_if_singularity_is_detected', 'xls_range', 'xls_sheet'
        }),
        harmless=frozenset({
            'no_graph.shock_decomposition', 'plot_shock_decomp.colormap'
        }),
        refused=frozenset({
            'updated_covariance'
        }),
    ),
    'plot_shock_decomposition': dict(
        honoured=frozenset({
            'plot_shock_decomp.init2shocks', 'plot_shock_decomp.realtime',
            'plot_shock_decomp.use_shock_groups'
        }),
        harmless=frozenset({
            'no_graph.plot_shock_decomposition', 'plot_shock_decomp.colormap',
            'plot_shock_decomp.detail_plot', 'plot_shock_decomp.diff', 'plot_shock_decomp.fig_name',
            'plot_shock_decomp.flip', 'plot_shock_decomp.interactive', 'plot_shock_decomp.max_nrows',
            'plot_shock_decomp.nodisplay', 'plot_shock_decomp.plot_end_date',
            'plot_shock_decomp.plot_init_date', 'plot_shock_decomp.screen_shocks',
            'plot_shock_decomp.steadystate', 'plot_shock_decomp.type', 'plot_shock_decomp.vintage',
            'plot_shock_decomp.write_xls'
        }),
        refused=frozenset(),
    ),
    'initial_condition_decomposition': dict(
        honoured=frozenset({
            'initial_condition_decomp.with_epilogue'
        }),
        harmless=frozenset({
            'initial_condition_decomp.colormap', 'initial_condition_decomp.detail_plot',
            'initial_condition_decomp.diff', 'initial_condition_decomp.fig_name',
            'initial_condition_decomp.flip', 'initial_condition_decomp.max_nrows',
            'initial_condition_decomp.nodisplay', 'initial_condition_decomp.plot_end_date',
            'initial_condition_decomp.plot_init_date', 'initial_condition_decomp.steadystate',
            'initial_condition_decomp.type'
        }),
        refused=frozenset({
            'initial_condition_decomp.write_xls'
        }),
    ),
    'realtime_shock_decomposition': dict(
        honoured=frozenset({
            'datafile', 'first_obs', 'nobs', 'parameter_set', 'plot_shock_decomp.use_shock_groups',
            'shock_decomp.fast_realtime', 'shock_decomp.forecast', 'shock_decomp.presample',
            'shock_decomp.save_realtime', 'shock_decomp.with_epilogue'
        }),
        harmless=frozenset({
            'no_graph.shock_decomposition', 'plot_shock_decomp.colormap'
        }),
        refused=frozenset(),
    ),
    'occbin_setup': dict(
        honoured=frozenset({
            'filter.init_periods_using_particles', 'filter.particle.status', 'filter.use_relaxation',
            'likelihood.brute_force_extra_regime_guess', 'likelihood.brute_force_regime_guess',
            'likelihood.check_ahead_periods', 'likelihood.curb_retrench',
            'likelihood.first_period_binding_regime_allowed', 'likelihood.first_period_occbin_update',
            'likelihood.inversion_filter', 'likelihood.max_check_ahead_periods',
            'likelihood.max_number_of_iterations', 'likelihood.maxit', 'likelihood.periodic_solution',
            'likelihood.periods', 'simul.check_ahead_periods', 'simul.curb_retrench',
            'simul.max_check_ahead_periods', 'simul.maxit', 'simul.periodic_solution',
            'simul.periodic_solution_strict', 'simul.periodic_solution_threshold', 'simul.periods',
            'simul.reset_check_ahead_periods_in_new_period', 'simul.reset_regime_in_new_period',
            'smoother.check_ahead_periods', 'smoother.curb_retrench', 'smoother.debug',
            'smoother.first_period_occbin_update', 'smoother.inversion_filter',
            'smoother.max_check_ahead_periods', 'smoother.max_number_of_iterations', 'smoother.maxit',
            'smoother.periodic_solution', 'smoother.periods', 'smoother.plot'
        }),
        harmless=frozenset({
            'simul.debug'
        }),
        refused=frozenset({
            'filter.particle.diagnostics.graph_periods', 'filter.particle.diagnostics.nograph',
            'filter.particle.diagnostics.status', 'filter.particle.draw_states_from_empirical_density',
            'filter.particle.initial_state_ergodic_simul', 'filter.particle.number_of_particles',
            'filter.particle.number_of_shocks_per_particle', 'filter.particle.state_draws',
            'filter.particle.state_importance_sampling.logpost_crit_threshold',
            'filter.particle.state_importance_sampling.pkf_init',
            'filter.particle.state_importance_sampling.slice_burnin',
            'filter.particle.state_importance_sampling.slice_override_iteration',
            'filter.particle.use_pkf_updated_state_threshold', 'posterior_importance_sampling.filter',
            'posterior_importance_sampling.orig_dname', 'posterior_importance_sampling.orig_filter',
            'posterior_importance_sampling.orig_fname', 'posterior_importance_sampling.status',
            'posterior_importance_sampling.sub_draws'
        }),
    ),
    'occbin_solver': dict(
        honoured=frozenset({
            'simul.check_ahead_periods', 'simul.curb_retrench', 'simul.max_check_ahead_periods',
            'simul.maxit', 'simul.periodic_solution', 'simul.periodic_solution_strict',
            'simul.periodic_solution_threshold', 'simul.periods',
            'simul.reset_check_ahead_periods_in_new_period', 'simul.reset_regime_in_new_period'
        }),
        harmless=frozenset({
            'simul.debug'
        }),
        refused=frozenset(),
    ),
    'occbin_graph': dict(
        honoured=frozenset({
            'graph.steady_state'
        }),
        harmless=frozenset(),
        refused=frozenset(),
    ),
    'ramsey_model': dict(
        honoured=frozenset({
            'instruments'
        }),
        harmless=frozenset(),
        refused=frozenset(),
    ),
    'ramsey_policy': dict(
        honoured=frozenset({
            'aim_solver', 'ar', 'conditional_variance_decomposition', 'contemporaneous_correlation', 'drop', 'filtered_theoretical_moments_grid', 'hp_filter', 'instruments', 'irf', 'irf_shocks', 'k_order_solver', 'nocorr', 'nomoments', 'order', 'partial_information', 'periods', 'pruning', 'qz_criterium', 'qz_zero_threshold', 'relative_irf', 'replic', 'simul_replic', 'solve_algo'
        }),
        harmless=frozenset({
            'TeX', 'dr_cycle_reduction', 'dr_cycle_reduction_maxiter', 'dr_cycle_reduction_tol', 'dr_display_tol', 'dr_logarithmic_reduction', 'dr_logarithmic_reduction_maxiter', 'dr_logarithmic_reduction_tol', 'graph_format', 'impulse_responses.plot_threshold', 'irf_opt.EM.drop', 'irf_opt.EM.iter', 'irf_opt.EM.tolf', 'irf_opt.analytical_GIRF', 'irf_opt.diagonal_only', 'irf_opt.ergodic_mean_irf', 'irf_opt.percent', 'irf_opt.stderr_multiples', 'nodisplay', 'nofunctions', 'nograph', 'nomodelsummary', 'noprint'
        }),
        refused=frozenset(),
    ),
    'evaluate_planner_objective': dict(
        honoured=frozenset({
            'ramsey.drop', 'ramsey.periods'
        }),
        harmless=frozenset(),
        refused=frozenset(),
    ),
    'osr': dict(
        honoured=frozenset({
            'aim_solver', 'analytic_derivation', 'analytic_derivation_mode', 'ar', 'conditional_variance_decomposition', 'contemporaneous_correlation', 'drop', 'filtered_theoretical_moments_grid', 'hp_filter', 'huge_number', 'irf', 'irf_shocks', 'k_order_solver', 'nocorr', 'nomoments', 'optim_opt', 'order', 'osr.maxit', 'osr.opt_algo', 'osr.tolf', 'partial_information', 'periods', 'pruning', 'qz_criterium', 'qz_zero_threshold', 'relative_irf', 'replic', 'simul_replic', 'solve_algo'
        }),
        harmless=frozenset({
            'TeX', 'dr_cycle_reduction', 'dr_cycle_reduction_maxiter', 'dr_cycle_reduction_tol', 'dr_display_tol', 'dr_logarithmic_reduction', 'dr_logarithmic_reduction_maxiter', 'dr_logarithmic_reduction_tol', 'graph_format', 'impulse_responses.plot_threshold', 'irf_opt.EM.drop', 'irf_opt.EM.iter', 'irf_opt.EM.tolf', 'irf_opt.analytical_GIRF', 'irf_opt.diagonal_only', 'irf_opt.ergodic_mean_irf', 'irf_opt.percent', 'irf_opt.stderr_multiples', 'nodisplay', 'nofunctions', 'nograph', 'nomodelsummary', 'noprint', 'silent_optimizer'
        }),
        refused=frozenset(),
    ),
    'discretionary_policy': dict(
        honoured=frozenset({
            'aim_solver', 'ar', 'conditional_variance_decomposition', 'contemporaneous_correlation', 'discretionary_tol', 'drop', 'filtered_theoretical_moments_grid', 'hp_filter', 'instruments', 'irf', 'irf_shocks', 'k_order_solver', 'nocorr', 'nomoments', 'order', 'partial_information', 'periods', 'pruning', 'qz_criterium', 'qz_zero_threshold', 'relative_irf', 'replic', 'simul_replic', 'solve_algo'
        }),
        harmless=frozenset({
            'TeX', 'dr_cycle_reduction', 'dr_cycle_reduction_maxiter', 'dr_cycle_reduction_tol', 'dr_display_tol', 'dr_logarithmic_reduction', 'dr_logarithmic_reduction_maxiter', 'dr_logarithmic_reduction_tol', 'graph_format', 'impulse_responses.plot_threshold', 'irf_opt.EM.drop', 'irf_opt.EM.iter', 'irf_opt.EM.tolf', 'irf_opt.analytical_GIRF', 'irf_opt.diagonal_only', 'irf_opt.ergodic_mean_irf', 'irf_opt.percent', 'irf_opt.stderr_multiples', 'nodisplay', 'nofunctions', 'nograph', 'nomodelsummary', 'noprint'
        }),
        refused=frozenset(),
    ),
    'identification': dict(
        honoured=frozenset({
            'skewed_kalman.mvnlogcdf', 'skewed_kalman.prune_tol', 'skewed_kalman.rank_deficiency_transform',
            'advanced', 'analytic_derivation', 'analytic_derivation_mode', 'ar', 'checks_via_subsets',
            'diffuse_filter', 'diffuse_kalman_tol', 'grid_nbr', 'gsa_sample_file', 'heteroskedastic_filter',
            'kalman_algo', 'kalman_tol', 'lik_init', 'load_ident_files', 'max_dim_cova_group',
            'max_dim_subsets_groups', 'no_identification_minimal', 'no_identification_moments',
            'no_identification_reducedform', 'no_identification_spectrum', 'no_identification_strength',
            'normalize_jacobians', 'order', 'parameter_set', 'periods', 'prior_mc', 'prior_range',
            'prior_trunc', 'replic', 'schur_vec_tol', 'tol_deriv', 'tol_rank', 'tol_sv',
            'use_univariate_filters_if_singularity_is_detected', 'useautocorr'
        }),
        harmless=frozenset({
            'TeX', 'graph_format', 'nodisplay', 'nograph'
        }),
        refused=frozenset(),
    ),
    'sensitivity': dict(                      # pydyn/results_gsa.py
        honoured=frozenset({
            'skewed_kalman.mvnlogcdf', 'skewed_kalman.prune_tol', 'skewed_kalman.rank_deficiency_transform',
            'Nsam', 'alpha2_redform', 'alpha2_rmse', 'alpha2_stab', 'alpha_rmse', 'ar', 'datafile', 'diffuse_filter', 'diffuse_kalman_tol',
            'filter_covariance', 'filter_decomposition', 'first_obs', 'heteroskedastic_filter', 'identification', 'ilptau', 'istart_rmse',
            'kalman_algo', 'kalman_tol', 'ksstat_redform', 'lik_init', 'lik_only', 'load_ident_files', 'load_redform', 'load_rmse', 'load_stab',
            'loglinear', 'logtrans_redform', 'mode_file', 'morris', 'morris_nliv', 'morris_ntra', 'namendo', 'namexo', 'namlagendo',
            'neighborhood_width', 'nobs', 'pfilt_rmse', 'ppost', 'pprior', 'prefilter', 'presample', 'prior_range', 'pvalue_corr', 'pvalue_ks',
            'redform', 'rmse', 'smoothed_state_uncertainty', 'smoother_redux', 'stab', 'threshold_redform',
            'use_univariate_filters_if_singularity_is_detected', 'use_univariate_smoother_if_singularity_is_detected', 'useautocorr', 'var_rmse'
        }),
        harmless=frozenset({
            'graph_format', 'nodisplay', 'nograph'
        }),
        refused=frozenset({
            'analytic_derivation', 'analytic_derivation_mode', 'forecasts.conf_sig', 'mh_conf_sig', 'updated_covariance'
        }),
    ),
    'bvar_density': dict(                     # pydyn/results_bvar.py
        honoured=frozenset({
            'bvar_prior_decay', 'bvar_prior_flat', 'bvar_prior_lambda', 'bvar_prior_mu', 'bvar_prior_omega', 'bvar_prior_tau', 'bvar_prior_train',
            'datafile', 'first_obs', 'nobs', 'noconstant', 'prefilter', 'presample', 'xls_range', 'xls_sheet'
        }),
        harmless=frozenset(),
        refused=frozenset(),
    ),
    'bvar_forecast': dict(
        honoured=frozenset({
            'bvar.conf_sig', 'bvar_prior_decay', 'bvar_prior_flat', 'bvar_prior_lambda', 'bvar_prior_mu', 'bvar_prior_omega', 'bvar_prior_tau',
            'bvar_prior_train', 'bvar_replic', 'datafile', 'first_obs', 'forecast', 'nobs', 'noconstant', 'prefilter', 'presample', 'xls_range',
            'xls_sheet'
        }),
        harmless=frozenset(),
        refused=frozenset(),
    ),
    # heterogeneous agents: pydyn/heterogeneity, docs/HETEROGENEITY.md (the names of the first two are fields of options_.heterogeneity)
    'heterogeneity_load_steady_state': dict(
        honoured=frozenset({'steady_state_file_name', 'steady_state_variable_name', 'check.tolf'}), harmless=frozenset(), refused=frozenset(),
    ),
    'heterogeneity_compute_steady_state': dict(
        honoured=frozenset({
            'steady_state_file_name', 'steady_state_variable_name', 'forward.max_iter', 'forward.tol', 'forward.check_every', 'forward.verbosity',
            'time_iteration.max_iter', 'time_iteration.tol', 'time_iteration.learning_rate', 'time_iteration.verbosity',
            'time_iteration.solver_tolf', 'time_iteration.solver_tolx', 'time_iteration.solver_factor', 'time_iteration.solver_max_iter',
            'time_iteration.solver_stop_on_error', 'time_iteration.early_stopping', 'calibration.tolf', 'calibration.max_iter',
            'calibration.verbosity', 'calibration.target_equations'
        }),
        harmless=frozenset(), refused=frozenset(),
    ),
    'heterogeneity_solve': dict(honoured=frozenset({'truncation_horizon'}), harmless=frozenset(), refused=frozenset()),
    'heterogeneity_simulate': dict(
        honoured=frozenset({'irf', 'periods', 'irf_shocks', 'relative_irf', 'drop', 'irf_shock_alone'}),
        harmless=frozenset({'nograph', 'nodisplay', 'graph_format', 'TeX', 'impulse_responses.plot_threshold', 'noprint'}), refused=frozenset(),
    ),
    # the Markov-switching SBVARs: pydyn/ms_sbvar, docs/MS_SBVAR.md.  In SPECS each option is honoured, or without effect as in Dynare (NO_EFFECT)
    'markov_switching': dict(
        honoured=frozenset({'ms.chain', 'ms.duration', 'ms.number_of_lags', 'ms.number_of_regimes', 'ms.parameters', 'ms.restrictions'}),
        harmless=frozenset(), refused=frozenset(),
    ),
    'svar': dict(honoured=frozenset({'ms.chain', 'ms.coefficients', 'ms.equations', 'ms.variances'}), harmless=frozenset(), refused=frozenset()),
    'sbvar': dict(
        honoured=frozenset({
            'datafile', 'forecast', 'ms.aband', 'ms.alpha', 'ms.apband', 'ms.bayesian_prior', 'ms.beta', 'ms.cms', 'ms.cnum',
            'ms.coefficients_prior_hyperparameters', 'ms.contemp_reduced_form', 'ms.cross_restrictions', 'ms.data', 'ms.dummy_obs', 'ms.eq_cms',
            'ms.eq_ms', 'ms.final_subperiod', 'ms.final_year', 'ms.flat_prior', 'ms.foreband', 'ms.freq', 'ms.gsig2_lmdm', 'ms.indxap',
            'ms.indxestima', 'ms.indxfore', 'ms.indxgdls', 'ms.indxgforehat', 'ms.indxgimfhat', 'ms.indximf', 'ms.indxovr', 'ms.indxparr',
            'ms.indxscalesstates', 'ms.initial_subperiod', 'ms.initial_year', 'ms.ncms', 'ms.ncsk', 'ms.ninv', 'ms.nlags', 'ms.nstates', 'ms.nstd',
            'ms.q_diag', 'ms.real_pseudo_forecast', 'ms.restriction_fname', 'ms.tlindx', 'ms.tlnumber', 'ms.vlist', 'ms.vlistlog', 'ms.vlistper'
        }),
        harmless=frozenset(), refused=frozenset(),
    ),
    'ms_sbvar_estimation': dict(
        honoured=frozenset({
            'datafile', 'ms.alpha', 'ms.bayesian_prior', 'ms.beta', 'ms.coefficients_prior_hyperparameters', 'ms.contemp_reduced_form',
            'ms.convergence_ending_value', 'ms.convergence_increment_value', 'ms.convergence_starting_value', 'ms.create_init',
            'ms.cross_restrictions', 'ms.file_tag', 'ms.final_subperiod', 'ms.final_year', 'ms.freq', 'ms.function_convergence_criterion',
            'ms.gsig2_lmdm', 'ms.initial_subperiod', 'ms.initial_year', 'ms.max_block_iterations', 'ms.max_iterations_increment_value',
            'ms.max_iterations_starting_value', 'ms.max_number_of_stages', 'ms.max_repeated_optimization_runs', 'ms.nlags',
            'ms.number_of_large_perturbations', 'ms.number_of_posterior_draws_after_perturbation', 'ms.number_of_small_perturbations',
            'ms.output_file_tag', 'ms.parameter_convergence_criterion', 'ms.random_function_convergence_criterion',
            'ms.random_parameter_convergence_criterion', 'ms.specification', 'xls_range', 'xls_sheet'
        }),
        harmless=frozenset(), refused=frozenset(),
    ),
    'ms_sbvar_simulation': dict(
        honoured=frozenset({'ms.adaptive_mh_draws', 'ms.drop', 'ms.file_tag', 'ms.mh_replic', 'ms.output_file_tag', 'ms.save_draws', 'ms.thinning_factor'}),
        harmless=frozenset(), refused=frozenset(),
    ),
    'ms_sbvar_compute_mdd': dict(
        honoured=frozenset({
            'ms.file_tag', 'ms.output_file_tag', 'ms.proposal_draws', 'ms.proposal_lower_bound', 'ms.proposal_type', 'ms.proposal_upper_bound',
            'ms.simulation_file_tag', 'ms.use_mean_center'
        }),
        harmless=frozenset(), refused=frozenset(),
    ),
    'ms_sbvar_compute_probabilities': dict(
        honoured=frozenset({'ms.file_tag', 'ms.filtered_probabilities', 'ms.output_file_tag', 'ms.real_time_smoothed_probabilities'}),
        harmless=frozenset(), refused=frozenset(),
    ),
    'ms_sbvar_irf': dict(
        honoured=frozenset({
            'median', 'ms.file_tag', 'ms.filtered_probabilities', 'ms.horizon', 'ms.median', 'ms.output_file_tag', 'ms.parameter_uncertainty',
            'ms.percentiles', 'ms.regime', 'ms.regimes', 'ms.shock_draws', 'ms.shocks_per_parameter', 'ms.simulation_file_tag', 'ms.thinning_factor'
        }),
        harmless=frozenset(), refused=frozenset({'ms.free_parameters'}),
    ),
    'ms_sbvar_forecast': dict(
        honoured=frozenset({
            'median', 'ms.file_tag', 'ms.forecast_data_obs', 'ms.horizon', 'ms.median', 'ms.output_file_tag', 'ms.parameter_uncertainty',
            'ms.percentiles', 'ms.regime', 'ms.regimes', 'ms.shock_draws', 'ms.shocks_per_parameter', 'ms.simulation_file_tag', 'ms.thinning_factor'
        }),
        harmless=frozenset(), refused=frozenset({'ms.free_parameters'}),
    ),
    'ms_sbvar_variance_decomposition': dict(
        honoured=frozenset({
            'ms.error_bands', 'ms.file_tag', 'ms.filtered_probabilities', 'ms.horizon', 'ms.output_file_tag', 'ms.parameter_uncertainty',
            'ms.percentiles', 'ms.regime', 'ms.regimes', 'ms.shock_draws', 'ms.shocks_per_parameter', 'ms.simulation_file_tag', 'ms.thinning_factor'
        }),
        harmless=frozenset(), refused=frozenset({'ms.free_parameters'}),
    ),
    'irf_calibration': dict(
        honoured=frozenset({
            'relative_irf'
        }),
        harmless=frozenset(),
        refused=frozenset(),
    ),
    'smoother_2_histval': dict(
        honoured=frozenset({
            'invars', 'outfile', 'outvars', 'period'
        }),
        harmless=frozenset(),
        refused=frozenset(),
    ),
    'extended_path': dict(
        honoured=frozenset({
            'ep.periods', 'ep.stochastic.IntegrationAlgorithm', 'ep.stochastic.algo',
            'ep.stochastic.hybrid_order', 'ep.stochastic.order', 'ep.stochastic.quadrature.nodes',
            'ep.use_first_order_solution_as_initial_guess', 'lmmcp.status', 'periods'
        }),
        harmless=frozenset(),
        refused=frozenset(),
    ),
    'perfect_foresight_setup': dict(
        honoured=frozenset({
            'datafile', 'periods', 'simul.endval_steady', 'simul.endval_steady_nocheck',
            'simul.first_simulation_period', 'simul.last_simulation_period'
        }),
        harmless=frozenset(),
        refused=frozenset(),
    ),
    'perfect_foresight_solver': dict(
        honoured=frozenset({
            'dynatol.f', 'dynatol.x', 'endogenous_terminal_period', 'linear_approximation', 'lmmcp.status',
            'markowitz', 'minimal_solving_periods', 'no_homotopy', 'simul.allow_nonfinite_values',
            'simul.homotopy_exclude_varexo', 'simul.homotopy_initial_step_size',
            'simul.homotopy_linearization_fallback', 'simul.homotopy_marginal_linearization_fallback',
            'simul.homotopy_max_completion_share', 'simul.homotopy_min_step_size',
            'simul.homotopy_step_size_increase_success_count', 'simul.maxit', 'simul.robust_lin_solve',
            'simul.steady_markowitz', 'simul.steady_maxit', 'simul.steady_solve_algo', 'simul.steady_tolf',
            'simul.steady_tolx', 'solve_algo', 'stack_solve_algo', 'simul.block_diagonal_lu_maxlu', 'simul.block_diagonal_lu_nlu',
            'simul.block_diagonal_lu_nperiods', 'simul.block_diagonal_lu_relu', 'simul.gmres_restart', 'simul.iter_maxit',
            'simul.iter_tol', 'simul.preconditioner', 'simul.check_jacobian_singularity'
        }),
        harmless=frozenset({
            'noprint'
        }),
        refused=frozenset(),
    ),
    'perfect_foresight_with_expectation_errors_setup': dict(
        honoured=frozenset({
            'datafile', 'periods', 'simul.endval_steady_nocheck', 'simul.first_simulation_period',
            'simul.last_simulation_period'
        }),
        harmless=frozenset(),
        refused=frozenset(),
    ),
    'perfect_foresight_with_expectation_errors_solver': dict(
        honoured=frozenset({
            'dynatol.f', 'dynatol.x', 'endogenous_terminal_period', 'linear_approximation', 'lmmcp.status',
            'markowitz', 'minimal_solving_periods', 'no_homotopy', 'pfwee.constant_simulation_length',
            'simul.allow_nonfinite_values', 'simul.homotopy_exclude_varexo',
            'simul.homotopy_initial_step_size', 'simul.homotopy_linearization_fallback',
            'simul.homotopy_marginal_linearization_fallback', 'simul.homotopy_max_completion_share',
            'simul.homotopy_min_step_size', 'simul.homotopy_step_size_increase_success_count', 'simul.maxit',
            'simul.robust_lin_solve', 'simul.steady_markowitz', 'simul.steady_maxit',
            'simul.steady_solve_algo', 'simul.steady_tolf', 'simul.steady_tolx', 'solve_algo',
            'stack_solve_algo',
            # the iterative linear solvers of stack_solve_algo 2/3 and their preconditioners: the same pydyn.iter_solve.lin_solve as
            # perfect_foresight_solver runs (every period's stacked problem goes through _Sim.core), so they are honoured, not harmless
            'simul.block_diagonal_lu_maxlu', 'simul.block_diagonal_lu_nlu', 'simul.block_diagonal_lu_nperiods',
            'simul.block_diagonal_lu_relu', 'simul.gmres_restart', 'simul.iter_maxit', 'simul.iter_tol', 'simul.preconditioner'
        }),
        harmless=frozenset({
            'noprint'
        }),
        refused=frozenset({
            'simul.check_jacobian_singularity'
        }),
    ),
    'initval_file': dict(
        honoured=frozenset({
            'datafile', 'filename', 'first_obs', 'first_simulation_period', 'last_obs',
            'last_simulation_period', 'nobs', 'series'
        }),
        harmless=frozenset(),
        refused=frozenset(),
    ),
    'histval_file': dict(
        honoured=frozenset({
            'datafile', 'filename', 'first_obs', 'first_simulation_period', 'last_obs', 'series'
        }),
        harmless=frozenset(),
        refused=frozenset(),
    ),
    'model_info': dict(
        honoured=frozenset(),
        harmless=frozenset({
            'block_dynamic', 'block_static', 'incidence'
        }),
        refused=frozenset(),
    ),
    'resid': dict(
        honoured=frozenset(),
        harmless=frozenset({
            'steady.non_zero'
        }),
        refused=frozenset(),
    ),
    'occbin_write_regimes_xls': dict(
        honoured=frozenset(),
        harmless=frozenset({
            'write_regimes.filename', 'write_regimes.periods', 'write_regimes.type'
        }),
        refused=frozenset(),
    ),
}


#: why a refused option is refused (first matching prefix; the default says it is not implemented)
REFUSAL_REASONS = (
    ('ms.free_parameters', 'no code of Dynare 7.2 reads it: Dynare goes on with the estimated parameters without a word'),
    ("irf_opt.", "generalised impulse responses (EM / analytical GIRF) are not implemented"),
    ("shock_decomp.", "this realtime shock decomposition option is not implemented"),
)


#: options refused unless their value is one that cannot change the result: key -> predicate on the preprocessor's value
def _num(value):
    try:
        return float(str(value).strip())
    except ValueError:
        return None


def _at_most(limit):
    return lambda value: _num(value) is not None and _num(value) <= limit


def _at_least(limit):
    return lambda value: _num(value) is not None and _num(value) >= limit


#: Dynare's defaults (matlab/default_option_values.m).  A looser tolerance (or fewer iterations) changes the stored
#: solution: decision_rules/first_order/walsh.mod shows cycle reduction at dr_cycle_reduction_tol=1e-1 differing from QZ.
#: At the default or tighter, Dynare's own cycle and logarithmic reduction agree with QZ to 4e-15 (checked under Octave on a
#: small New Keynesian model), so the algorithm choice is harmless there.
VALUE_OK = {
    "dr_cycle_reduction_tol": _at_most(1e-7), "dr_cycle_reduction_maxiter": _at_least(100),
    "dr_logarithmic_reduction_tol": _at_most(1e-12), "dr_logarithmic_reduction_maxiter": _at_least(100),
}
#: lyapunov=fixed_point at its default tolerance (1e-10) differs from the doubling algorithm by 1.6e-8 relative in the smoothed
#: variables (Octave, tests above 1e-8): it was refused until pass rf5, which ports it with its persistent warm start
#: (pydyn.kalman.lyapunov_symm_fp; moved to honoured below).  doubling and square_root_solver agree with pydyn to 6e-13
#: (est_conv model, lik_init default); they are now ported too (Octave-exact: disclyap_fast, SLICOT SB03OD), see below.
_ALWAYS_REFUSED = ()
for _spec in SPECS.values():
    for _k in _ALWAYS_REFUSED:
        if _k in _spec["harmless"]:
            _spec["harmless"] = _spec["harmless"] - {_k}
            _spec["refused"] = _spec["refused"] | {_k}
for _spec in SPECS.values():                 # these were classified harmless as algorithm tuning: only so at the default or tighter
    for _k in VALUE_OK:
        if _k in _spec["harmless"]:
            _spec["harmless"] = _spec["harmless"] - {_k}
            _spec["refused"] = _spec["refused"] | {_k}


for _k in ("dr_cycle_reduction", "dr_cycle_reduction_tol", "dr_cycle_reduction_maxiter", "dr_logarithmic_reduction",
           "dr_logarithmic_reduction_tol", "dr_logarithmic_reduction_maxiter"):
    # stoch_simul, estimation and osr solve with Dynare's cycle / logarithmic reduction (pydyn.reduction; Jacob, 15 Dec) and
    # ramsey_policy runs stoch_simul's solver; discretionary_policy_1.m replaces dyn_first_order_solver.m, so Dynare ignores them
    for _st in ("stoch_simul", "estimation", "osr", "ramsey_policy"):
        if _st in SPECS:
            _spec = SPECS[_st]
            for _c in ("harmless", "refused"):
                _spec[_c] = _spec[_c] - {_k}
            _spec["honoured"] = _spec["honoured"] | {_k}
    if "discretionary_policy" in SPECS:
        _spec = SPECS["discretionary_policy"]
        for _c in ("honoured", "refused"):
            _spec[_c] = _spec[_c] - {_k}
        _spec["harmless"] = _spec["harmless"] | {_k}


#: statements that solve the model with whatever ``options_.dr_*_reduction*`` an earlier ``stoch_simul`` left behind
#: (empty since the reductions are honoured: estimation and osr solve with them, ramsey_policy goes through stoch_simul, and
#: discretionary_policy_1 replaces dyn_first_order_solver, so Dynare ignores dr= there)
_SOLVING_WITH_QZ = ()


def persisted_reduction_refusal(statement, get):
    """Message (or None) when options_ still holds ``dr=cycle_reduction``/``logarithmic_reduction`` settings of an earlier
    statement that make Dynare's solution of this ``statement`` differ from pydyn's QZ one (looser tolerance or fewer iterations
    than Dynare's defaults).  ``get(name)`` reads options_."""
    if statement not in _SOLVING_WITH_QZ:
        return None
    for kind in ("cycle", "logarithmic"):
        if not get(f"dr_{kind}_reduction"):
            continue
        for key in (f"dr_{kind}_reduction_tol", f"dr_{kind}_reduction_maxiter"):
            v = get(key)
            if v is not None and not VALUE_OK[key](v):
                return (f"options_.{key} = {v} (left by an earlier stoch_simul with dr={kind}_reduction) is looser than Dynare's "
                        f"default and Dynare's {statement} would solve with it; pydyn solves with QZ here and refuses rather than "
                        "differ")
    return None


def _reason(key):
    for prefix, why in REFUSAL_REASONS:
        if key.startswith(prefix):
            return why
    return "pydyn does not implement it"


#: options in SPECS that are pydyn's own: Dynare's grammar does not have them
PYDYN_OWN = {"heterogeneity_simulate": frozenset({"irf_shock_alone"})}


def classify(statement, key):
    """``'honoured'``, ``'harmless'`` or ``'refused'`` for option ``key`` of ``statement`` (None: statement not in SPECS)."""
    spec = SPECS.get(statement)
    if spec is None:
        return None
    if key in spec["honoured"]:
        return "honoured"
    if key in spec["harmless"] or any(key.startswith(p) for p in HARMLESS_PREFIXES):
        return "harmless"
    return "refused"


def refused_options(statement, options):
    """[(option, reason)] for the options of ``statement`` that pydyn does not act on (empty for a statement not in SPECS)."""
    out = []
    for key, value in (options or {}).items():
        if classify(statement, key) == "refused" and not (key in VALUE_OK and VALUE_OK[key](value)):
            known = key in SPECS[statement]["refused"]
            why = "not an option of this statement in Dynare 7.2"
            if key in VALUE_OK:
                why = ("pydyn solves with QZ; a value looser than Dynare's default would make Dynare's stored solution "
                       "differ from it")
            elif known:
                why = _reason(key)
            out.append((key, why))
    return out


#: options that Dynare 7.2's preprocessor writes into options_ and that change nothing there: {(statement, option): reason}
NO_EFFECT = {
    ("heterogeneity_simulate", "drop"): "simulate_stochastic_shocks.m starts the path from truncation_horizon - 1 earlier shocks and drops nothing",
    ("calib_smoother", "updated_covariance"): "none of its filters and smoothers reads options_.updated_covariance",
    ("estimation", "updated_covariance"): "only +gsa/run.m names options_.updated_covariance; no filter or smoother reads it",
    ("shock_decomposition", "updated_covariance"): "none of its filters and smoothers reads options_.updated_covariance",
    ("estimation", "noconstant"): "dynare_estimation_init.m sets options_.noconstant = 0 on every path",
    ("sensitivity", "updated_covariance"): "none of its filters and smoothers reads options_.updated_covariance",
    ("sensitivity", "forecasts.conf_sig"): "no code of matlab/+gsa reads options_gsa.forecasts.conf_sig",
    ("sensitivity", "mh_conf_sig"): "map_calibration.m reads options_.mh_conf_sig, not the option of the command",
    ("sensitivity", "analytic_derivation"): "no code of matlab/+gsa reads it",
    ("sensitivity", "analytic_derivation_mode"): "no code of matlab/+gsa reads it",
    ("markov_switching", "ms.parameters"): "Dynare has no estimation of Markov-switching DSGE models; the preprocessor reads the option and "
                                           "writes nothing",
    ("markov_switching", "ms.number_of_lags"): "Dynare has no estimation of Markov-switching DSGE models; the preprocessor reads the option and "
                                               "writes nothing",
    ("ms_sbvar_irf", "median"): "median=number goes to options_.median, which no code of matlab/ms-sbvar reads; write median without a value",
    ("ms_sbvar_forecast", "median"): "median=number goes to options_.median, which no code of matlab/ms-sbvar reads; write median without a value",
    **{("sbvar", "ms." + k): "no code of matlab/ms-sbvar reads it for this command" for k in (
        "aband", "alpha", "apband", "beta", "cnum", "data", "flat_prior", "foreband", "gsig2_lmdm", "indxap", "indxfore", "indximf", "indxovr",
        "indxparr", "indxscalesstates", "ninv", "nstates", "nstd", "q_diag", "vlistper")},
    ("sbvar", "ms.vlist"): "msstart_setup.m sets it to all observed variables",
    **{("sbvar", "ms." + k): "msstart2.m sets the number of conditions on the forecasts to 0" for k in ("eq_cms", "eq_ms", "indxgdls", "ncms", "tlindx",
                                                                                                       "tlnumber")},
}


#: options that do less in Dynare 7.2 (and in pydyn) than their name says: {(statement, option): message}
LITTLE_EFFECT = {
    ("estimation", "partial_information"): "estimation(partial_information): Dynare 7.2 computes the likelihood of the model under full information; "
                                           "the option only turns the classical smoother off.  pydyn does the same",
    ("osr", "partial_information"): "osr(partial_information): Dynare 7.2 computes the loss of the model under full information; only the stoch_simul "
                                    "at the end uses partial information.  pydyn does the same",
}


def no_effect(statement, options, replicate=False):
    """Messages about the options of the statement that have no effect in Dynare 7.2 (nor in pydyn), or less than their name says."""
    on = {k for k, v in (options or {}).items() if str(v).lower() not in ("false", "0")}
    return [LITTLE_EFFECT[statement, k] for k in sorted(on) if (statement, k) in LITTLE_EFFECT] + [f"{statement}({k}): the option has no effect in Dynare 7.2 ({NO_EFFECT[statement, k]}), nor in pydyn"
            for k, v in (options or {}).items() if (statement, k) in NO_EFFECT and str(v).lower() not in ("false", "0")
            and not (statement == "occbin_setup" and not replicate)]


def check_statement(statement, options):
    """Message that refuses the statement because of its options (None: all of them are acted on)."""
    bad = refused_options(statement, options)
    if not bad:
        return None
    return ("pydyn does not act on " + ", ".join(f"{k} ({why})" for k, why in bad)
            + f"; the {statement} statement is refused rather than run without it")


def warn_model(model):
    """Plain API: warn (once per model) about the refused options of the statements of the .mod file."""
    from .options import warn_once
    bad = {}
    for st in getattr(model, "statements", ()) or ():
        for key, why in refused_options(st.get("statementName"), st.get("options")):
            bad.setdefault(st["statementName"], set()).add(key)
    for name, keys in sorted(bad.items()):
        warn_once(model, f"pydyn does not act on these {name} options of the .mod file: {', '.join(sorted(keys))} "
                         "(pydyn.dynare() refuses the statement)", stacklevel=4)
    return bad


def _promote(statement, keys):
    """Options pydyn now acts on: refused -> honoured."""
    spec = SPECS[statement]
    ks = frozenset(keys)
    assert ks <= spec["refused"], ks - spec["refused"]
    spec["refused"] = spec["refused"] - ks
    spec["honoured"] = spec["honoured"] | ks


for _k in ("lyapunov_fp", "lyapunov_fixed_point_tol",       # pydyn.kalman.lyapunov_symm_fp: Dynare's persistent warm start
           "lyapunov_db", "lyapunov_doubling_tol",             # pydyn.kalman.lyapunov_solver: disclyap_fast's doubling
           "lyapunov_srs"):                                     # dlyapchol (SLICOT SB03OD)
    _spec = SPECS["estimation"]
    _spec["harmless"] = _spec["harmless"] - {_k}
    _spec["honoured"] = _spec["honoured"] | {_k}
_promote("estimation", ["selected_variables_only", "fast_kalman_filter", "conditional_likelihood.status"])
_promote("perfect_foresight_with_expectation_errors_solver", ["simul.check_jacobian_singularity"])
#: the options of the nonlinear filters (pydyn.nonlinear_estimation acts on them or refuses the value with its reason)
_promote("estimation", sorted(k for k in SPECS["estimation"]["refused"] if k.startswith("particle.")))
# the OccBin particle filter's options and those of the posterior importance sampling: Dynare's occbin.setup.m does not copy them into
# options_.occbin (ppf-setup-not-copied), so there the statement changes nothing; pydyn copies them unless the bug is reproduced
_NOT_COPIED = [k for k in SPECS["occbin_setup"]["refused"]] + ["filter.particle.status", "filter.init_periods_using_particles"]
NO_EFFECT.update({("occbin_setup", k): "occbin.setup does not copy it into options_.occbin; write the MATLAB line "
                  f"options_.occbin.{k} = ...; instead" for k in _NOT_COPIED})
for _name, _k in NO_EFFECT:                    # accepted, with a warning (no_effect)
    if _k in SPECS[_name]["refused"]:
        _promote(_name, [_k])


# ------------------------------------------------------------------------------------------------ method_of_moments
#: manual names of the options of ``method_of_moments`` -> the fields of options_mom_ the preprocessor writes (DynareBison.yy)
MOM_OPTION_FIELDS = {
    **{k: k for k in (
        "add_tiny_number_to_cholesky", "additional_optimizer_steps", "aim_solver", "cova_compute", "datafile", "dirname",
        "dr_cycle_reduction_maxiter", "dr_cycle_reduction_tol", "dr_logarithmic_reduction_maxiter", "dr_logarithmic_reduction_tol", "drop",
        "first_obs", "graph_format", "hp_filter", "huge_number", "k_order_solver", "load_mh_file", "load_results_after_load_mh", "logdata",
        "lyapunov_complex_threshold", "lyapunov_doubling_tol", "lyapunov_fixed_point_tol", "mh_conf_sig", "mh_drop", "mh_init_scale_factor",
        "mh_jscale", "mh_posterior_mode_estimation", "mh_recover", "mh_replic", "mode_compute", "mode_file", "nobs", "nodiagnostic",
        "nodisplay", "nograph", "noprint", "one_sided_hp_filter", "order", "plot_priors", "posterior_max_subsample_draws", "prefilter",
        "prior_trunc", "pruning", "qz_criterium", "qz_zero_threshold", "relative_irf", "replic", "schur_vec_tol", "silent_optimizer",
        "sub_draws", "xls_range", "xls_sheet")},
    **{k: "mom." + k for k in ("analytic_jacobian", "analytic_standard_errors", "bartlett_kernel_lag", "bounded_shock_support", "burnin",
                               "mom_method", "penalized_estimator", "se_tolx", "seed", "simulation_method", "simulation_multiple", "verbose",
                               "weighting_matrix", "weighting_matrix_scaling_factor")},
    "irf_matching_file": "mom.irf_matching_file.name", "bandpass_filter": "bandpass.passband",
    "brooks_gelman_plotrows": "convergence.brooksgelman.plotrows", "geweke_interval": "convergence.geweke.geweke_interval",
    "taper_steps": "convergence.geweke.taper_steps", "raftery_lewis_diagnostics": "convergence.rafterylewis.indicator",
    "raftery_lewis_qrs": "convergence.rafterylewis.qrs", "mcmc_jumping_covariance": "MCMC_jumping_covariance",
    "mh_initialize_from_previous_mcmc": "mh_initialize_from_previous_mcmc.status",
    "mh_initialize_from_previous_mcmc_directory": "mh_initialize_from_previous_mcmc.directory",
    "mh_initialize_from_previous_mcmc_prior": "mh_initialize_from_previous_mcmc.prior",
    "mh_initialize_from_previous_mcmc_record": "mh_initialize_from_previous_mcmc.record", "mh_nblocks": "mh_nblck",
    "mh_tune_guess": "mh_tune_jscale.guess", "mh_tune_jscale": "mh_tune_jscale.target", "mode_check": "mode_check.status",
    "mode_check_neighbourhood_size": "mode_check.neighbourhood_size", "mode_check_number_of_points": "mode_check.number_of_points",
    "mode_check_symmetric_plots": "mode_check.symmetric_plots", "optim": "optim_opt", "posterior_sampler_options":
    "posterior_sampler_options.sampling_opt", "posterior_sampling_method": "posterior_sampler_options.posterior_sampling_method", "tex": "TeX",
    "no_posterior_kernel_density": "estimation.moments_posterior_density.indicator",
    "use_penalized_objective_for_hessian": "hessian.use_penalized_objective",
}
SPECS["method_of_moments"] = dict(
    honoured=frozenset(MOM_OPTION_FIELDS.values()) | {"mh_tune_jscale.status", "bandpass.indicator", "dr_cycle_reduction",
                                                      "dr_logarithmic_reduction", "lyapunov_db", "lyapunov_fp", "lyapunov_srs"},
    harmless=frozenset(), refused=frozenset())
#: lyapunov= / dr= of the command -> the flag set
_MOM_CHOICES = {"lyapunov": {"doubling": "lyapunov_db", "fixed_point": "lyapunov_fp", "square_root_solver": "lyapunov_srs", "default": None},
                "dr": {"cycle_reduction": "dr_cycle_reduction", "logarithmic_reduction": "dr_logarithmic_reduction", "default": None}}


#: options of method_of_moments that mom/default_option_mom_values.m or run.m also take from options_
_MOM_FROM_OPTIONS = frozenset({"xls_sheet", "xls_range", "bandpass.indicator"})


def mom_unread_lines(written, optimizers=()):
    """The message about ``options_.x = ...`` lines of the file that name an option of method_of_moments, which reads it from the
    statement only (mom.run starts from options_mom_, not from options_); None if there is none."""
    names = set(MOM_OPTION_FIELDS.values()) | SPECS["method_of_moments"]["honoured"]
    taken = _MOM_FROM_OPTIONS | ({"mh_jscale"} if 6 in optimizers else set())
    given = [k for k in written if (k in names or k.startswith("mom.")) and k not in taken]
    if not given:
        return None
    return ("method_of_moments: " + ", ".join("options_." + k for k in given) + ": no effect in Dynare 7.2 or in pydyn: these "
            "settings are taken from the statement's own options only")


def mom_option_names(mom_method, options):
    """The options of ``method_of_moments`` with the manual's names as the preprocessor's JSON holds them (for
    ``Results.method_of_moments``)."""
    out = {"mom.mom_method": str(mom_method).upper()}
    for k, v in options.items():
        if k in _MOM_CHOICES:
            if v not in _MOM_CHOICES[k]:
                raise ValueError(f"method_of_moments: {k}={v!r} (one of {', '.join(_MOM_CHOICES[k])})")
            if _MOM_CHOICES[k][v]:
                out[_MOM_CHOICES[k][v]] = True
            continue
        field = MOM_OPTION_FIELDS.get(k, k if k in SPECS["method_of_moments"]["honoured"] else None)
        if field is None:
            raise ValueError(f"method_of_moments has no option {k!r}")
        if k == "bandpass_filter":
            out["bandpass.indicator"] = True
        if k == "mh_tune_jscale":
            out["mh_tune_jscale.status"] = bool(v)
            if v is True or not v:
                continue
        if k == "no_posterior_kernel_density":
            v = not v
        if k == "weighting_matrix" and isinstance(v, str):
            v = [v]
        out[field] = v
    return out


#: options of method_of_moments by the estimator that reads them (default_option_mom_values.m, run.m and objective_function.m); Dynare 7.2
#: drops the others without a word
_MOM_GMM_SMM = frozenset({"mom.bartlett_kernel_lag", "mom.se_tolx", "mom.weighting_matrix", "mom.weighting_matrix_scaling_factor", "datafile",
                          "first_obs", "nobs", "prefilter", "xls_sheet", "xls_range"})
_MOM_SMM = frozenset({"mom.burnin", "mom.bounded_shock_support", "mom.simulation_multiple", "mom.seed"})
_MOM_IRF = frozenset({"add_tiny_number_to_cholesky", "drop", "relative_irf", "replic", "mom.simulation_method", "mom.irf_matching_file.name"})
#: of the posterior sampling: read only with priors and mh_replic > 0 (or load_mh_file)
_MOM_MCMC = frozenset({
    "mh_nblck", "mh_drop", "mh_conf_sig", "mh_jscale", "mh_init_scale_factor", "mh_recover", "MCMC_jumping_covariance", "sub_draws",
    "posterior_max_subsample_draws", "posterior_sampler_options.posterior_sampling_method", "posterior_sampler_options.sampling_opt",
    "mh_tune_jscale.status", "mh_tune_jscale.target", "mh_tune_jscale.guess", "nodiagnostic", "convergence.geweke.taper_steps",
    "convergence.geweke.geweke_interval", "convergence.rafterylewis.indicator", "convergence.rafterylewis.qrs",
    "convergence.brooksgelman.plotrows", "mh_initialize_from_previous_mcmc.status", "mh_initialize_from_previous_mcmc.directory",
    "mh_initialize_from_previous_mcmc.prior", "mh_initialize_from_previous_mcmc.record", "load_results_after_load_mh",
    "estimation.moments_posterior_density.indicator"})
#: of a Bayesian estimation with or without sampling (mh_replic is left out: the command has its own message)
_MOM_BAYES = frozenset({"plot_priors", "prior_trunc", "mh_posterior_mode_estimation", "load_mh_file"})


def mom_no_effect(given, method, order, bayesian, mcmc, cova_compute, common_draws, optimizers=()):
    """Messages about the options of a ``method_of_moments`` statement (``given``: their fields of options_mom_) that Dynare 7.2, and
    pydyn, do not read for this estimator.  The names are those of the .mod file."""
    names = {v: k for k, v in MOM_OPTION_FIELDS.items() if k != "mh_tune_jscale"}
    names["mh_tune_jscale.status"] = names["mh_tune_jscale.target"] = "mh_tune_jscale"
    given = set(given)
    groups = []
    if method == "IRF_MATCHING":
        ignored = given & (_MOM_GMM_SMM | _MOM_SMM)
        if order > 1 and common_draws:                        # the seed of the one set of draws that pydyn's objective uses
            ignored -= {"mom.seed"}
        groups.append((ignored, f"mom_method={method} does not use it"))
        if order == 1:
            groups.append((given & {"drop", "replic"}, "at order 1 the impulse responses are not simulated"))
    else:
        unused = _MOM_IRF | (_MOM_SMM if method == "GMM" else frozenset())
        groups.append((given & unused, f"mom_method={method} does not use it"))
    groups.append((given & {"logdata"}, "the data are used as they are: there is no loglinear option to take logs for"))
    if not bayesian:
        groups.append((given & (_MOM_MCMC | _MOM_BAYES), "there are no priors"))
    elif not mcmc:
        idle = given & _MOM_MCMC
        if 6 in optimizers:
            idle -= {"mh_jscale"}
        groups.append((idle, "there is no posterior sampling (mh_replic=0)"))
    else:                                                      # sub-options of a switch that is not given
        for switch, keys, why in (
                ("mh_tune_jscale.status", ("mh_tune_jscale.guess",), "mh_tune_jscale is not given"),
                ("mh_initialize_from_previous_mcmc.status", tuple(f"mh_initialize_from_previous_mcmc.{k}" for k in
                                                                  ("directory", "prior", "record")),
                 "mh_initialize_from_previous_mcmc is not given"),
                ("load_mh_file", ("load_results_after_load_mh",), "load_mh_file is not given")):
            if switch not in given:
                groups.append((given & set(keys), why))
    if method != "IRF_MATCHING" and not cova_compute and not mcmc:
        groups.append((given & {"cova_compute"}, "the standard errors of GMM and SMM are computed all the same"))
    return [f"method_of_moments({', '.join(sorted(names.get(k, k) for k in keys))}): no effect in Dynare 7.2 or in pydyn: {why}"
            for keys, why in groups if keys]


#: blocks that no code of matlab/+mom reads
MOM_UNUSED_BLOCKS = ("filter_initial_state", "heteroskedastic_shocks")
