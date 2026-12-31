# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""The Dynare 7.2 bugs that pydyn corrects, and the warning that tells a user their run reaches one.

Every place where pydyn's behaviour depends on ``replicate_dynare_bugs`` is written ``if dynare_bug("<id>", replicate):``.
:func:`dynare_bug` returns ``replicate`` unchanged and, as a side effect, emits a :class:`DynareBugWarning` that names the
bug, points to its section of docs/DYNARE_BUGS.md and says which behaviour the run is using and how to get the other one.  The call sits
where the buggy and the corrected paths differ for the input at hand, and a bug warns at most once per run (one
``pydyn.dynare()`` run, or one top-level call of a function such as ``pydyn.smoother.smooth``).

Silence it with ``warnings.filterwarnings("ignore", category=pydyn.DynareBugWarning)``.
"""
from __future__ import annotations

import contextlib
import contextvars
import os
import sys
import warnings
from typing import NamedTuple

__all__ = ["DynareBugWarning", "BUGS", "Bug", "dynare_bug", "run_scope", "scoped", "Run", "message"]


class DynareBugWarning(UserWarning):
    """The run reaches a believed bug of Dynare 7.2 that pydyn corrects (or, with ``replicate_dynare_bugs=True``, reproduces)."""


class Bug(NamedTuple):
    id: str
    title: str          # one line
    anchor: str         # anchor in docs/DYNARE_BUGS.md (``<a id="...">``)
    api: str = ""       # function-level way to switch, if one exists
    noted: bool = False  # recorded only: no corrected path, no replicate switch, never warns (no call site)


def _b(id, title, api="", noted=False):
    return Bug(id, title, "dynare-bug-" + id, api, noted)


_LIST = [
    _b("date-unary-shift-changes-operand",
       "+d and -d of a dates object (dates/uplus.m, uminus.m) move d itself, and everything that holds the same object, not only the "
       "result"),
    _b("occbin-decomposition-reloads-datafile",
       "occbin.shock_decomposition loads the data file again, for a variable T (shock_decomposition.m, line 105: load(options_.datafile, "
       "'T')), and stops unless it is a .mat file; pydyn goes on, without a switch",
       noted=True),
    _b("occbin-posterior-forecast-horizon",
       "forecasts of an OccBin model from the draws of a chain (prior_posterior_statistics_core.m): the horizon is always 8 (another one "
       "stops the run), the start is off by the steady state, and the steady state is added a second time to the forecasts"),
    _b("occbin-conditional-forecast-estimated-parameters",
       "conditional_forecast at estimated parameters of a model with occbin_constraints: conditional_forecasts/run.m calls DsgeSmoother.m "
       "without the regimes that it needs, and stops with an index out of bound; pydyn goes on, without a switch", noted=True),
    _b("occbin-forecast-partial-shocks",
       "occbin.forecast with replic = 0 after shocks(surprise) for only some of the model's shocks: forecast.m keeps their positions "
       "(options_.occbin.simul.exo_pos) and gives solver.m the paths of all shocks, which stops with a size mismatch; pydyn goes on, "
       "without a switch", noted=True),
    _b("occbin-window-cuts-guess",
       "occbin.solver with a guess of the regimes (init_regime) that ends after the window (check_ahead_periods): solve_one_constraint.m and "
       "solve_two_constraints.m cut the guess one period before its end and stop with error 312, although the solution exists"),
    _b("occbin-squeeze-needs-q2a",
       "occbin.squeeze_shock_decomposition reads options_.plot_shock_decomp.q2a, which nothing sets, without testing for it, and stops; with "
       "q2a as a struct it stops for a cell list of names; pydyn goes on, without a switch", noted=True),
    _b("dseries-assignment-renames-source",
       "ds{'v'} = c and ds.v = c (dseries/subsasgn.m) give the series c itself the name v"),
    _b("ident-one-parameter-first-row",
       "identification with one parameter: analysis.m sums a row vector to a single diag_chh, so ind_dREDUCEDFORM, "
       "norm_dREDUCEDFORM and si_dREDUCEDFORM keep the first row of the reduced form Jacobian only"),
    _b("ols-constant-rounded",
       "parse_ols_style_equation.m takes a number that multiplies a series to text with num2str and back: dyn_ols, sur, "
       "surgibbs, olsgibbs and the pooled estimators use it rounded to five significant digits (other numbers of the "
       "equation to the six of the preprocessor's JSON output)"),
    _b("gsa-negative-unstable-roots",
       "gsa/stability_mapping.m sorts the roots of a draw by value, not by modulus, when they are all real: with a negative "
       "explosive root an explosive draw is counted as indeterminacy"),
    _b("var-expectation-parameter-index",
       "var_expectation/update_parameters.m takes a parameter's index in M_.params as its value and drops the constant that "
       "multiplies it (and keeps one term where a variable has several): the reduced form weights of an expression with a "
       "parameter are wrong"),
    _b("osr-discount-factor-blocks-order-3",
       "a file with osr has the preprocessor's parameter optimal_policy_discount_factor, NaN until osr runs, and "
       "k_order_perturbation refuses any NaN parameter: every stoch_simul at order 3 or with k_order_solver before it fails "
       "(silently under noprint), although no equation of the model has the parameter"),
    _b("planner-objective-order2-wyu-kron",
       "evaluate_planner_objective.m at order 2 builds the cross term Wyu from kron(gu,gy) and kron(Gu,Gy) (u slow) next to "
       "Uy*gyu and Wy*Gyu (ghxu, y slow) and evaluates it on kron(yhat,u): with several shocks and several predetermined "
       "variables the cross terms of the conditional welfare are mixed up"),
    _b("planner-objective-det-shocks-empty-exo-simul",
       "evaluate_planner_objective.m's get_initial_state tests 'all(oo_.exo_simul(1,:)==0)' as soon as M_.det_shocks is non-empty, "
       "before it reads the deterministic shocks: with oo_.exo_simul empty (no simulation run) Octave stops with \"oo_(1,_): out "
       "of bound 0 (dimensions are 0x0)\" instead of using the shocks of period 1"),
    _b("osr-initial-check-vector-info",
       "osr/run.m tests the initial evaluation with 'if info~=0': osr.objective's info is a vector with info(3) = 0, so the "
       "print_info branch never runs and a model that cannot be solved at the initial values goes on with loss 1e8 through the "
       "optimiser, to stop only in the final stoch_simul"),
    _b("aim-code-to-info",
       "AIM_first_order_solver.m converts a failed AIM solution (aimcode 2-5) with convertAimCodeToInfo(aimCode), a variable that "
       "does not exist (the code is in aimcode): Octave stops with \"'aimCode' undefined\" instead of returning info 102-105"),
    _b("posterior-draw-qz-retry",
       "prior_posterior_statistics_core.m's retry with a looser qz_criterium after info 3/4 at a posterior draw calls "
       "compute_decision_rules without the steady state and stops ('endo_steady_state' undefined)"),
    _b("estimation-init-logged-steady-state",
       "calib_smoother, prior and a direct dynare_estimation_init call do not undo the steady state that stoch_simul(loglinear) "
       "logged: dynare_estimation_init.m solves the steady state from the logged values (and the flag stays set)"),
    _b("smoother-multivariate-diffuse",
       "the multivariate diffuse smoother (kalman_algo=3) drops terms of the backward recursion in diffuse periods with no "
       "observation or a zero F_inf", "pydyn.smoother.smooth(..., replicate_dynare_bugs=True)"),
    _b("smoother-univariate-uncertainty",
       "the univariate diffuse smoother keeps N_1 fixed in the diffuse phase, so the smoothed state uncertainty is wrong",
       "pydyn.smoother.smooth(..., replicate_dynare_bugs=True)"),
    _b("filter-initial-state",
       "filter_initial_state centres the smoothed period-0 state on T*a instead of the prescribed state a",
       "pydyn.smoother.smooth(..., replicate_dynare_bugs=True)"),
    _b("cycle-reduction-check",
       "dr=cycle_reduction: the mex always checks the residual (its fifth argument doubles as the check object) and reports "
       "error 403 on a converged iteration"),
    _b("dseries-plot-xticks",
       "plot of a dseries labels the integer x ticks with the first k dates whatever their positions"),
    _b("ep-first-order-guess-empty-qz-criterium",
       "extended_path with use_first_order_solution: when resol fails the Blanchard-Kahn counts and options_.qz_criterium is still "
       "empty (stoch_simul and check fill it), dyn_first_order_solver.m stops with '=: nonconformant arguments' instead of "
       "the Blanchard-Kahn message"),
    _b("ep-first-order-guess-noprint",
       "extended_path with use_first_order_solution and noprint: print_info is silent after a resol failure and the run goes on "
       "to stop in simult_ with '=: nonconformant arguments' instead of the Blanchard-Kahn message"),
    _b("tarb-gmhmaxlik-full-prior-vector",
       "TaRB with mode_compute=6 gives gmhmaxlik the prior standard deviations of all the parameters for a block of some of them, "
       "so it stops with 'operator *: nonconformant arguments'"),
    _b("solvopt-one-parameter",
       "solvopt.m refuses a problem of one parameter (dimension > 1 required) and returns before it sets its output f, so "
       "the caller stops with \"'f' undefined\" (TaRB block of one parameter; a one-parameter estimation)"),
    _b("simpsa-contraction",
       "simpsa recomputes the costs of only NDIM-1 of the NDIM moved vertices after a multiple contraction",
       "pydyn.simpsa.simpsa(..., replicate_dynare_bugs=True)"),
    _b("csminwel-analytic-gradient",
       "csminwel with an analytic gradient re-evaluates the gradient at x1 instead of the point it just tried",
       "pydyn.estimation.csminwel(..., replicate_dynare_bugs=True)"),
    _b("numgrad5-unrestored-x",
       "optimization/numgrad5_.m (csminwel's NumgradAlgorithm 15) never restores x(i) = xiold at the end of each coordinate "
       "(numgrad5.m does): every later coordinate is differentiated at a point shifted by -2h in the earlier ones",
       "pydyn.estimation.csminwel(..., replicate_dynare_bugs=True)"),
    _b("lik-init-5-pstar-nunit",
       "dsge_likelihood.m's lik_init=5 builds Pstar = Harvey_scale_factor*eye(nunit) (nunit = number of unit roots) and fills "
       "Pstar(stable,stable) by a growing indexed assignment, so its size and Harvey diagonal depend on the unit-root count "
       "(DsgeSmoother.m uses eye(np)); the likelihood stops with a nonconformant-arguments error when the result is not np x np"),
    _b("diffuse-corr-me-double-h",
       "dsge_likelihood.m with the diffuse filter, correlated measurement errors and a singular F_inf (kalman_algo 0 or 3): the state "
       "vector is augmented with the measurement errors for the univariate diffuse stage, and the multivariate filter that follows "
       "adds their covariance H to F again: the likelihood counts the measurement errors twice"),
    _b("inv-gamma2-shifted",
       "inverse_gamma_specification.m, type 2 with a lower bound lb other than 0: s = 2*mu*(1+(mu-lb)^2/sigma^2) uses mu instead of "
       "mu-lb, so the prior's mean and standard deviation are not the ones given", "pydyn.priors.Prior(..., replicate_dynare_bugs=True)"),
    _b("reloaded-moments-old-drop",
       "moments_varendo after load_mh_file with mh_replic=0: check_posterior_analysis_data.m compares the dates of the files only, so the "
       "posterior moments are those of the sub-draws an earlier run took, although mh_drop or sub_draws has changed"),
    _b("smoother-uncertainty-corr-me",
       "smoothed_state_uncertainty with the univariate smoother (kalman_algo 2, or 4 in the diffuse case) and correlated "
       "measurement errors: DsgeSmoother.m does not cut the "
       "measurement errors, added to the state vector, out of state_uncertainty0 and alphahat0, and store_smoother_results.m stops with "
       "a nonconformant-arguments error; pydyn goes on, without a switch", noted=True),
    _b("slice-modes-rotated-initial-states",
       "slice sampler with several modes (mode_files) and draw_init_state_with_rotated_slice: slice_sampler.m leaves the modes set "
       "for the draw of the initial states, so rotated_slice_sampler.m takes the lines between the modes, not the states' "
       "directions, and Dynare stops (an index out of bound, or else slice-init-state-missing-ys0); pydyn goes on, without a switch",
       noted=True),
    _b("ad-presample-score",
       "analytic_derivation: the steady-state part of the derivative Kalman filters accumulates the score of the presample periods"),
    _b("ad-initial-covariance",
       "analytic_derivation: lik_init=2 with Harvey_scale_factor=0 drops the derivative of the initial covariance"),
    _b("ad-measurement-error-score",
       "analytic_derivation: the score for the standard deviation of a measurement error with calibrated covariances is wrong"),
    _b("ad-calibrated-shock-covariance",
       "analytic_derivation: the derivative for a shock standard deviation ignores that calibrated shock covariances stay constant"),
    _b("ad-univariate-correlation",
       "analytic_derivation: the univariate filter drops the derivative for a measurement-error correlation that is exactly 0"),
    _b("forecast-hpd-bands-trend",
       "the forecast after estimation adds the observation trend and the prefilter mean to the mean forecast but not to its "
       "HPD bands, which stay around the untrended forecast", "pydyn.forecast.forecast_at(..., replicate_dynare_bugs=True)"),
    _b("backward-initial-guess-redraw",
       "dynare_solve, repairing a guess at which the residuals or the Jacobian are not finite, redraws the NON-ZERO entries "
       "(find(x)) although its comments say the entries at their default 0: it overwrites the user's starting values and keeps "
       "the zeros that usually cause the failure (steady state, backward models, block and perfect-foresight solves)"),
    _b("prior-order-not-restored",
       "prior moments: when the model cannot be solved at the prior mode, prior.m returns before restoring options_.order, "
       "so the later statements run at order 1"),
    _b("prior-moments-failed-draws",
       "compute_moments_varendo('prior') stops at the first prior draw that does not solve the model (its decision rule is "
       "empty), so any prior that lets some draws fail makes the command unusable"),
    _b("prior-moments-no-saved-dr",
       "compute_moments_varendo('prior') stops when the decision rules of the prior draws were not saved (size * prior_mc > "
       "MaximumNumberOfMegaBytes): pdraws is then a numeric matrix indexed as a cell"),
    _b("mh-init-previous-mcmc-multichain-seeds",
       "mh_initialize_from_previous_mcmc with several chains stops: posterior_sampler_initialization.m (lines 316 and 319) assigns "
       "record.InitialSeeds.algo and .global_stream to the whole 1 x Nblck struct array without an index"),
    _b("cvd-me-nodecomposition",
       "compute_moments_varendo with nodecomposition, conditional_variance_decomposition and a measurement error on a listed "
       "observed variable stops with an undefined variable: observable_name_requested_vars is defined only inside the "
       "unconditional decomposition's branch"),
    _b("mcmc-estimated-params-bounds",
       "the MCMC samplers reject proposals outside the estimated_params bounds, although the manual says these bounds only act "
       "during mode-finding and dynare_estimation_1.m resets them to the prior support (the sampler keeps a stale copy)"),
    _b("gf-weight-floor",
       "gaussian_filter adds 1e-6 to every weight, which enters the likelihood and dominates it where the predictive density "
       "is small (Dynare's other zero-weight guards use 1e-99)"),
    _b("mh-posterior-mean-variance",
       "GetPosteriorMeanVariance: a Metropolis file whose kept part is one draw adds a scalar to every element of the posterior mean"),
    _b("mh-posterior-variance-parts",
       "GetPosteriorMeanVariance adds up the chains (and the files of a chain) one after another and demeans each with the mean of the "
       "draws so far: oo_.posterior.metropolis.Variance leaves out part of the differences between them and is too small"),
    _b("mh-recover-function-evals",
       "mh_recover stores the acceptance ratio as record.FunctionEvalPerIteration"),
    _b("mh-recover-several-saved-files",
       "mh_recover goes on in the wrong file when the crashed run had saved two or more files of a chain: it overwrites the first of "
       "them, never writes the last ones, and the estimation stops because files are missing"),
    _b("mh-posterior-draws-index",
       "select_posterior_draws writes pdraws(i,1) where it means pdraws(linee,1) (several posterior-draws files)"),
    _b("prior-irfs-auxiliary-variables",
       "prior irfs(distribution) crashes with auxiliary variables (responses stored in arrays of the original variables)"),
    _b("korder-varexo-det",
       "k_order_perturbation (order 3+ or k_order_solver) evaluates the model without the varexo_det columns and fails"),
    _b("particle-iterate-law-of-motion",
       "particle filters above order 3 call local_state_space_iteration_k with zeros(exo_nbr,1) as shocks"),
    _b("particle-auxiliary-pruning",
       "auxiliary_particle_filter at order 3 with pruning uses an undefined variable (ghx)"),
    _b("korder-welfare-index-order",
       "k_order_welfare asserts a sorted derivative index that fails when decision-rule order differs from declaration order",
       "pydyn.korder.k_order_welfare(..., replicate_bugs=True)"),
    _b("epilogue-six-decimal-rounding",
       "the epilogue block writes every assigned series back through sprintf('%f'), rounding it to 6 decimals (and reads a lead "
       "of another variable as a lag in the vector case)", "pydyn.epilogue.Epilogue.dynamic(..., dynare_rounding=True)"),
    _b("occbin-write-regimes-rows",
       "occbin_write_regimes(periods=...) labels the rows with the periods but fills them with the first regimes (write_regimes_to_xls.m "
       "indexes regime_history(tp) with the row number)", "pydyn.occbin_filter.regime_table(..., replicate_dynare_bugs=True)"),
    _b("occbin-inversion-filter-rng",
       "the OccBin inversion filter's csolve draws its random search from the global random stream, so the likelihood of one parameter "
       "vector depends on how far the stream has advanced", "pydyn.occbin_filter.inversion_filter(..., replicate_dynare_bugs=True)"),
    _b("occbin-check-ahead-periods",
       "occbin.solver, with simul_check_ahead_periods above simul_max_check_ahead_periods, prints a message that uses an undefined "
       "variable (simul) and stops instead of lowering the value"),
    _b("occbin-zero-exogenous",
       "OccBin's get_deriv.m evaluates the model's derivatives and the residuals of each regime with all exogenous variables at zero, not at "
       "their steady state (oo_.exo_steady_state): the piecewise-linear rules are wrong when an exogenous variable has another steady state"),
    _b("occbin-persistent-steady-state",
       "occbin.solver keeps the decision rules of its previous call while M_.params is unchanged: after a change of the steady state alone "
       "(initval and steady with another value of an exogenous variable) it goes on with the old rules and the old steady state"),
    _b("forecast-prefilter-var-list",
       "forecast with prefilter subtracts oo_.dr.ys(i_var_obs), indexing the steady state by the observed variable's position in "
       "var_list, and fails when an observed variable is missing from var_list",
       "pydyn.forecast.forecast_at(..., replicate_dynare_bugs=True)"),
    _b("posterior-smoother-auxiliary-loglinear",
       "posterior smoother statistics under loglinear add log(steady state) to the auxiliary variables of lagged and led exogenous "
       "variables, which stay in levels with steady state 0: their draws are -Inf"),
    _b("occbin-k-step-variance-regimes",
       "OccBin smoother with filter_covariance: the k-step-ahead covariances (k >= 2) of kalman_update_algo_3.m take the shock "
       "impact matrix R of the next period's regime at every step"),
    _b("occbin-posterior-duration2",
       "pm3.m, posterior bands of the binding regimes with two constraints: duration2 is computed as the start of the second "
       "regime, not its duration"),
    _b("occbin-posterior-periodic-regimes",
       "posterior draws whose OccBin smoother cycles: prior_posterior_statistics_core.m calls DSGE_smoother without dataset_, so the "
       "bands of the binding regimes (and their figure) take the last regimes tried, not those the draw's smoothed shocks and "
       "variables belong to"),
    _b("backward-lagged-exogenous-history",
       "backward_model.initialize reads the history of the auxiliary variable of a lagged exogenous variable at "
       "M_.exo_histval(M_.orig_endo_nbr+i), an element of another variable"),
    _b("pm3-filtered-variables-step",
       "pm3.m builds oo_.FilteredVariables (the one-step-ahead forecast) from the first listed filter_step_ahead element, which is the "
       "one-step-ahead forecast only when that element is 1", "pydyn.posterior_moments.posterior_smoother_statistics(..., replicate_dynare_bugs=True)"),
    _b("pm3-k-step-ahead-variances",
       "pm3.m stores the means in oo_.FilteredVariablesKStepAheadVariances (it copies Mean_filter_step_ahead, not Var_filter_step_ahead)",
       "pydyn.posterior_moments.posterior_smoother_statistics(..., replicate_dynare_bugs=True)"),
    _b("check-calibrated-covariances-no-correlation",
       "check_for_calibrated_covariances looks for the calibrated shock covariances only when a shock correlation is estimated, so "
       "with only standard deviations estimated the covariances not set by a corr statement are dropped"),
    _b("mcmc-jumping-covariance-file",
       "set_mcmc_jumping_covariance treats the matrix 'jumping_covariance' of a file as a Hessian and inverts it, although the manual "
       "says the file holds the covariance matrix", "pydyn.posterior.jumping_covariance(..., replicate_dynare_bugs=True)"),
    _b("dsge-var-sample-size",
       "DSGE-VAR counts the dsge_varlag initial conditions in the sample size T, although the VAR is fitted on the observations after them"),
    _b("posterior-measurement-error-cholesky",
       "posterior forecasts draw correlated measurement errors as chol(H)*randn with the upper factor, whose covariance is not H",
       "pydyn.forecast.posterior_forecast(..., replicate_dynare_bugs=True)"),
    _b("slice-init-state-missing-ys0",
       "slice_sampler.m with estimated initial states calls set_init_state(theta0, options_, ...) without ys0 in the branch that sets "
       "the left end of the interval after 30 evaluations: the arguments shift and Octave stops with an error"),
    _b("slice-prior-draws-rejection-theta",
       "slice_sampler.m with use_prior_draws and fast_likelihood_evaluation_for_rejection evaluates the current point theta (line 146) "
       "instead of the prior draw, and keeps the draw on the strength of the current point's posterior"),
    _b("draw-init-state-loglinear-rw-center",
       "draw_init_state_from_smoother.m under loglinear: after an accepted draw (line 314) the random-walk centre is set to a level "
       "deviation, store_endo_initial_state.values - dr.ys, where lines 216-220 treat it as a log deviation"),
    _b("init-state-draw-no-proposal-density",
       "draw_init_state_from_smoother.m proposes initial states from the smoother's distribution, independently of the current ones, but "
       "accepts them with the ratio of the posteriors alone and stops after a given number of acceptances: their posterior is too narrow "
       "(about 0.76 of the right standard deviation in a linear model)"),
    _b("smoother-redux-zero-variances",
       "smoother_redux leaves at zero variances and covariances of variables that are neither states nor observed (DsgeSmoother.m): with "
       "OccBin all of them (one and several steps ahead, smoothed state uncertainty, also of the initial state), without it those of "
       "variables that depend on lagged states"),
    _b("redux-heteroskedastic",
       "smoother_redux with heteroskedastic_filter rebuilds the variables that are neither states nor observed with the shock variances of "
       "the first period (updated values, smoothed state uncertainty) and leaves their variances several steps ahead at zero"),
    _b("heteroskedastic-first-period",
       "heteroskedastic_shocks for the first period: the covariance of the first prediction has the ordinary shock variances (dsge_likelihood.m, "
       "DsgeSmoother.m), while the smoothed shocks of that period take the changed ones"),
    _b("heteroskedastic-filter-ignored",
       "heteroskedastic_filter with conditional_likelihood or OccBin's inversion filter: the density of the shocks takes the ordinary variances in "
       "every period (dsge_conditional_likelihood_1.m, IVF_posterior.m), without a message; the same with dsge_var, which pydyn refuses"),
    _b("initial-state-block-ignored",
       "filter_initial_state with the nonlinear filters (order > 1), the online sampler, conditional_likelihood, dsge_var or OccBin's inversion filter: "
       "the block is ignored without a message, and the filter starts from the steady state or the usual mean; pydyn refuses it with dsge_var"),
    _b("redux-occbin-updated-first-period",
       "smoother_redux with OccBin: the updated values of period 1 of variables that depend on lagged states only are left at the steady state "
       "(DsgeSmoother.m), without the shock and the constant of the regime"),
    _b("redux-filter-initial-state",
       "smoother_redux with filter_initial_state (or a known initial state): variables that are neither states nor observed and depend on lagged "
       "states lose the initial value in the first period, in the updated and in the smoothed values"),
    _b("redux-updated-after-missing-period",
       "smoother_redux: in the period after one without any observation, the updated values of variables that depend on lagged states only "
       "take a wrong matrix (missing_DiffuseKalmanSmootherH1_Z.m: L(:,:,t) for L(:,:,st))"),
    _b("slice-loglinear-initial-states-in-levels",
       "loglinear with draw_init_state_with_rotated_slice: slice_sampler.m moves the levels of the initial states along the eigenvectors of "
       "the covariance of their logs, although their density is one of the logs: their posterior means are off by about one variance, and "
       "states tied by exact relations leave them"),
    _b("slice-initial-states-fixed-values",
       "slice_sampler.m and rotated_slice_sampler.m keep the values of the estimated initial states while a parameter moves: when the states "
       "obey exact relations, points are evaluated where the states contradict them, or after a projection whose change of variables is not "
       "accounted for, and the posterior of the parameters is off"),
    _b("mode-hessian-init-states",
       "dynare_estimation_1.m reshapes the Hessian at the mode with nx = nvx+nvn+ncx+ncn+nsx+np, which leaves out the estimated initial "
       "states: with estimate_initial_states_endogenous_prior every mode_compute > 0 with a Hessian stops with a reshape error"),
    _b("initval-file-nobs-caller",
       "initval_file(nobs=...) always stops: the driver calls histvalf_initvalf('INITVALF', ...), whose nobs branches assert that the caller is "
       "'INITVAL'; noted only (pydyn reads the nobs observations in both modes)", noted=True),
    _b("occbin-inversion-smoother-ml",
       "calib_smoother with OccBin's inversion filter stops in prior_bounds.m ('unknown distribution shape') when the estimated parameters "
       "have no prior: evaluate_smoother.m computes prior bounds unconditionally; noted only (pydyn runs in both modes)", noted=True),
    _b("occbin-initial-state-moved-twice",
       "filter_initial_state with an OccBin model and lik_init=1: the likelihood moves the initial state one period too far (dsge_likelihood.m hands the piecewise "
       "Kalman filter the prediction for period 1, which it takes for the state of period 0)"),
    _b("pkf-cycle-two-states",
       "OccBin's piecewise Kalman filter and smoother after a regime search that cycles: the filtered state is that of the solver run made "
       "before the last update, the covariance and likelihood those of the last update; noted only (Dynare's behaviour in both modes, "
       "with a warning; filter.periodic_solution_state = 'last_update' is pydyn's alternative)", noted=True),
    _b("k-order-zero-exogenous",
       "Dynare's k-order solver (order >= 3, or k_order_solver) takes the derivatives of the model at zero exogenous variables, not at "
       "their steady state: the decision rules are wrong where a derivative depends on an exogenous variable with a non-zero steady state"),
    _b("forecast-exo-det-order2-rows",
       "simult_varexo_det.m at order 2 returns the mean path of all the endogenous variables, and forecasts.run takes its first rows for "
       "the variables of the list: oo_.forecast.Mean holds the paths of other variables"),
    _b("simulated-moments-me-columns",
       "disp_moments.m tests 'if ~all(M_.H==0)' on a matrix, which is true only if every observed variable has a measurement error: "
       "otherwise oo_.variance_decomposition_ME is not computed"),
    _b("loglinear-korder-aux-nan",
       "k_order_pert.m with loglinear divides the rules of the auxiliary variables of exogenous leads and lags by their steady state, "
       "although they are not logged: NaN or Inf where that is zero, wrong numbers where it is not one"),
    _b("loglinear-flag-not-cleared",
       "options_.logged_steady_state stays 1 after stoch_simul(loglinear), although later commands put levels in oo_.steady_state and "
       "oo_.dr.ys: the next stoch_simul takes their exponential, and the undoing of the logs takes it also of the auxiliary variables "
       "of exogenous leads and lags, which were never logged"),
    _b("stale-sigma-e-diagonal",
       "M_.sigma_e_is_diagonal is not updated when M_.Sigma_e is changed by a MATLAB line: the conditional variance decomposition then "
       "ignores the covariances of the shocks"),
    _b("planner-welfare-filtered",
       "evaluate_planner_objective.m takes the moments of the states from disp_th_moments with the hp_filter or bandpass_filter option of "
       "an earlier stoch_simul: the unconditional welfare is computed from the variances of filtered variables (at order 2 it stops)"),
    _b("check-after-order3",
       "check after stoch_simul(order=3) (or k_order_solver, discretionary_policy) stops while it displays its results; noted only, pydyn "
       "goes on", noted=True),
    _b("steady-after-loglinear",
       "steady or check after stoch_simul(loglinear) starts from the logged oo_.steady_state and can stop; noted only, pydyn starts from "
       "the levels", noted=True),
    _b("forecast-missing-state-var",
       "forecast after stoch_simul with aim_solver or k_order_solver, or after discretionary_policy, stops: oo_.dr.state_var does not "
       "exist; noted only, pydyn goes on", noted=True),
    _b("forecast-linear-order2",
       "forecast after stoch_simul(order=2) of a linear model stops: options_.order is 2, the rules are of order 1; noted only, pydyn "
       "forecasts at order 1", noted=True),
    _b("cvd-nonstationary-only",
       "stoch_simul(conditional_variance_decomposition=...) with only nonstationary variables in the list stops ('ME_present' undefined); "
       "noted only, pydyn goes on", noted=True),
    _b("osr-analytic-no-hessian",
       "osr(analytic_derivation) of a nonlinear model at order 1 stops: the preprocessor writes no second derivatives unless another "
       "statement needs them; noted only, pydyn goes on", noted=True),
    _b("discretionary-varexo-det",
       "discretionary_policy in a model with varexo_det variables stops with a dimension error; noted only, pydyn computes the rules of "
       "the stochastic part", noted=True),
    _b("shock-decomposition-first-order2",
       "shock_decomposition (or another command of the smoother) as the first command of a nonlinear purely backward or forward model stops: "
       "options_.order still has its default 2; noted only, pydyn smooths at order 1", noted=True),
    _b("korder-thread-pool-pointer-order",
       "libkorder's thread pool (mex/sources/libkorder/utils/thread_pool.cc) keeps its jobs in a std::map ordered by pointer, so the "
       "summation order, and the last bits of g_k (up to about 3e-15), depend on the allocator; noted only, no corrected or "
       "replicate path (pydyn compiles the same code)", noted=True),
    _b("korder-fortran-memory-leak",
       "Dynare's Fortran MEX files (k_order_simul, k_order_mean, folded_to_unfolded_dr, local_state_space_iteration_3 and _k) never free the "
       "memory of their tensors: every call makes the process larger; noted only, results are not affected (pydyn's build frees it)",
       noted=True),
    _b("pac-mce-parameters-equations",
       "pac.mce.parameters stops ('equations' undefined) when an exogenous variable with a parameter weight and a nonzero mean is in "
       "the optimising part of the PAC equation; noted only: pydyn computes the growth neutrality correction as the sibling loops do, "
       "in both modes", noted=True),
    _b("pac-evaluate-growth-sign",
       "print_expectations.m prints a negative growth coefficient with its sign and then subtracts it, and drops the sign of a first "
       "coefficient of -1, in the PAC evaluate.m it generates; noted only (pydyn does not write that file)", noted=True),
    _b("pac-evaluate-growth-lag",
       "print_expectations.m, through rewrite_aux_variable.m, shifts a lagged growth variable that has an auxiliary variable by one "
       "period too many in the PAC evaluate.m it generates; noted only (pydyn does not write that file)", noted=True),
    _b("particle-resampling-threshold",
       "resampling=generic resamples when the effective number of particles is below resampling_threshold times the number of PERIODS "
       "of the sample, not times the number of particles (the manual)"),
    _b("particle-sis-generic-no-resampling",
       "sequential_importance_particle_filter with resampling=generic: in a period without resampling the particles are not moved "
       "forward (the state vectors stay those of the previous period)"),
    _b("particle-stratified-resampling",
       "resampling_method=stratified: noise.^(1./(N:-1:1)) broadcasts to an N x N matrix, so the sorted uniforms are the cumulative "
       "products of the uniforms and nearly all particles get index 1"),
    _b("particle-apf-student-weights",
       "auxiliary_particle_filter: the first-stage Student-t weights use z.^2 where z is already a squared Mahalanobis distance, the "
       "density of one variable for several, and the measurement-error variance as scale, without the shocks' contribution: a few "
       "particles get all the weight"),
    _b("nlkf-predictive-density",
       "nonlinear_kalman_filter takes as density of the observations a weighted sum of measurement-error densities N(y; y_i, H) over "
       "the sigma points instead of the predictive density N(y; E[y], V[y]) that its own update uses: the log likelihood is wrong, "
       "by hundreds of points with small measurement errors, also for a linear model"),
    _b("gf-measurement-timing",
       "gaussian_filter evaluates the density of y(t) at the particles of s(t) iterated one period ahead without shocks, i.e. at "
       "E[y(t+1)|s(t)], whereas y(t) depends on s(t-1) and on the shocks of t: the likelihood and the filtered moments are wrong, "
       "also for a linear model"),
    _b("gmf-measurement-timing",
       "gaussian_mixture_filter evaluates the density of y(t) at E[y(t+1)|s(t)] (as gaussian_filter) and draws the components of the "
       "next period at random"),
    _b("gmf-component-covariances",
       "gaussian_mixture_filter starts from components whose covariance is the initial one divided by their number, with nearly equal "
       "means: the initial variance is understated"),
    _b("gmf-shock-mixture-variance",
       "gaussian_mixture_filter with mixture_structural_shocks=1 (the default) puts the full shock covariance Q around each sigma "
       "point of N(0,Q): the shocks have covariance 2Q (more with mixture_structural_shocks>1)"),
    _b("cpf-proposal-state-space",
       "conditional_particle_filter draws the state of t from a Gaussian approximation of its distribution given s(t-1) and y(t), "
       "which is singular when there are fewer shocks than states: the Cholesky factorisation fails (likelihood -Inf) or succeeds by "
       "rounding; above order 1 the draws do not satisfy the law of motion"),
    _b("cpf-murrayjonesparslow-timing",
       "conditional_particle_filter with cpf_weights=murrayjonesparslow evaluates the density of y(t) at E[y(t+1)|s(t)] and, with "
       "proposal_approximation=cubature or montecarlo, uses a matrix of the wrong dimension as predicted state variance"),
    _b("particle-smooth-resampling",
       "resampling_method=smooth with several state variables sorts every orthogonalised component and pairs them by rank, so that all "
       "the new particles lie on one monotone curve; the components come from uncentred, unweighted moments"),
    _b("particle-pruned-initial-state",
       "the particle filters with pruning start every component of the pruned state space at the whole initial state: at order 3 the "
       "three components add up to three times the deviation from the steady state; at order 2 the first-order part contains the "
       "constant of the second-order one"),
    _b("nonlinear-singular-initial-covariance",
       "the nonlinear filters reject (info 201) a singular covariance matrix of the initial states, which is legitimate when some states "
       "are exact functions of the others; whether chol notices the singularity depends on rounding"),
    _b("particle-initialization-2-finite-check",
       "nonlinear_filter_initialization=2 tests the simulated states with isnan || (isinf && ~pruning) (precedence of &&): with "
       "pruning an infinite simulated state goes unnoticed"),
    _b("dynare-solve-block-columns",
       "dynare_solve with solve_algo 2 or 4 selects the columns of a Dulmage-Mendelsohn block with the row indices of the block "
       "(j2(j) instead of j2(s(i):s(i+1)-1)): on a structurally singular system the blocks after the first get shifted columns"),
    _b("kernel-density-grid-shift",
       "kernel_density_estimate.m places the draws on its grid of 512 points as if it had 512 steps, not 511: the posterior densities are "
       "shifted up by up to one grid step", "pydyn.posterior.kernel_density_estimate(..., replicate_dynare_bugs=True)"),
    _b("kernel-density-repeated-draws-tolerance",
       "mh_optimal_bandwidth.m counts as repeated draws the sorted values within 2*eps of one another, an ABSOLUTE tolerance: the "
       "bandwidth of a posterior density then depends on the scale of the variable and on last-bit platform noise",
       "pydyn.posterior.RepeatedDraws(theta, replicate=True)"),
    _b("logarithmic-reduction-unchecked",
       "dr=logarithmic_reduction never checks its result: where the iteration stops at a matrix that does not solve the matrix "
       "equation (a singular matrix of current coefficients is enough) the decision rules are wrong and there is no error"),
    _b("observation-trends-not-reset",
       "a second observation_trends block does not replace the first: the driver empties options_.trend_coeff instead of "
       "options_.trend_coeffs, so the slopes of variables that the last block does not list stay in force"),
    _b("raftery-lewis-last-file",
       "mcmc_diagnostics.m computes the Raftery-Lewis diagnostic from the draws of the last file of each chain only, so with a chain "
       "in several files (options_.MaxNumberOfBytes) most of the draws are left out"),
    _b("cvd-unsorted-periods",
       "conditional_variance_decomposition.m waits for the requested periods in the order given: a period that is not larger than "
       "the one before it, and every period after it, is left unfilled (NaN; 0 with a measurement error)"),
    _b("pinfo-added-measurement-error",
       "stoch_simul(partial_information) adds a measurement error of variance 1e-6 to every variable when the model has "
       "none, whatever the size of the shocks (responses 20 to 40% wrong with shocks of 0.1%); pydyn adds none unless "
       "options_.partial_information_measurement_error (keyword partial_information_measurement_error=) sets one"),
    _b("pinfo-singular-block",
       "the partial information filter divides by the block A22 of the reduced form, which is singular or nearly so in this "
       "model: Dynare goes on with responses and moments that are meaningless; pydyn stops, or gives the ordinary solution "
       "where everything is observed without error"),
    _b("pinfo-responses-correlated-shocks",
       "with correlated shocks the impulse under partial_information is the diagonal of Sigma_e^0.5, neither one standard "
       "deviation nor the Cholesky impulse"),
    _b("pinfo-loglinear",
       "with partial_information, loglinear takes the log of the steady state only and leaves the responses and moments in "
       "levels"),
    _b("pinfo-measurement-error-rows",
       "under partial_information the measurement errors are added to a matrix with one row for each endogenous variable: "
       "they go to the wrong places, or the run stops, unless every variable is observed"),
    _b("pinfo-responses-no-measurement-error",
       "under partial_information the measurement errors enter the moments but not the responses"),
    _b("pinfo-unit-root-moments",
       "under partial_information variables with a unit root get finite variances and correlations"),
    _b("pinfo-explosive-info",
       "under partial_information a model without a stable solution is reported as indeterminate (info 4)"),
    _b("pinfo-steady-state-parameters",
       "under partial_information the parameters that the steady state file sets are used but not stored in M_.params"),
    _b("pinfo-varobs-row",
       "under partial_information only the first name of options_.varobs set as a row cell array counts as observed"),
    _b("pinfo-near-singular",
       "the partial information solver takes a badly conditioned but regular matrix for singular, loops 100 times and stops "
       "('UAVinv' undefined)"),
    _b("pinfo-noprint",
       "stoch_simul(partial_information, noprint) stops ('PCL_varobs' undefined)"),
    _b("pinfo-nocorr",
       "stoch_simul(partial_information, nocorr) stops unless ar=0 ('DELTA' undefined)"),
    _b("skew-missing-data",
       "with missing observations kalman_algo=5 silently ignores the skewness of the shocks in the likelihood, and its smoother returns "
       "NaN; pydyn differs from Dynare here on purpose: its filter and smoother take account of skewness and missing data together"),
    _b("skew-filter-initial-state",
       "filter_initial_state in an estimation with kalman_algo=5 puts the initial state at the positions of the restricted state vector, "
       "while this filter uses the full one: other variables get the values (estimated initial states too, whose endogenous prior "
       "then takes the covariance of those other variables)"),
    _b("skew-lik-init-double-prediction",
       "with kalman_algo=5 and lik_init=2, 4 or, with unit roots, 5 the initial covariance matrix, which belongs to the first prediction, "
       "is predicted once more: without any skewness the likelihood is not that of kalman_algo=1"),
    _b("skew-filter-singular-inverse",
       "kalman_algo=5 inverts the covariance matrix of all endogenous variables in every period; with more variables than states and shocks "
       "it is singular, and rounding errors grow over the sample (the log likelihood of Smets and Wouters is off by 0.04)"),
    _b("skew-smoother-rounding",
       "the pruned skewed Kalman smoother inverts singular values that are rounding errors, so that the smoothed shocks depend on the "
       "computer (off by up to 0.02 in the Ireland model)"),
    _b("skew-calib-smoother-stale",
       "calib_smoother with kalman_algo=5 does not compute M_.csn: it uses the skewness of an earlier command, or stops without one"),
    _b("skew-overwrite-keeps-skewness",
       "shocks(overwrite) keeps the skewness coefficients of the earlier shocks blocks (M_.Skew_e)"),
    _b("skew-mvncdf-columns",
       "with skewed_kalman_mvnlogcdf='mvncdf' the filter passes columns to mvncdf, which under Octave stops with two and more skewness "
       "dimensions: every draw is rejected"),
    _b("skew-mvncdf-scaling",
       "mvncdf of Octave's package statistics 1.6.3, which Dynare calls, divides the covariance matrix by its trace instead of the "
       "standard deviations: probabilities with three and more dimensions are wrong"),
    _b("nanmean-row-vector",
       "nanmean without a dimension averages down the columns of a row vector too and returns it unchanged (nanmean([1 NaN 3]) is "
       "not 2)"),
    _b("get-irf-without-list",
       "get_irf without a list of variables takes their names from the first fields of oo_.irfs, not from those of the shock asked "
       "for: it stops, or takes other variables, unless the shock is the first"),
    _b("homotopy-mode-persists",
       "options_.homotopy_mode, set by steady(homotopy_mode=...), is never reset: a later plain steady runs the homotopy again, "
       "which puts the parameters and exogenous variables of homotopy_setup back to their final values"),
    _b("change-type-parameter-value",
       "a parameter's value given before change_type makes it a variable (t = 0.4;) is written to M_.params at the number of t in its "
       "new type: it silently overwrites another parameter"),
    _b("ivf-shock-mapping-names",
       "OccBin's inversion filter with an IVF_shock_observable_mapping out of declaration order: IVF_posterior.m stores the smoothed "
       "shocks under each other's names"),
    _b("ep-lmmcp-equation-order",
       "stochastic extended path with the full tree and ep.solve_algo=10: ep_problem_0.m ignores the reordering of the equations, so "
       "that LMMCP pairs the complementarity conditions with the wrong variables"),
    _b("lin-solve-zero-step",
       "lin_solve.m returns a zero step once the norm of the residual is below 1.5e-8: with a tighter dynatol.f the Newton iterations "
       "stand still and the perfect foresight simulation fails"),
    _b("xls-options-ignored",
       "the xls_sheet and xls_range options of the data command are never read (load_data.m takes those of the estimation command): "
       "the first sheet of the file is used"),
    _b("analytic-derivation-lik-init-4",
       "analytic_derivation with lik_init=4: the score leaves out the derivative of the initial covariance; noted only, pydyn refuses "
       "the combination", noted=True),
    _b("allow-nonfinite-after-failed-step",
       "perfect_foresight_solver with allow_nonfinite_values stops in display_critical_variables after a failed step, or prints "
       "wrong names (sim1.m passes the matrix transposed); noted only, pydyn goes on", noted=True),
    _b("tune-jscale-student",
       "mh_tune_jscale with options_.posterior_sampler_options.rwmh.proposal_distribution='rand_multivariate_student' stops in "
       "calibrate_mh_scale_parameter.m; noted only, pydyn refuses the combination", noted=True),
    _b("gsa-fit-at-mode-mixes-series",
       'rmse at the mode or posterior mean (sensitivity) reshapes the one-step-ahead forecasts without the transpose: with two or more observed series the fit mixes series and dates'),
    _b("gsa-first-likelihood-data",
       'a later sensitivity command with other data computes the posterior kernel at the draws with the first data set of the run (persistent dataset_ of evaluate_likelihood.m)'),
    _b("gsa-loglinear-r2-levels",
       'with loglinear, the R2 of the sensitivity analysis centres the logged series with the steady state in levels'),
    _b("gsa-screening-tex-names",
       'the Morris screening charts with TeX names label the bars with the names of other parameters'),
    _b("gsa-single-series-first-parameter",
       'with one observed series the RMSE trade-off figure shows the first parameter instead of the significant ones'),
    _b("gsa-reduced-form-needs-tex",
       'reduced-form mapping with a threshold, and the screening of reduced-form coefficients, stop unless options_.TeX=1'),
    _b("gsa-likelihood-only-stops",
       'sensitivity(rmse=1, lik_only=1) stops with "\'r2_MC\' undefined"'),
    _b("gsa-screening-prior-file",
       'Morris screening with neighborhood_width stops: it reads <fname>_prior.mat, the sample is in <fname>_mc.mat'),
    _b("occbin-conditional-likelihood-drops-bound",
       "estimation(conditional_likelihood) of a model with occbin_constraints computes the likelihood of the model without the "
       "constraint and says nothing (with the inversion filter the option is ignored instead); pydyn stops"),
    _b("occbin-dsge-var-drops-bound",
       "estimation(dsge_var) of a model with occbin_constraints computes the DSGE-VAR likelihood, which has no constraint, and says "
       "nothing; pydyn stops"),
    _b("mom-j-test-includes-penalty",
       'the J test of method_of_moments includes the prior penalty (penalized_estimator with a last weighting matrix that is not the optimal one)'),
    _b("mom-gmm-calibrated-measurement-error",
       "GMM's model moments of method_of_moments leave out the calibrated measurement errors of the shocks block (M_.H), "
       "which the data moments contain and SMM simulates"),
    _b("mom-smm-variance-factor",
       "SMM's correction for simulation noise (1+1/tau) is missing from the standard errors, and the J test multiplies by it where the theory divides"),
    _b("mom-bounded-support-measurement-errors",
       'bounded_shock_support does not limit the measurement errors of SMM from above'),
    _b("mom-duplicate-irf-periods",
       'matched_irfs accepts a period that two entries of one variable and shock give, and the later value silently replaces the earlier'),
    _b("mom-irf-new-shocks-each-evaluation",
       'IRF matching above order 1 draws new shocks at every evaluation, so the objective moves by itself'),
    _b("mom-irf-table-row-names",
       'the table that compares data and model impulse responses has the row names in another order than the numbers'),
    _b("mom-jacobian-numerical-switch",
       'analytic_jacobian alone does not switch to numerical derivatives when the steady state file changes estimated parameters'),
    _b("mom-prior-restriction-warning",
       'the warning that endogenous prior restrictions are ignored needs both kinds of restriction (&& for ||)'),
    _b("mom-order-3-stops",
       'method_of_moments with order=3 or k_order_solver stops: options_mom_ has no field verbosity'),
    _b("mom-analytic-standard-errors-stop",
       'analytic_standard_errors stops when the steady state file changes estimated parameters: options_mom_ has no field dynatol'),
    _b("mom-analytic-se-steady-state-parameters",
       'analytic_standard_errors and analytic_jacobian hold parameters fixed that the steady state computes from the estimated ones: wrong standard errors without a message'),
    _b("mom-irf-file-other-folder",
       'IRF matching with an irf_matching_file in another folder stops after the estimation'),
    _b("mom-prior-restrictions-file",
       '<fname>_prior_restrictions.m is not used by method_of_moments, and under Octave its presence breaks the saving of the results'),
    _b("mom-linear-higher-order-stops",
       'method_of_moments at order 2 or 3 on a linear model (its Hessian is equal to zero): order 1 is used; Dynare 7.2 stops there for GMM and SMM'),
    _b("mom-simplex-penalized",
       'mode_compute=13 (lsqnonlin) with penalized_estimator stops at a parameter vector where the model cannot be solved: the vector of residuals has another length'),
    _b("ident-autocovariance-derivative-lag",
       'the derivatives of the autocovariances at order 3 use the covariance of the wrong lag'),
    _b("ident-ghuss-derivative-permutation",
       'the derivative of ghuss at order 3 is put in the wrong order of the shocks'),
    _b("ident-fourth-moments-last-shock",
       'at order 3 the derivatives of the fourth moments do not move with the last shock parameter (< for <=)'),
    _b("ident-spectrum-shock-parameters",
       'at order 3 the spectrum criterion of identification ignores that the decision rules move with the shock parameters'),
    _b("ident-dynamic-rank-third-derivatives",
       'at order 3 the rank test of identification on the dynamic model uses the second derivatives where the third belong'),
    _b("ident-spectrum-rank-rounding",
       'the spectrum criterion of identification counts rounding error of its sum over the frequencies as identified parameters'),
    _b("ident-prior-mc-one-observable",
       'identification(prior_mc) with one observed variable stops with "MOMENTS(4): out of bound 3"'),
    _b("ident-one-endogenous",
       'analytic derivatives (identification, analytic_derivation, analytic standard errors) of a model with one endogenous variable stop with "horizontal dimensions mismatch"'),
    _b("ident-prior-mc-one-row-stop",
       'identification(prior_mc) stops in vnorm where only one derivative is non-zero and there is one parameter'),
    _b("ident-prior-mc-one-row-norm",
       'identification(prior_mc): with one non-zero row of derivatives, the sensitivity of each parameter is the norm over all parameters'),
    _b("ident-lik-init5-initial-covariance-derivative",
       "identification with lik_init=5: the asymptotic Hessian takes the derivative of the initial covariance as zero, although its "
       "stationary block is the Lyapunov solution, which depends on the parameters"),
    _b("ident-leftover-filter-options",
       "identification stops (or warns and stops) when an estimation before it left diffuse_filter, fast_kalman_filter or "
       "heteroskedastic_filter in options_; noted only, pydyn ignores them and goes on", noted=True),
    _b("ident-prior-mc-unnormalised",
       "identification(prior_mc>1, normalize_jacobians=0) stops with 'ind_dSPECTRUM' or 'ind_dMINIMAL' undefined; noted only, "
       "pydyn goes on", noted=True),
    _b("ident-prior-range-unbounded-prior",
       "identification(prior_range=1) with a prior without finite third and fourth parameters never finishes; noted only, pydyn "
       "stops and names the parameters", noted=True),
    _b("bvar-irf-impact-not-transposed",
       "bvar_irf with 'Cholesky' carries the impact matrix forward without transposing it: all responses after the first period are wrong"),
    _b("bvar-irf-fields-swapped",
       'oo_.bvar.irf.<stat>.<variable>.<shock> holds the response of the second name to the first'),
    _b("bvar-prefilter-realized-values",
       'bvar_forecast with prefilter compares demeaned forecasts with data that are not demeaned'),
    _b("bvar-one-draw-too-many",
       'bvar_forecast uses bvar_replic+1 draws'),
    _b("bvar-explosive-share-percent",
       'the share of explosive draws of bvar_forecast is printed as a fraction and called a percentage'),
    _b("bvar-one-period-forecast",
       'bvar_forecast with forecast=1 returns every draw as the mean, median and variance'),
    _b("bvar-first-obs-needed",
       'every BVAR command stops unless first_obs is given'),
    _b("bvar-one-dummy-block",
       'a BVAR with one variable, one lag and bvar_prior_omega=0 stops'),
    _b("surgibbs-wishart-scale",
       'surgibbs divides the residual cross-product by the sample size before it inverts it for the inverse Wishart draw: posterior standard deviations are too small, by up to sqrt(nobs)'),
    _b("sur-standard-errors",
       "sur's standard errors are those of an unweighted regression with one pooled residual variance, not those of the GLS estimator"),
    _b("sur-durbin-watson",
       "sur's Durbin-Watson statistic takes the differences of the first equation's residuals only, over the sum of squares of all equations"),
    _b("ols-term-sign-dropped",
       "parse_ols_style_equation.m moves a subtracted term without a parameter, such as '- diff(z)', to the left-hand side without its sign"),
    _b("contributions-parameter-names",
       'plot_contributions.m overwrites parameters called b, e, i or j with its own variables: the contributions are wrong, with no error'),
    _b("surgibbs-tags-ignored",
       'surgibbs drops the equation tags when a model name is given'),
    _b("surgibbs-sigma-not-stored",
       'surgibbs computes M_.Sigma_e and does not store it'),
    _b("dyn-ols-update-params",
       "dyn_ols changes the model's parameters even with update_params = false"),
    _b("ols-parameter-named-i",
       "parse_ols_style_equation.m tests names with str2double: in dyn_ols, sur, the Gibbs samplers and the pooled estimators a parameter "
       "called i, j or Inf is read as a number, giving complex or infinite estimates without an error, or a stop"),
    _b("gibbs-density-unsorted",
       'olsgibbs and surgibbs compute the bandwidth of the posterior densities, with its correction for repeated draws, on unsorted draws'),
    _b("evaluate-lags-cut",
       'equation.evaluate takes lags and leads inside the requested range only: NaN at its ends although the data exist'),
    _b("residual-removed-as-text",
       'cherrypick and equation.evaluate remove an estimation-only residual by its text, also inside longer names'),
    _b("aggregate-loses-tags",
       "aggregate drops an equation's other tags when its name holds a ':' or another non-word character, or is missing"),
    _b("ols-param-names-unchecked",
       'with one list of parameter names per equation, an unknown name is accepted if another name of the list is found'),
    _b("surgibbs-five-arguments",
       'the documented call of surgibbs with five arguments stops with "\'thin\' undefined"'),
    _b("pooled-ols-no-common",
       'pooled_ols without common parameters stops in its call of dyn_ols'),
    _b("contributions-lead-message",
       "plot_contributions on an equation with a lead: the error message itself fails ('lineno' undefined); pydyn stops with the message Dynare meant to give"),
    _b("pruned-order3-autocovariances",
       "pruned_state_space_system.m at order 3 leaves the covariance of the later xf(-1)*u*u terms with today's shocks out of the "
       "autocovariances: theoretical and posterior autocorrelations, GMM's lagged moments and their derivatives are wrong",
       "pydyn.pruned_octave.pruned_system(..., replicate_dynare_bugs=True)"),
    _b("pruned-order3-spectrum",
       "identification(order=3): the spectrum criterion takes the innovations of the pruned state space as uncorrelated with the lagged state, so "
       "that the spectrum does not add up to the variance; the ranks and the list of parameters that are not identified can be wrong"),
    _b("hssmc-final-resampling-log-posterior",
       "hssmc.m resamples the particles after the last stage when that stage did not, but not their log posteriors and likelihoods, which "
       "then belong to other particles: the posterior mode and the log posteriors of subdraws are wrong"),
    _b("smc-estimated-params-bounds",
       "hssmc, dsmh and dime truncate the posterior at the estimated_params bounds, although the manual says these bounds only act "
       "during mode-finding: dynare_estimation_1.m resets them to the prior support only if the sampler is not one of these"),
    _b("occbin-mean-retry-without-steady-state",
       "prior_posterior_statistics_core.m (OccBin, smoothed_state_uncertainty): the retry of a failed draw from the smoothed mean of the "
       "initial state does not add the steady state to the states"),
    _b("occbin-lik-init-4-predicted-twice",
       "OccBin with lik_init=4: the piecewise Kalman filter and its smoother take the Riccati equation's solution, the covariance of a one-step "
       "prediction, for that of the state of period 0 and predict once more"),
    _b("smoothed-initial-state-lik-init-4",
       "smoother with lik_init=4: the initial state is smoothed with the covariance of the prediction for period 1 instead of its own"),
    _b("occbin-smoother-binding-indicator",
       "OccBin's smoother replaces occbin.smoother.init_binding_indicator by zeros when there is no init_regime_history"),
    _b("extended-path-mc-initial-column",
       "extended_path_mc.m starts every replication from the first column of the initial conditions, not from its own"),
    _b("loglinear-varexo-det-levels",
       "with loglinear and varexo_det, oo_.dr.ghud stays in levels, and the forecast after estimation(loglinear) goes around the "
       "steady state in levels while the smoothed state is in logs", "pydyn.varexo_det.decision_rules(..., replicate_dynare_bugs=True)"),
    _b("ppf-updated-state-is-a-mean",
       "OccBin particle filter: a particle's updated state is its mean given the data, so what the data leave open about the period's "
       "shocks is lost from one period to the next"),
    _b("ppf-harmonic-mean-jacobian",
       "OccBin particle filter: after the slice sampler the period's -2 log likelihood leaves out the log determinant of the "
       "state's covariance matrix"),
    _b("ppf-redraw-keeps-weights",
       "OccBin particle filter: a particle drawn again after a failed update keeps the weight terms of the first draw"),
    _b("ppf-setup-not-copied",
       "occbin.setup does not copy the options of the particle filter and of the posterior importance sampling, so "
       "occbin_setup(particle_filtering) does nothing"),
    _b("ppf-two-constraints-stop",
       "OccBin particle filter with two constraints and pkf_init=true: state_importance_sampling.m stops sorting the particles by "
       "regime; noted only, pydyn goes on", noted=True),
    _b("ppf-diagnostics-never-stop",
       "OccBin particle filter with diagnostics (or empirical_data_density): the particles are not switched off once the data "
       "determine the state, so that asking for figures changes the likelihood and Dynare can stop later"),
    _b("ppf-no-state-uncertainty-stops",
       "OccBin particle filter: with a state known exactly Dynare stops (quasi-random numbers of dimension 0); noted only, pydyn goes "
       "on", noted=True),
    _b("ppf-first-period-update",
       "OccBin particle filter with first_period_occbin_update above 1: 'StateVector' undefined; noted only, pydyn starts the "
       "particles in that period", noted=True),
    _b("smc-smoother-overwritten",
       "estimation with hssmc or dsmh and smoother: the smoother at one parameter vector runs after the posterior one and "
       "overwrites the averages over the posterior in oo_"),
    _b("dsmh-no-subsample",
       "posterior analyses after dsmh (smoother, forecast, bayesian_irf, moments_varendo): get_posterior_subsample.m has no branch "
       "for it and Dynare stops; noted only, pydyn draws from the particles", noted=True),
    _b("hssmc-posterior-function-stops",
       "posterior_function after hssmc or dsmh: execute_prior_posterior_function.m reads Metropolis-Hastings files, which these "
       "samplers do not write; noted only, pydyn draws from the particles", noted=True),
    _b("bgp-params-12-decimals",
       "bgp.write prints the parameters into bgpfun.m with 12 decimals, so the balanced growth check gets them rounded (a "
       "parameter below 5e-13 as 0)"),
    _b("dime-posterior-mean-divisor",
       "DIME: oo_.posterior.metropolis.mean and .Variance are divided by the number of parameters instead of the number of draws "
       "(oo_.posterior_mean and what is computed at the posterior mean are right)"),
    _b("dime-initial-log-posterior",
       "DIME: the chains start with their log likelihood as the log posterior (the log prior is missing until a chain moves)"),
    _b("dime-logpost-index",
       "DIME: a subsampled draw is given the log posterior of another draw (get_posterior_subsample.m indexes all iterations "
       "with the number of a kept draw)"),
    _b("dime-tune-one-more",
       "DIME keeps tune+1 iterations instead of the last tune, and stops with tune=niter"),
    _b("online-pruning-states-stuck",
       "online sampler at order 2 with pruning: the pruned states are never moved forward"),
    _b("online-student-weights",
       "online sampler: the first-stage Student-t weights square the squared Mahalanobis distance again, with the density of one "
       "variable and the measurement errors alone as scale"),
    _b("online-percentile-index",
       "online sampler with second_resampling: stops unless particles is a multiple of 40"),
    _b("online-subplot-grid",
       "online sampler: the grid of the trajectory figure is too small for 3, 7, 8, 13, ... parameters and the run stops"),
    _b("ms-restrictions-variable-order",
       "svar_identification numbers the variables in the order of the var statement and the data are in the order of varobs: with different orders the wrong coefficients are restricted"),
    _b("ms-labels-variable-order",
       "MS-SBVAR figures name the series, which are in the order of varobs, in the order of the var statement"),
    _b("ms-mdd-negative",
       "ms_compute_mdd reads a negative log marginal data density as -1"),
    _b("ms-oo-replaced",
       "an MS-SBVAR command replaces oo_.ms by the four matrices: stored log densities are lost"),
    _b("ms-mean-center-ignored",
       "ms_compute_mdd(use_mean_center) has no effect: the C program knows the flag by another name"),
    _b("ms-simulation-tag-ignored",
       "ms_irf, ms_forecast and ms_variance_decomposition with simulation_file_tag read the draws of file_tag"),
    _b("ms-mdd-output-tag",
       "ms_compute_mdd(output_file_tag) writes under the simulation tag, over that run's file, and oo_ gets nothing"),
    _b("ms-forecast-data-rows",
       "ms_forecast(data_obs_nbr) cuts the percentiles at the wrong rows"),
    _b("ms-seed-zero",
       "without set_dynare_seed the MS-SBVAR C programs seed themselves at random: no two runs agree"),
    _b("ms-regime-figures-overwritten",
       "MS-SBVAR forecast and variance decomposition figures of all regimes have one file name: only the last stays"),
    _b("ms-forecast-figure-switch",
       "sbvar(indxgforehat) is stored under a name that nothing reads: the forecast figure does not follow it"),
    _b("ms-tex-begin-figure",
       "the MS-SBVAR .tex files have \\end{figure} without \\begin{figure}"),
    _b("ms-irf-variable-list",
       "ms_irf with a list of variables stops ('var_list' undefined)"),
    _b("ms-check-with-cholesky",
       "svar_global_identification_check stops after upper_cholesky or lower_cholesky"),
    _b("ms-transition-restrictions",
       "markov_switching(restrictions=) never reaches the C programs: the transition matrix is the one without restrictions"),
    _b("ms-variance-colours",
       "ms_variance_decomposition(no_error_bands) stops with more than eight variables: it has eight colours"),
    _b("report-vspace-ends-section",
       "report: addVspace in a section of several columns drops every later element of the section"),
    _b("report-compile-errors-ignored",
       "report: with showOutput (the default) a failed LaTeX run is reported as a success under Octave"),
    _b("report-fan-chart-renames-series",
       "report: a fan chart renames the series it draws (the caller's dseries) to 1, 2, ..."),
    _b("report-data-table-title-dropped",
       "report: a table filled with addData does not print its title"),
    _b("report-writecsv-file-name",
       "report: writeCSV writes into the current folder, as dynare_series.csv when no name is given, not <directory>/<name>.csv"),
    _b("report-sur-column-names",
       "create_sur_report always stops: it passes column_names to addTable"),
    _b("report-graph-without-options",
       "report: a graph added without any option cannot be written"),
    _b("report-latex-page-path",
       "report: a latex page is \\input with the directory in front, so that compiling fails unless the directory is '.'"),
    _b("realtime-decomp-forecast-params",
       "realtime_shock_decomposition with forecast_params and a forecast stops: it takes the parameter vector that "
       "dynare_resolve returns sixth for the decision rules"),
    _b("realtime-decomp-backward-model",
       "realtime_shock_decomposition with forecast_params stops in a model without forward-looking variables: "
       "options_.qz_criterium is empty"),
    _b("het-irf-correlated-shocks",
       'heterogeneity_simulate: with correlated shocks a response leaves the shocks correlated with the impulse at zero'),
    _b("het-news-last-shock-lost",
       'heterogeneity_simulate: after a known sequence of shocks a model with leads loses the last period'),
    _b("het-irf-shocks-in-simulation",
       'heterogeneity_simulate: irf_shocks also removes the other shocks from the random path'),
    _b("het-top-of-grid-derivative",
       'heterogeneous agents, two states or more: the derivative of a policy is lost where a choice is at the last grid point'),
    _b("het-dr-j-overwritten",
       'oo_.heterogeneity.dr.J keeps one date where a variable has several and misfiles the auxiliary equations'),
    _b("het-time-iteration-unconverged",
       'heterogeneity_compute_steady_state: policies that have not converged are accepted without a word'),
    _b("het-nan-residuals-pass",
       'heterogeneous agents: a steady state with NaN residuals of the aggregate equations passes the check'),
    _b("het-lagged-input-stops",
       "heterogeneity_solve stops when an aggregate variable has a lag in the agents' equations only"),
    _b("het-steady-state-operator",
       'heterogeneous agents: STEADY_STATE() in the aggregate equations stops the load'),
    _b("het-d-grid-row",
       'heterogeneous agents: grids given as rows stop the run when d.grids is given without that state'),
    _b("q2a-without-name-stops",
       'q2a (annual version of the shock decomposition figures) without name, or with type 0 without gname and tex_gname, stops'),
    _b("q2a-aux-without-realtime-stops",
       'q2a with an auxiliary variable stops without a realtime decomposition'),
    _b("q2a-entry-without-aux-stops",
       'squeeze_shock_decomposition stops when a q2a entry has no aux field'),
    _b("plot-dates-outside-sample-stop",
       'a plot_init_date or plot_end_date outside the sample stops inside the warning meant to report it'),
    _b("q2a-type-4-complex",
       'q2a type 4 of a series that changes sign gives complex numbers'),
    _b("aoa-decomposition-first-year-dropped",
       "plot_shock_decomposition and initial_condition_decomposition with type=aoa start a year late: the first year with a value is left out for "
       "annual levels (q2a.plot=2) and for variables that are annual in the model"),
    _b("decomposition-spreadsheet-names",
       "write_xls leaves the type (qoq, yoy, aoa) out of the file name, against the manual: spreadsheets of different types overwrite each other's sheets"),
    _b("detail-plot-short-range-stops",
       "plot_shock_decomposition(detail_plot) stops with 'index out of bound' when the plotted periods hold fewer than two first quarters (or "
       "Januaries): pydyn draws, with one mark on the axis", noted=True),
    _b("plot-decomposition-forgets-dates",
       "plot_shock_decomposition and initial_condition_decomposition forget the dates of the data that shock_decomposition shows: they number "
       "the periods from 1, and type=aoa takes the sample to start in a first quarter"),
    _b("forecast-decomposition-list",
       "shock_decomposition(forecast_type=...) takes the forecast of the variables in its list only: the others, and the auxiliary variables, "
       "get a forecast of zero, and their initial values the opposite of the shocks"),
    _b("forecast-decomposition-loglinear",
       "with loglinear, shock_decomposition(forecast_type=...) subtracts the steady state in levels from a forecast in logs: the difference goes "
       "to the initial values"),
    _b("forecast-decomposition-trend",
       "shock_decomposition(forecast_type=...) after an estimation: its forecasts hold the observation trends and, with prefilter, the mean of "
       "the data, which the smoothed variables of the decomposition do not: they go to the initial values"),
    _b("conditional-decomposition-all-shocks",
       "shock_decomposition(forecast_type=conditional) stops unless controlled_varexo names every shock of the model"),
    _b("forecast-decomposition-line",
       "the red line of shock_decomposition(forecast_type=...) stands one period late for an unconditional forecast, and outside the figure when "
       "the axis shows dates"),
    _b("smoother2histval-observation-trends",
       "smoother2histval takes the observation trends into the starting values of the model's variables: a forecast from them does not continue "
       "the sample"),
    _b("smoother2histval-prefilter",
       "with prefilter, smoother2histval puts the mean of the data into the starting values of the observed variables, where the model has its "
       "steady state. Without it, forecasts from these starting values are in the units of the model, without the mean of the data; "
       "estimation(forecast=...) gives forecasts at the level of the data"),
    _b("csv-empty-cells-octave",
       "under Octave, Dynare reads empty cells of a .csv data file as zeros, without a message; noted only, pydyn reads them as missing",
       noted=True),
    _b("initval-decomposition-label",
       "initial_condition_decomposition calls its last band, the contribution of all shocks, 'Initial values'"),
    _b("initval-decomposition-file-names",
       'the Excel and .tex files of initial_condition_decomposition have the names of those of the shock decomposition and overwrite them'),
    _b("dseries-backcast-first-variable", "backcast starts every variable from the first variable's first value"),
    _b("dseries-horzcat-tags", "[a, b] gives the variables of b the tag values of a"),
    _b("dseries-merge-tags", "merge gives a tag the values of another tag"),
    _b("dseries-insert-at-end-stops",
       "insert stops when it puts after the last variable one without operation history or with an unset tag; pydyn inserts "
       "in both modes", noted=True),
    _b("dseries-onesided-hp-parameter-stops", "onesidedhptrend with the 'hpfilter' option stops"),
    _b("dseries-onesided-hp-start",
       "onesidedhpcycle with 'hpfilter' starts the filter from the first two values of the HP trend in reverse time order"),
    _b("dime-missing-jacobian",
       "DIME moves transformed parameters and leaves the Jacobian of the transformation out: the draws follow the posterior "
       "divided by the distances to the bounds, not the posterior"),
    _b("online-resampling-threshold",
       "online sampler: the variance of the Liu and West kernel is frozen once the effective number of particles is below "
       "resampling_threshold times the number of periods"),
    _b("occbin-decomposition-forecast-stops",
       "occbin.shock_decomposition with options_.occbin.shock_decomp.nfrcst > 0 always stops: it reads the smoothed variables of periods "
       "after the sample, which the smoother does not have"),
    _b("occbin-forecast-row-cell",
       "occbin.forecast counts the rows of options_.occbin.forecast.SHOCKS0, so of the shocks in a row cell {{'a',..},{'b',..}} it uses "
       "only the first"),
    _b("occbin-forecast-zero-variance-path",
       "occbin.forecast with replications simulates only the shocks with a positive variance: the path that SHOCKS0 gives for another shock "
       "is dropped"),
    _b("particle-zero-variance-shock",
       "every nonlinear filter stops when a shock has the standard deviation 0 (chol of the shock covariance matrix); pydyn runs", noted=True),
    _b("resampling-systematic-ignored",
       "the preprocessor writes nothing for estimation(resampling=systematic), and resampling=none and =generic do not switch each other "
       "off: after an earlier estimation the option of the later one is ignored, or both are on"),
    _b("order-1-after-order-2",
       "an estimation at order 1 after one at a higher order stops: options_.particle.status stays on", noted=True),
    _b("probability2-one-variable",
       "probability2.m sums over the particles instead of the dimensions when the variable has one dimension: with one observed variable "
       "(gf, gmf, nlkf) or one state variable (gf) all particles or sigma points get the same density"),
    _b("occbin-curb-retrench-rounding",
       "OccBin's curb_retrench releases the last period in which the constraint is relaxed only if the relax condition also holds in or after "
       "the last period assumed to bind; at the steady state of the bound rounding decides that, and the search can stop without a solution"),
]
BUGS = {b.id: b for b in _LIST}


class Run:
    """The set of bugs already reported in one run."""
    def __init__(self):
        self._dynare_bug_seen = set()


class _State:
    """The current run: the bugs already reported, and the warning filters in force when the run began (pydyn silences warnings
    inside many numerical blocks; a DynareBugWarning raised there must still obey the user's filters, not those blocks')."""
    def __init__(self, seen, filters):
        self.seen, self.filters = seen, filters
        self.passed = set()         # the messages that quiet_numerics has already let out in this run


_CURRENT: contextvars.ContextVar = contextvars.ContextVar("pydyn_dynare_bug_run", default=None)


@contextlib.contextmanager
def run_scope(obj=None):
    """Make ``obj`` (a Model, a :class:`Run`) the current run; with none, an enclosing run stays current, else a new one starts."""
    cur = _CURRENT.get()
    seen = getattr(obj, "_dynare_bug_seen", None)
    if cur is not None and (seen is None or seen is cur.seen):
        yield
        return
    state = _State(Run()._dynare_bug_seen if seen is None else seen, list(warnings.filters) if cur is None else cur.filters)
    tok = _CURRENT.set(state)
    try:
        yield
    finally:
        _CURRENT.reset(tok)


def scoped(fn):
    """Decorator: a call of ``fn`` is one run (unless it is made inside another run) for the once-per-run rule."""
    import functools

    @functools.wraps(fn)
    def inner(*a, **k):
        with run_scope():
            return fn(*a, **k)
    return inner


def message(bug, replicate):
    api = f" (or {bug.api})" if bug.api else ""
    head = f"this run reaches a believed Dynare 7.2 bug: {bug.title}."
    ref = f' See docs/DYNARE_BUGS.md, #{bug.anchor}.'
    if replicate:
        return (f"{head} replicate_dynare_bugs=True: pydyn is REPRODUCING the bug (Dynare's output). For the corrected behaviour "
                f"(the default) leave replicate_dynare_bugs out or set it False{api.replace('=True', '=False')}.{ref}")
    return (f"{head} pydyn uses the corrected behaviour (the default). To reproduce Dynare's output use "
            f"pydyn.dynare(..., replicate_dynare_bugs=True){api}.{ref}")


_HOLDING: contextvars.ContextVar = contextvars.ContextVar("pydyn_quiet_numerics", default=False)
_PASSED_REGISTRY: dict = {}         # Python's once-per-location rule, outside a run


def in_dynare_run() -> bool:
    """Whether the caller works for a run of :func:`pydyn.dynare` (or one of its once-per-run states), not for a user of the functions."""
    return _CURRENT.get() is not None


@contextlib.contextmanager
def quiet_numerics():
    """Silence a block's numerical noise (RuntimeWarnings, singular-matrix messages) without swallowing what is meant for
    the user: a UserWarning (DynareBugWarning and pydyn's notices are ones) or a ParallelFallbackWarning raised in the block
    is held and issued when the block ends, under the filters in force then (inside a run: those in force when the run
    began), once per run and text. Use it instead of ``catch_warnings`` + ``simplefilter("ignore")`` around any work that
    can reach a user message."""
    if _HOLDING.get():                  # the block around this one holds the messages and issues them
        yield
        return
    from scipy.optimize import OptimizeWarning
    from ._parallel import ParallelFallbackWarning
    from .reflapack import OctaveSingularWarning
    held, per_line, pid = {}, {}, os.getpid()

    def hold(message, category, filename, lineno, file=None, line=None):
        if os.getpid() != pid:          # a worker process forked inside the block: nobody would read ``held`` there
            sys.stderr.write(warnings.formatwarning(message, category, filename, lineno, line))
            return
        key = (category, str(message))
        if key not in held:
            n = per_line[(filename, lineno)] = per_line.get((filename, lineno), 0) + 1
            if n <= 20:                 # one text per draw, with numbers in it, must not print for every draw
                held[key] = (message, filename, lineno)

    token = _HOLDING.set(True)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            warnings.filterwarnings("always", category=UserWarning)
            warnings.filterwarnings("always", category=ParallelFallbackWarning)
            warnings.filterwarnings("ignore", category=OctaveSingularWarning)
            warnings.filterwarnings("ignore", category=OptimizeWarning)
            warnings.showwarning = hold
            yield
    finally:
        _HOLDING.reset(token)
        state = _CURRENT.get()
        for (category, text), (message, filename, lineno) in held.items():
            if state is None:
                warnings.warn_explicit(message, category, filename, lineno, registry=_PASSED_REGISTRY)
            elif (category, text) not in state.passed:
                state.passed.add((category, text))
                with warnings.catch_warnings():
                    warnings.filters[:] = state.filters
                    warnings.warn_explicit(message, category, filename, lineno, registry=None)


def warn_outer(text, category, stacklevel=2, key=None):
    """Issue a warning that pydyn's internal silencing must not swallow (as :func:`dynare_bug` does): inside a run it obeys the
    warning filters in force when the run began, once per run and text (or ``key``); outside a run, Python's own once-per-message rule."""
    state = _CURRENT.get()
    if state is None:
        warnings.warn(text, category, stacklevel=stacklevel + 1)
        return
    key = (category.__name__, key or text)
    if key in state.seen:
        return
    state.seen.add(key)
    f = sys._getframe(stacklevel)
    with warnings.catch_warnings():
        warnings.filters[:] = state.filters
        warnings.warn_explicit(text, category, f.f_code.co_filename, f.f_lineno,
                               module=f.f_globals.get("__name__", "<unknown>"), registry=None)


def dynare_bug(bug_id: str, replicate, run=None) -> bool:
    """Warn that the run reaches the registered bug ``bug_id`` and return ``bool(replicate)``.

    Call it where the buggy and the corrected paths differ for this input: ``if dynare_bug("simpsa-contraction", rep): ...``.
    ``run`` (a Model or :class:`Run`) holds the once-per-run memory; by default the current run (see :func:`run_scope`).
    Outside any run the Python warning filter's own once-per-location rule applies."""
    bug = BUGS[bug_id]
    replicate = bool(replicate)
    state = _CURRENT.get()
    seen = getattr(run, "_dynare_bug_seen", None)
    if seen is None and state is not None:
        seen = state.seen
    text = message(bug, replicate)
    if seen is None:
        warnings.warn(text, DynareBugWarning, stacklevel=2)
    elif (bug_id, replicate) not in seen:
        seen.add((bug_id, replicate))
        f = sys._getframe(1)
        with warnings.catch_warnings():
            if state is not None:
                warnings.filters[:] = state.filters
            warnings.warn_explicit(text, DynareBugWarning, f.f_code.co_filename, f.f_lineno,
                                   module=f.f_globals.get("__name__", "<unknown>"), registry=None)
    return replicate
