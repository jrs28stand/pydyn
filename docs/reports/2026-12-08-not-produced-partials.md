# Acceptance files that were partial because pydyn did not produce a field (2026-12-08)

Baseline: `/home/claude/sweep_wb/_verdicts.json` (pydyn main 53d9e49). After: runs of this copy on 2026-12-08 in Octave mode with Dynare's
bugs reproduced (`tools/accept_pydyn.py ... --jobs 1 --force`, `tools/accept_compare.py ... --scope tools/accept_scope_pydyn.json`).
Rerun and compared with the baseline: every file below, plus the folders `forecast/`, `stochastic_simulations/`, `occbin/`,
`discretionary_policy/`, `estimation/slice/`, `estimation/hssmc/`, `particle/`, `dsge-var/` and the `estimation/fs2000*` files.
No file got worse: the only differences from the baseline are the ones in the table.

| file | before | after | what was missing |
|---|---|---|---|
| `forecast/forecast_test_AR1_varexo_det` | partial (1 row not produced) | match (26) | `dr.ghud` |
| `forecast/forecast_test_AR1_varexo_det_order_2` | partial (4) | match (35) | `dr.ghud`, `ghxud`, `ghudud`, `ghuud` |
| `forecast/fs2000_forecast_varexo_det` | partial (1) | match (69) | `dr.ghud` |
| `stochastic_simulations/example1_noprint` | partial (`dr`) | match (10 + 1 ignored) | the whole `oo_.dr` |
| `estimation/slice/bf` | partial (2) | match (5) | `dr.order_var`, `dr.inv_order_var` |
| `estimation/hssmc/dsge_base_hssmc`, `particle/dsge_base_HSSMC` | partial (1 each) | match (141 + 1 ignored each) | `posterior.optimization` |
| `particle/first_spec_MCMC` | partial (72) | match (848) | `PosteriorIRF.dsge.*` of the 6 non-observed variables |
| `estimation/fs2000` | partial (20 not produced) | partial: 472 match, 54 skipped, 0 not produced | `Smoother.occbin`, `SteadyState`, `TrendCoeffs`, `Trend.<14 variables>`, `Init_State_Vector`, `Constant` |
| `dsge-var/dsgevar_forward_calibrated_lambda`, `_estimated_lambda` | partial (1 not produced each) | partial: 0 not produced; the rest is skipped rows | `oo_.dsge_var` |
| `estimation/slice/fs2000_estimate_initial_states` (the refusal; the id has no file named `estimate_initial_states_endogenous_prior`: that is the option) | refused | refused (not done, see open items) | |

"Skipped" rows are the ones evaluated at another optimiser end point (the other agent's area); the dsge-var rows I added
(`dsge_var.posterior_mode.*`) show up there except `prior.ArtificialSampleSize` and `prior.DF`, which match exactly.

## What was ported, and where Dynare does it

1. **varexo_det terms when `exo_det_length = 0`** (`pydyn/varexo_det.py`, `pydyn/results_oo.py::_exo_det_rules`).
   `stochastic_solvers.m` does `dr.ghud = cell(dr.exo_det_length,1); dr.ghud{1} = -M1*fudet;` and the same for `ghxud{1}`,
   `ghuud{1}`, `ghudud{1,1}`: with a `varexo_det` variable but no deterministic shock on it (`exo_det_length = 0`) the cell grows to one
   element, so Dynare's `oo_.dr.ghud` holds the first term while `exo_det_length` stays 0 (`ghudud` is then 1x1, `ghuud` 1x1).
   pydyn computed the term only for `L > 0` and wrote an empty cell. It now builds `max(L, 1)` terms and keeps `exo_det_length = L`
   (`simulate` is unchanged: it loops over `exo_det_length`). Test: `tests/test_varexo_det.py::test_no_deterministic_shock_still_has_first_terms`.
2. **`oo_.dr` after a failed first-order solution** (`pydyn/perturbation.py`, `pydyn/results_oo.py::_failed_dr`).
   `example1_noprint` has `alpha = -0.36` ("to generate an error", said the .mod file): the Blanchard-Kahn conditions fail, `stoch_simul(noprint)`
   returns silently, and `oo_.dr` is what `resol` returned: `set_state_space`'s `inv_order_var`/`order_var`, then `ys`, `ghx = []`,
   `ghu = []`, `state_var`, `eigval`, `sdim`, `edim` as `dyn_first_order_solver.m` had stored them before it returned info 3/4/5
   (info 7: `eigval` only; reduction failure: no eigenvalues; purely backward model: also `ghx`, `ghu`, `full_rank`, as the simplified branch
   of `stochastic_solvers.m` sets them). pydyn used to return with `oo_.dr` empty. `BlanchardKahnError.partial` now carries those fields.
   Not covered (the fields are left out rather than guessed): a steady-state failure (Dynare's `dr.ys` is whatever
   `evaluate_steady_state` returned) and `loglinear` models (Dynare logs `dr.ys` also on failure). Test: `tests/test_failed_dr.py`.
   The `ys` of this file (about 1e-9 noise around 0, a Newton run from `oo_.steady_state`) matched Octave's.
3. **`occbin_constraints` runs `oo_.dr = set_state_space(oo_.dr, M_)`** (`OccbinConstraintsStatement::writeOutput`, preprocessor
   `ComputingTasks.cc:5429`). `estimation/slice/bf` has its estimation under `if ~isoctave`, so the Octave reference only has what the
   statements before it wrote: `order_var`, `inv_order_var` and `check`'s `eigval`. New `set_state_space_dr` in `results_oo.py`,
   called from `results.py::declare`. Test: `tests/test_failed_dr.py::test_occbin_constraints_sets_state_space_in_dr`.
4. **SMC samplers store `oo_.posterior.optimization.{mode,Variance,log_density} = []`** (`dynare_estimation_1.m`: the mode is stored only
   `if ~issmc(options_)`; the three fields are initialised to `[]` before). `results_est.py`. Test: `tests/test_failed_dr.py::test_smc_sampler_leaves_posterior_optimization_empty`.
5. **`PosteriorIRF` variable list** (`results_post.py::_bayesian_irf`). `PosteriorIRF.m` uses `options_.varlist`, the result of
   `check_list_of_variables.m` in `dynare_estimation.m`: the list after `estimation`, or the `consider_all_endogenous...` selection, or (neither,
   with `bayesian_irf` asking for variables, `nointeractive`/empty input) all original endogenous variables; with `dsge_var` and
   `bayesian_irf` always `varobs`. pydyn used `varobs` unless a list was given, so `consider_all_endogenous` produced only the 2 observed variables'
   IRFs. The draw order is unchanged (the first_spec_MCMC chain and the 2 observed variables' rows still matched before and after).
   Behaviour change to note: `bayesian_irf` with no list and no `consider_*` option now gives all original endogenous variables, as Dynare does
   (previously `varobs`).
6. **`oo_.dsge_var.posterior_mode.{PHI_tilde, SIGMA_u_tilde, iXX, prior}`** (`dynare_estimation_1.m`, `if options_.dsge_var` after the Laplace
   approximation: one more evaluation of `dsge_var_likelihood` at the mode with 11 outputs). `pydyn/dsge_var.py::minus_loglik` now also returns
   the 11th output (`SIGMA_u_star`, `PHI_star`, `ArtificialSampleSize = fix(lambda T)`, `DF = ArtificialSampleSize - k - n`, `iGXX_star`;
   Inf for `dsge_var=Inf`); `results_est.py::_dsge_var_at_mode` stores them. Test: `tests/test_dsge_var.py::test_prior_output_of_dsge_var_likelihood`.
   Shared file: `pydyn/dsge_var.py` (additive: one more key in the `extras` dict; the likelihood value is unchanged).
7. **`oo_.Smoother` keeps the fields of an earlier classical smoother** (`results_est.py::_posterior_statistics`). `prior_posterior_statistics.m` sets
   only `oo_.Smoother.loglinear` and `pm3.m` fills its moments field by field, so in `estimation/fs2000` (a classical smoother in an earlier
   `estimation(...)` of the same file, then `load_mh_file` + `smoother`) the final `oo_.Smoother` has `occbin`, `SteadyState`, `TrendCoeffs`,
   `Trend.<variable>`, `Init_State_Vector`, `Constant` next to `TrendCoeff`, `Init_State`, `Trend.Mean...`. pydyn rebuilt the struct from
   scratch (it only kept the old one for the prior case). Test: `tests/test_failed_dr.py::test_posterior_smoother_keeps_earlier_classical_smoother_fields`
   (fails without the change).

Shared-file changes relative to the other agent's areas (optimiser / likelihood paths): `pydyn/dsge_var.py` (above, additive) and
`pydyn/perturbation.py` (attributes on the Blanchard-Kahn error raised by the first-order solver; no numerical path changed). Nothing in
`newrat.py`, `kalman.py`, `estimation.py`, csminwel, the estimation objective.

No Dynare bug was found, so nothing was added to `pydyn/dynare_bugs.py`. (The `exo_det_length = 0` cell growth is Dynare's behaviour, reproduced;
it has no effect on a forecast.)

## Open items

* **`estimation/slice/fs2000_estimate_initial_states` (refused, not ported).** `estimation(..., posterior_sampling_method='slice',
  estimate_initial_states_endogenous_prior, smoother, filtered_vars, consider_all_endogenous)` turns the initial states of the model into estimated
  parameters. Dynare 7.2 needs, none of it in pydyn:
  `dynare_estimation_init.m` (lines 95-120: `M_.endo_initial_state`, `estim_params_.endo_init_vals` / `nendoinit`, `lik_init = 2`,
  `Harvey_scale_factor = 0`) and the parameter layout that follows (`xparam1` = shocks, ME, correlations, skewness, **initial states**, structural
  parameters: `set_parameters_locally.m`, `do_parameter_initialization.m`, `get_posterior_parameters.m`, `display_estimation_results_table.m`,
  `GetPosteriorParametersStatistics.m` lines 340-370, `PlotPosteriorDistributions.m`, `generate_trace_plots.m`);
  `dsge_likelihood.m` (lines 480-490 and 841-847: `init_state_endogenous_prior.m`, the likelihood with a given `a_0_given_tm0`, `likelihood_base_value`);
  `set_Kalman_starting_values.m`, `DsgeSmoother.m` (lines 838-845: the smoother starts from `M_.endo_initial_state.values`);
  `get_init_state_prior.m`, `set_init_state.m` (SVD of the stationary covariance, null-space projection of the draws);
  `posterior_sampler_initialization.m` (lines 210 and 264) and the slice sampler's `draw_init_state_from_smoother.m` (357 lines, which draws
  the initial state by RW-MH around the smoother's estimate and consumes Octave's random stream; `check_posterior_sampler_options.m` line 351 makes
  it the default under this option). pydyn's slice sampler refuses `draw_init_state_from_smoother` / `draw_init_state_with_rotated_slice`
  (`pydyn/samplers.py:220`), its estimation core has no initial-state parameters, and the posterior rows of the reference (a 50-draw slice chain over the
  extended parameter vector) would need the likelihood at the extended vector bit for bit before the chain could match. These touch the likelihood /
  Kalman paths the other agent works on, and I judged it not a safe pass-sized port (several days: parameter layout, filter and smoother start,
  sampler, results tables), so the refusal stays; its message now names the missing pieces (`results_est.py`, same regex as the existing test).
  `estimation/slice/fs2000_estimate_initial_states_log` has no Dynare reference (timeout).
* **Skipped rows** of `estimation/fs2000`, the two `dsge-var/dsgevar_forward_*` files and the other optimiser end-point files are the other agent's.
* `dsge_var` with `bayesian_irf`: the variable list is `varobs` as in Dynare; DSGE-VAR IRF rows were not part of this pass.
* `oo_.dr` after other failures (steady-state failure, loglinear, info 2 `dgges` failure): only `inv_order_var`/`order_var` (or the partial fields listed
  above) are produced, not Dynare's full partial state.
