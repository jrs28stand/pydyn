# What stands behind each option pydyn refuses (25 Dec 2026)

Branch options-review (from ms-sbvar). Dynare 7.2 under Octave 8.4.

**Classes.** A = clear-cut: Dynare works and pydyn can simply do the same. B = a judgement call for the owner.
C = keep refusing: Dynare stops too, or the setting means nothing in pydyn.

**"Dynare" column.** *works* / *stops* / *no effect* (reads it or not, results identical) / *wrong*.
**R** = found by running a small case in Octave (cases in /home/claude/audit/cases/options), **S** = from Dynare's source.
**Hours** are for one coding agent, to pydyn's usual standard (port, tests with Octave's numbers, docs).
Left out: the `ms.*` and `heterogeneity.*` fields.

## Summary

| Class | Rows | Hours if all done |
|---|---|---|
| A (clear-cut) | 31 | about 45 (of which the OccBin smoother, OccBin figures and dseries are 15) |
| B (judgement) | 8 | see below |
| C (keep refusing) | 23 | 0 |

A row can cover a family of names (for example all `simpsa.*` settings).

## Done so far (step 2)

14 of the A rows are done: `model_comparison`; the start at the prior mode; the harmonic-mean tolerance;
`updated_covariance`; `analytic_Hessian`; `conditional_likelihood.order`; `simpsa.*`; the cmaes log settings;
`forecast` with `varexo_det` and `loglinear` (a pydyn bug: it returned NaN); `solve_randomize_initial_guess`;
`simul.incomplete_lu.*`; `check_jacobian_singularity` with expectation errors; the MATLAB-line fields without effect;
the `occbin_setup` particle-filter sub-settings. Their rows below describe the state before this work.
The other A rows are still refused.

## Done on branch options-2

- **Posterior analyses after `hssmc` / `dsmh`** (`smoother`, `filtered_vars`, `filter_step_ahead`, `forecast`,
  `bayesian_irf`, `moments_varendo`) are ported and match Octave (`tests/test_smc_posterior.py`). As in Dynare, the
  classical smoother and forecast run afterwards and overwrite `oo_.SmoothedVariables` and the like (SMC leaves
  `mh_replic=0`). Still refused, because Dynare stops: with `dsmh`, `moments_varendo`, `bayesian_irf`, and `sub_draws`
  below the number of particles; `posterior_function` after `hssmc`, `dsmh` or `online`.

- **Posterior distributions of `filter_covariance` and `smoothed_state_uncertainty`** are ported and match Octave
  (`tests/test_smoother_bands.py`). Still refused with OccBin: its smoother draws the initial state at random.

- **`dsge_var` with `prefilter` and with `mode_compute=5`** work and match Octave (`tests/test_dsge_var_options.py`).

- **`smoother_redux` after a diffuse phase and with correlated measurement errors** works and matches Octave
  (`tests/test_smoother_redux2.py`). Still refused: with `heteroskedastic_filter`, where Dynare 7.2 is wrong in three
  places (the updated static variables and their smoothed uncertainty use the first period's shock covariance, their
  k-step variances are zero; shown against its own smoother without `smoother_redux`), so it is not worth reproducing;
  with `filter_decomposition`; and a diffuse phase together with correlated measurement errors.

- **OccBin smoother with `heteroskedastic_filter` and with `observation_trends`** works and matches Octave
  (`tests/test_occbin_smoother_opts.py`). Still refused: `filter_step_ahead` beyond 1 and `filter_covariance` (they need
  the k-step forecasts and covariances of every regime update inside the piecewise Kalman filter, its compiled part
  included: about a day's work for two rarely used outputs) and the diffuse filter (pydyn has no diffuse piecewise
  Kalman smoother).

- **`occbin.plot_irfs` and `occbin.plot_regimes`** draw their figures and LaTeX files (`tests/test_occbin_plots.py`).
  `plot_regimes` used to be skipped without a word. `occbin.make_chart` still draws nothing.

- `options_.occbin.likelihood.status = false` (linear likelihood): done. It was silently ignored before.
- **`options_.DynareRandomStreams.seed` written by a MATLAB line** seeds the chains and samplers, as in Dynare (equal to
  Octave). `global_stream` has no effect. `algo` stays refused: it would switch Octave to other generators.
- **`mode_file` with `online`, `dime_mcmc`, `hssmc`, `dsmh`** gives the starting values, as in Dynare (equal to Octave).
- **`options_.smc_posterior_mode_estimation`** (`hssmc`, `dime_mcmc`): equal to Octave. With `dsmh` and `online` Dynare stops.
- **`dseries`**: the common transformations and statistics (cumulation, differences, growth rates, `center`, `detrend`, HP
  filter, `round`, `mean`, `std`, `rename`, `pop`, `remove`) match Octave.
- **`prefilter` with the online sampler at order 1**: equal to Octave.
- **`nonlinear_filter_initialization=2` with the online sampler** (orders 1 to 3): equal to Octave. At order 1 the online
  sampler also ignored `nonlinear_filter_initialization=3` and `resampling_threshold` without saying so; both are honoured now.
- **`kalman_algo=4` with correlated measurement errors** already worked, also with `heteroskedastic_filter` (equal to Octave,
  `tests/test_more_options.py`); the row was out of date. With `filter_covariance` or `smoothed_state_uncertainty` Dynare stops there.

## B: the owner decides

| # | What | The choice | Recommendation |
|---|---|---|---|
| B1 | OccBin particle filter: `options_.occbin.filter.particle.*`, `occbin.posterior_importance_sampling` | **Done, 25 December 2026** (`docs/OCCBIN_PPF.md`). `occbin_setup(particle_filtering, filter_particle_*)` is accepted with a message: Dynare does not copy these options, so the statement does nothing. | Still refused: `ensemble_kalman_filter=true` (Dynare stops). |
| B2 | `analytic_derivation` with `lik_init=4`, or with trends that depend on parameters | Dynare runs and its score is wrong. Reproduce the wrong score in Octave mode and give the right one by default (about 4 h), or keep refusing. | Keep refusing. Dropping `analytic_derivation` gives the same estimate with a numerical gradient. |
| B3 | `prefilter` with the nonlinear filters (order 2 or 3) | Settled by running it: Dynare 7.2 stops ("particle filtering does not support the prefilter option"), also for the online sampler. pydyn stops too. The online sampler at order 1 runs in Dynare and now in pydyn (equal to Octave). | Nothing to decide. |
| B4 | With a nonlinear filter (order 2 and above): `heteroskedastic_filter`, `endogenous_prior`, `observation_trends`, `dsge_var` | **The first three are done, 25 December 2026**, as extensions of pydyn (`docs/NONLINEAR_FILTERS.md`). Correction: Dynare 7.2 does not ignore them all. It stops with `heteroskedastic_filter` and `observation_trends` (R) and ignores only `endogenous_prior` (R). With `replicate_dynare_bugs` pydyn stops and ignores in the same way. | Still refused: `dsge_var` (Dynare evaluates the linear DSGE-VAR instead); `endogenous_prior` above order 3 unless `endogenous_prior_variances = 'first_order'`; `smoother` and `forecast` together with these options. |
| B5 | `ms_irf`, `ms_forecast`, `ms_variance_decomposition` with `free_parameters` | Dynare reads it nowhere and uses the estimated parameters. Accept with a warning, or keep refusing. | Keep refusing: the user would get different numbers from those they asked for. |
| B6 | `write_xls` in `plot_shock_decomposition` and `initial_condition_decomposition`; `occbin_write_regimes_xls` | **Done**: the spreadsheets are written (`pydyn/xlswrite.py`). | Nothing to decide. |
| B7 | `cmaes.Resume` (MATLAB line) | Needs cmaes to save its state file and read it back (about 4 h), or keep refusing. | Keep refusing. |
| B8 | Whole-chain validation of TaRB | **Done**: `fs2000_tarb`, `fs2000_recover_tarb` and `cet_tarb` match in the acceptance sweep, every compared field. | Nothing to decide. |

## A: clear-cut

### Estimation

| Name | What it does | Dynare | pydyn has the method? | Effort |
|---|---|---|---|---|
| `model_comparison` command (and `options_.mc_marginal_density`) | Posterior odds of several estimated models | works (S, Dynare's test fs2000_model_comparison) | yes (`posterior.model_comparison`) | small, 2 h |
| `options_.initialize_estimated_parameters_with_the_prior_mode` | Start the mode search at the prior mode | works (S, set_prior.m) | yes | small, 0.5 h |
| `options_.marginal_data_density.harmonic_mean.tolerance` | Tolerance of the harmonic-mean marginal density | works (S) | yes (an argument) | small, 0.3 h |
| `updated_covariance` (estimation, calib_smoother, shock_decomposition) | Asks for the covariance of updated variables | no effect (R: identical; no filter reads it) | nothing to do | small, 0.3 h |
| `options_.analytic_Hessian` | How the Hessian is built with analytic derivatives | no effect on estimates (R: '', full, opg, asymptotic give identical mode and std with mode_compute 5; bad value: error) | yes | small, 0.5 h |
| `options_.conditional_likelihood.order` | Order of the conditional likelihood | works, oddly: any value but 1 gives the ordinary likelihood (R) | yes | small, 0.3 h |
| `options_.simpsa.*` (8 settings) | Settings of the simpsa optimiser (mode_compute=10) | works (S) | yes (port takes them through `optim=`) | small, 1 h |
| `options_.cmaes.LogModulo`, `.LogTime`, `.SaveVariables`, `.WarnOnEqualFunctionValues` | Logging, saving and warnings of cmaes | no effect on numbers (S) | nothing to do | small, 0.3 h |
| Estimated initial states with: the slice sampler's `maximize` and multimodal rotated options, prior restrictions | Rare combinations. (With the heteroskedastic or the diffuse filter Dynare stops, and so does pydyn; newrat cannot occur: the option is for the slice sampler only) | works or unknown (S, not run) | partly | left refused: more than two hours |

### Solution, forecasts, smoother

| Name | What it does | Dynare | pydyn has the method? | Effort |
|---|---|---|---|---|
| `varexo_det` with `loglinear`: forecast | Forecast with known future shocks, log-linear model | works (R) | yes. **pydyn returns NaN silently for `forecast` after `stoch_simul(loglinear)`: a pydyn bug** | small, 1 h |
| `options_.solve_randomize_initial_guess = false` | Do not redraw a bad starting point of the steady state | works (R: stops where the default redraws) | yes | small, 0.5 h |
| `options_.plot_shock_decomp.q2a` | Annual squeeze of a quarterly realtime decomposition | works (S) | no: needs `annualized_shock_decomposition.m` (340 lines), `quarterly2annual` and the `aoa` plot, which only act on a realtime decomposition. Left refused: more than two hours | large, 4 h |

### OccBin

| Name | What it does | Dynare | pydyn has the method? | Effort |
|---|---|---|---|---|
| OccBin smoother with `filter_step_ahead` > 1, `filter_covariance`, diffuse filter | Smoother outputs under occasionally binding constraints | works (S; GAPS) | linear versions only | large, 6 h |
| `occbin.posterior_importance_sampling` with `filter='pkf'` or `'ppf'` | Weight an earlier chain again with an OccBin likelihood | works (R); its `occbin_setup` options do nothing | **done** (`docs/OCCBIN_PPF.md`) | - |
| `occbin_setup(filter_particle_...)` | Settings of the OccBin particle filter | no effect (R): `occbin.setup` does not copy them, not even `particle_filtering` | accepted with a message that names the line to write | - |
| `occbin.make_chart` | Free-form chart helper | works (S) | draws nothing | medium, 3 h |

### Perfect foresight, other

| Name | What it does | Dynare | pydyn has the method? | Effort |
|---|---|---|---|---|
| `options_.simul.incomplete_lu.*` (MATLAB line) | Preconditioner settings of the iterative solvers | works (S) | yes, already read; only the refusal blocks it | small, 0.3 h |
| `check_jacobian_singularity` with expectation errors | Diagnostic of a singular Jacobian | works (S) | yes (ordinary solver) | small, 0.5 h |
| Settings read nowhere or overwritten before use: `trunc`, `ep.replic_nbr`, `ep.stochastic.method`, `lmmcp.lb/ub`, `global_init_file`, `irf_matching_file.path`, `occbin.shock_decomp.i_var`, `occbin.simul.irfshock`, `plot_shock_decomp.` `endo_names`, `endo_names_tex`, `init_cond_decomp`, `initval`, `orig_varlist`, `steady_state`, `zfull`, `expand`, `filepath`, `opt_gsa.*` (except `.identification`), `options_ident.*`, `number_of_observed_variables`, `obs_nbr` | A MATLAB line writes a field that Dynare never uses from there | no effect (S) | nothing to do: say "no effect" instead of refusing | small, 1 h |
| The rest of `dseries` (`chain`, `backcast`, `insert`, other filters, tags, spreadsheets) | Rare transformations and formats | works | the common ones are done | large, 4 h; left refused |

## C: keep refusing

| Name | What it does | Why keep refusing |
|---|---|---|
| `deterministic_trends` block | Trend slopes | Dynare stops: "structure has no member 'endogenous_names'" (R) |
| `generate_irfs` block | Groups of shocks for IRFs | Dynare stops: cell == scalar (R); nothing reads the field either |
| `estimation(proposal_distribution=...)` | Proposal of the sampler | Dynare stops on the generated driver line (R) |
| `lmmcp` with `linear_approximation` or `model(linear)` | Complementarity on a linearised model | Dynare stops: "structure has no member 'lb'" (R) |
| `online` sampler with missing data | Online particle filter | Dynare does not handle them |
| `stack_solve_algo` 8, 9, 10; `solve_algo` 11 / `ep.solve_algo` 11; `options_.mcppath*` | External solvers (ParU, PARDISO, PATH) | Not available to Dynare under Octave either |
| `mode_compute` 11, 12, 102, 13 outside method of moments; `options_.particleswarm.*` | Optimisers from MATLAB toolboxes | Octave does not have them |
| `partial_information` with spectral density, `varexo_det`, discretion, forecast | Partial information | Dynare stops |
| Identification above order 3; with measurement errors; some Monte Carlo combinations | Identification limits | Dynare stops with the same messages |
| `analytic_derivation` with missing data unless `kalman_algo=2` | | Dynare stops |
| Pruning with `cpf`, `gf`, `gmf`, `nlkf`; nonlinear smoother; `cpf_weights=murrayjonesparslow` with cubature; `resampling` methods Dynare lacks; `apf` with smooth resampling | Particle filters | Dynare stops, or uses a matrix of the wrong meaning |
| `loglinear` with OccBin | Log-linear occasionally binding constraints | Dynare's results are incoherent (wrong) |
| Inversion filter's `filtered_vars` and covariances; OccBin with `kalman_algo=5` | | Dynare switches them off / runs a different filter |
| `varexo_det` forecasts at order 3 or with pruning; `estimation(forecast=)` above order 1; `varexo_det` in perfect foresight | | Dynare stops |
| `osr` `maxit`/`tolf` with `opt_algo` other than 4 | | Dynare stops |
| `options_.shock_decomp.forecast_params` | Parameters for the forecasts of the realtime decomposition | Dynare stops: "matrix cannot be indexed with ." (R); `dynare_resolve` returns the parameters where the decision rules are expected |
| `options_.saopt.maximizer_indicator`, `options_.solveopt.minimizer_indicator` | Internal direction switches of two optimisers | Changing them makes the optimiser maximise the minimand |
| `options_.block`, `options_.bytecode` set by a MATLAB line | Switch solver code paths after preprocessing | pydyn takes them from the model block; the files Dynare would need are not generated |
| `options_.steadystate_flag`, `likelihood_base_value`, `prior_restrictions.*`, `simul.first/last_simulation_period.freq/time`, `opt_gsa.identification` | Internal state that Dynare sets itself | Not a user setting (pydyn handles `<model>_prior_restrictions.m` directly) |
| `options_.ep.accuracy*` | Settings of `ep_accuracy_check`, a function pydyn does not offer | Meaningless without the function (port it on request, about 4 h) |
| `UseParallel` for optimisers other than fmincon/fminunc; optimiser options unknown to a port | Parallel gradients; options of Octave's optimisers | Refused with a clear message; no numbers depend on parallelism |
| PAC lags other than 1, non-additive residuals, `pac.estimate` with `particleswarm` | Semi-structural | Dynare stops |
| MATLAB language constructs the interpreter lacks (GAPS section 2) | Not options | On demand |

## Not options
The `raise` sites in `matlab.py`, `results_bwd.py`, `results_mi.py`, `results.py` and similar guard MATLAB code in .mod files
(file access, unusual call forms of Dynare's functions). They are GAPS section 2: ported on demand.
