# pydyn vs Dynare 7.2: what is still missing

Status: corrected against the code and the acceptance verdicts on 2026-12-03 (earlier text dated 2026-11-25 listed several features as missing that were done in later passes). The per-capability evidence is in `docs/CAPABILITIES_EVIDENCE.md`; where this file and that one differ, that one was written later and checked against the tests. This replaces the option-by-option audit of
2026-11-20, which is in git history: `git show 723a94a:docs/GAPS.md`.

Where to look for the rest:
- What *is* supported, and how each part is validated, is in README.md.
- How Dynare's own test suite fares is in docs/ACCEPTANCE.md.
- The cross-port capability table shared with the Julia port (JDyn) is kept in the claude.ai project "Dynare Conversion" (`claude/capabilities-and-profiling.md`); it is not in this repository and was not checked here.
- Per-capability evidence and caveats: `docs/CAPABILITIES_EVIDENCE.md`.

pydyn's rule is to refuse rather than guess. Everything below either raises a clear error
(`NotImplementedError`, `Unsupported`, `ResultsError`) or, for options, warns once with
`UnsupportedOptionWarning`. Any option, or `options_` field set from MATLAB code, that pydyn does not act on is reported; none is ignored silently.

How options are kept honest (`pydyn/option_policy.py`): for every statement `pydyn.dynare()` runs, each option the Dynare 7.2
preprocessor can emit is classified as *honoured* (pydyn acts on it), *harmless* (it cannot change a number pydyn computes: printing,
figures, the name of an output folder, the choice of a numerical algorithm that gives the same solution; the reason is in
`HARMLESS_REASONS`) or *refused* (Dynare acts on it, pydyn does not: the statement raises a `ResultsError` naming the option).
Some are value-aware: `fsolve_options` is harmless only for Display/AutoScaling-type settings.  `dr=cycle_reduction`/`logarithmic_reduction` with their tolerances (`stoch_simul`, `estimation`, `osr`) and `lyapunov=fixed_point` are honoured.  Options that Dynare 7.2 accepts and never uses (`estimation(noconstant)`, `calib_smoother(updated_covariance)`: `option_policy.NO_EFFECT`) are accepted with a warning. An option the table does not know is refused too, so an option added by a later Dynare is refused until it is classified.
`tools/options_audit.py` rebuilds the ground truth from `DynareBison.yy` and `tests/test_option_policy.py` fails if a table and the grammar
disagree; `tools/options_probe.py` runs a statement with and without an option and reports options whose results do not change
(the check used to confirm "honoured").  The plain API (`pydyn.Model`, the functions of the package) warns at load time about the
refused options of the statements in the file instead of raising.  Options written by MATLAB code (`options_.x = ...`) are covered
by `pydyn.options.HONOURED_MATLAB_OPTIONS` as before.

## 1. Features not implemented

| Area | Missing | Notes |
|---|---|---|
| Solution | (none: orders above 3 and `k_order_welfare` are implemented, `docs/HIGHER_ORDER.md`, `tests/test_higher_order.py`) | The k-order library is not bit-reproducible from call to call at orders >= 3 |
| Solution | `partial_information` | Spectral density (`SpectralDensity.trigger`) works at order 1 |
| Estimation | The online (Liu-West) sampler (excluded by decision); pruning with `cpf`, `gf`, `gmf`, `nlkf` (refused, as Dynare); a smoother for nonlinear filters (Dynare has none). See `docs/NONLINEAR_FILTERS.md` | Order-2 and order-3+ estimation with `sis`, `apf`, `cpf`, `gf`, `nlkf`, `gmf` are implemented (acceptance `particle/`: 10 match, 1 wrong, 1 partial, 2 xfail) |
| Estimation | `mode_compute` 11, 12, 13 and 102 (refused) | 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 101 are ports (`docs/OPTIMISERS_NOTES.md`); whole-file agreement of fminunc (3) and simpsa (10) in the acceptance sweep is `wrong`, solvopt (101) `partial` |
| Estimation | Samplers `dime_mcmc` and `online`; TaRB whole-chain validation | TaRB matches block by block only |
| Estimation | Posterior distribution of `smoothed_state_uncertainty` (refused, `tests/test_posterior_moments.py`) | `filter_covariance` is available for the selected-variables case only; the posterior forms of the rest are in the README |
| Estimation | `analytic_derivation` with `lik_init=4`, with missing observations unless `kalman_algo=2` (Dynare stops), or with trends that depend on parameters (Dynare's score ignores it); `with_epilogue` in `shock_decomposition`, `realtime_shock_decomposition` and `initial_condition_decomposition`; figures after `squeeze_shock_decomposition`; `data(xls_sheet=, xls_range=)` (Dynare ignores them; `estimation(xls_sheet=)` works) | |
| OccBin | Particle-filter options (`filter_particle_*`); `filtered_vars`, `filter_step_ahead`, `filter_covariance`, `observation_trends`, `heteroskedastic_filter` and the diffuse filter with the OccBin smoother | OccBin forecasts are implemented (`pydyn/occbin_forecast.py`, `tests/test_occbin_gaps.py`; random or Sobol bands) |
| Forecasts | `varexo_det` forecasts at order 3 or with pruning (Dynare's own error); `estimation(forecast=)` at order > 1 is as Dynare (no smoother above order 1, `docs/HIGHER_ORDER.md` row 25; not separately tested here) | `forecast` after `stoch_simul` works at orders 1–3 |
| Forecasts | `oo_.dr.ghud`, `ghxud`, `ghudud`, `ghuud` (the varexo_det rule terms) are not produced by `pydyn.dynare()` | Forecast numbers match; 3 acceptance files are `partial` for this reason |
| Optimal policy | `osr` with `opt_algo=101`; Dynare's `evaluate_planner_objective` shock ordering is unconfirmed | `osr` `opt_algo` 1, 3, 4, 7, 8, 9, `osr_params_bounds`, `analytic_derivation` and `mult_elimination` are implemented; acceptance `optimal_policy/OSR`: 7 match, 5 wrong (optimiser path) |
| Extended path | `ep.solve_algo = 11` (PATH); `ep.solve_algo = 10` (LMMCP) with order > 0 and the full tree (`ep.stochastic.algo = 0`), where Dynare pairs the equations with the wrong variables (`replicate_dynare_bugs=True` reproduces it; the sparse tree is right) | Every other `ep.stack_solve_algo` / `ep.solve_algo` runs; sparse-tree, hybrid, Stroud cubature and `extended_path_mc` are implemented; acceptance `ep/`: 13 match, 3 xfail, 1 Dynare failure |
| Perfect foresight | `varexo_det` | |
| Backward models | `histval` with `maximum_lag` > 1 (no evidence either way) | `model_inversion` with leads is implemented (acceptance `model-inversion`: 25 of 25 match) |
| Semi-structural | `pac.estimate` with `particleswarm` (a MATLAB toolbox function; Dynare fails under Octave), PAC lags other than 1 and non-additive residuals (Dynare fails on both); the equation-by-equation tools (`dyn_ols`, `sur`, `pooled_ols`, `pooled_fgls`, `olsgibbs`, `surgibbs`), `cherrypick` and `equation.*`: parked by decision (excluded in the acceptance sweep, see `tools/accept_scope_pydyn.json`) | `pac.estimate.nls`/`iterative_ols` (incl. `annealing`), `var_model`, trend-component models, `var_expectation`, the PAC updates and calls to the model's own generated functions (`example1.dynamic_resid`, `set_auxiliary_variables`, ...) work |
| Toolboxes | `identification` at orders 2–3 (parked by decision; order 1 works, incl. prior Monte Carlo and `advanced`), `dynare_sensitivity` (GSA), `method_of_moments`, `irf_calibration`/`moment_calibration`, Markov-switching SBVAR, BVAR, heterogeneous-agent models | Not started |
| Output | Reporting; LaTeX tables of occbin, forecast, GSA and method of moments, `_Posterior_Mean_` tables, trace-plot loaders and convergence tables | The other LaTeX output is implemented (`docs/LATEX.md`, `tests/test_latex_output.py`) |
| Data | Full `dseries` (transformations, tags, non-MAT formats): partial | `dseries` covers names, dates, arithmetic, lags/leads, field/brace/paren assignment (Dynare's merge rules) and MAT files |

## 2. The MATLAB interpreter and `pydyn.dynare()`

The interpreter runs the MATLAB code people put in `.mod` and steady-state files. It is sandboxed:
- Python builtins are unreachable.
- Helper functions from `addpath` folders are interpreted, never run natively.
- Writes are confined to the model's folder and never overwrite files pydyn did not write, with two exceptions, as in Dynare (never a link, a
  model source or a program): `save_params_and_steady_state` replaces the data file it names, and `save` replaces a `.mat` file and keeps the
  original as `<name>.mat.orig`. Both give a warning.

It deliberately refuses these:
- **Data types and objects:** complex numbers, classes, function handles beyond simple ones, N-d cell and char arrays.
- **Environment and time:** file I/O other than the sandboxed operations (`save`, `delete`, `copyfile`, `mkdir` in the model folder, read-only `isfile`/`isfolder`/`exist`), shell commands, and clock-dependent code (`tic`/`toc`).
- **Random numbers:** generators other than Octave's Mersenne Twister. `rand`/`randn`/`randi`/`randperm` are bit-exact with Octave 8.4, not with MATLAB.
- **Places where Octave and MATLAB disagree or are undocumented:** certain deletions; `sprintf` of negative values with `%u`/`%o`/`%x`; `all(X,dim)` with NaN above the first dimension; `unique` of non-0x0 empties.

These still stop `pydyn.dynare()` (each raises `ResultsError` naming the item):
- **Fields listed here at 2026-11-25; several have been implemented since (struct arrays and `dr.g_0..g_k` exist: README, "Known limits") and the list was not re-tested field by field, so treat it as unverified:**
  - `oo_.dr.g_0`–`g_3` and `pruning` at order 3
  - `oo_.dr.fuu` with `k_order_solver` (Dynare's k-order solver does not store it; the default order-2 path does, and pydyn fills it)
- **Unfilled fields:** `oo_.initval_series` and `oo_.time`.
- **Statements formerly refused, now implemented:** `load_results_after_load_mh` (`results_est.py`, `docs/MH_FILES.md`), `shock_paths` (with both perfect foresight commands, `overwrite` and `exogenize`/`endogenize` included: `tests/test_shock_paths_rf4.py`, `tests/data/review/deterministic/s2_paths*`), `simul(...)`, `filter_decomposition` (`tests/test_refusals_rf2.py`); `smoother_redux` stays refused with a diffuse phase, `heteroskedastic_filter` or correlated measurement errors.

## 3. Numerical differences that are expected

- **Steady states.** Under `pydyn.dynare()` every internal steady-state solve starts from the live `oo_.steady_state` with `options_.solve_algo`, as Dynare's `resol`/`evaluate_steady_state` does, so a point that already satisfies Dynare's tolerance is kept and `oo_.dr.ys` equals `oo_.steady_state`. The plain API polishes to about 1e-12, so it can differ from Dynare at the 1e-5 level on badly scaled models.
- **Optimisers.** The optimisers are ported and follow Dynare's path until rounding noise separates them (in Octave mode the traced runs agree call for call; see `docs/WRONGS_NOTES.md`, round 6). On flat likelihoods or chaotic paths the stopping points can still differ: in the acceptance sweep 30 files are `wrong` and 38 `partial`, many for this reason (`tools/accept_known.json`). The tests state each tolerance and its cause.
- **Ill-conditioned models.** For example, on `nk_baseline` the decision rules agree to about 2e-9, not 1e-12.

## 4. Dynare 7.2 defects found

Where Dynare 7.2 has what looks like a defect, pydyn gives the corrected result by default and `pydyn.dynare(..., replicate_dynare_bugs=True)` reproduces Dynare's. The registry
(`pydyn/dynare_bugs.py`) holds every one with its id; each has a README subsection (`#dynare-bug-<id>`, section "Dynare bugs pydyn corrects"), a `DynareBugWarning` where a run reaches it,
and a test of both modes. A summary of the ones found in the ports, by area:

- **Steady state**: `dynare-solve-block-columns` (solve_algo 2/4 on structurally singular systems), `backward-initial-guess-redraw`.
- **Smoother, posterior statistics**: `smoother-multivariate-diffuse`, `smoother-univariate-uncertainty`, `filter-initial-state`, `pm3-filtered-variables-step`,
  `pm3-k-step-ahead-variances`, `posterior-smoother-auxiliary-loglinear`.
- **Estimation**: `check-calibrated-covariances-no-correlation`, `mcmc-jumping-covariance-file`, `dsge-var-sample-size`, the analytic-derivation defects (`ad-*`),
  `csminwel-analytic-gradient`, `simpsa-contraction`, the Metropolis-file defects (`mh-*`).
- **Forecasts**: `forecast-hpd-bands-trend`, `forecast-prefilter-var-list`, `posterior-measurement-error-cholesky`.
- **Particle filters**: `particle-resampling-threshold`, `particle-sis-generic-no-resampling`, `particle-stratified-resampling`, `particle-apf-student-weights`,
  `particle-iterate-law-of-motion`, `particle-auxiliary-pruning`, `particle-smooth-resampling`, `particle-pruned-initial-state`,
  `particle-initialization-2-finite-check`, `nonlinear-singular-initial-covariance`.
- **Other nonlinear filters**: `nlkf-predictive-density`, `gf-measurement-timing`, `gf-weight-floor`, `gmf-measurement-timing`, `gmf-component-covariances`,
  `gmf-shock-mixture-variance`, `cpf-proposal-state-space`, `cpf-murrayjonesparslow-timing` (`docs/NONLINEAR_FILTERS.md`).
- **OccBin**: `occbin-write-regimes-rows`, `occbin-inversion-filter-rng`, `occbin-check-ahead-periods`.
- **Backward models**: `backward-lagged-exogenous-history`.
- **Epilogue**: `epilogue-six-decimal-rounding` (the six-decimal rounding and the lead read as a lag).
- **Optimal policy**: `korder-welfare-index-order` (`evaluate_planner_objective` at order 2; all of Dynare's tests have one shock, so it is unconfirmed there).

Reproduced by default, without a switch, because they are intended or the owner has not decided (`AGENT_REPORT.md`, "needs the owner's decision"):
- `estimated_params` bounds apply during MCMC although the manual says they only help the optimiser.
- `gf` and `nlkf` with sigma points use no resampling options (intended: the nodes are deterministic).
- `merge` of two dseries sorts the variable names (`unique(..., 'last')`).

**Behaviour of Dynare that pydyn follows, or leaves out without a warning** (owner's decisions, 23 Dec 2026)
- *`sub_draws` carries over (as Dynare, both modes).* A `sub_draws` that is not set is worked out from the draws of the first estimation that needs it and stored in
  `options_`; later estimations use that number, however many draws they have. Set `sub_draws` in the later command to change it.
- *`oo_.autocorr` after a longer `ar`.* Dynare keeps the cells of the earlier run beyond the new `ar`. pydyn's `oo_.autocorr` has the cells of the last run only;
  `replicate_dynare_bugs=True` keeps the old ones. No warning.
- *`noprint` after `prior irfs(distribution)`.* Dynare leaves `options_.noprint = 1` (unless `moments(distribution)` is asked for in the same command), so later
  commands print nothing. pydyn leaves `noprint` as it was; `replicate_dynare_bugs=True` does as Dynare. No warning.
- *Empty cells of a `.csv` data file (both modes).* pydyn reads them as missing observations, as Dynare does under MATLAB. Dynare under Octave reads them as 0
  (`csvread`).

**Dynare's own test suite**
- Several test files call functions absent from 7.2.
- Some files are missing from `meson.build`.
