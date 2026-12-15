# Capabilities and their evidence

What pydyn (Python port of Dynare 7.2) does, per capability, with the test files and acceptance ids that support each claim and the
caveats. Wording is deliberately conservative: a capability is `done` only if a test or an acceptance file compares it with
Dynare/Octave numbers; where only the main options are tested this says so. Built from `/home/claude/capabilities_audit.md` (an audit of
main 6798b42, 2026-12-03), updated to the acceptance verdicts of the sweep with the Octave-mode, Dynare-bugs-reproduced standard
(634 match, of which 232 bit-identical and 402 within their tolerance class / 0 partial / 0 accepted / 0 refused / 0 wrong / 60 dynare-failed / 28 xfail / 12 no-comparison = 734 compared; 113 excluded; 847 files, including the pydyn-specific Smets-Wouters 2007 entry of `tools/accept_extra_entries.json`; full sweep of 15 Dec).

## How to re-check

```
# tests (environment inline; the Dynare 7.2 preprocessor build is required, /usr/bin/dynare-preprocessor is not 7.2)
cd <repo> && PYDYN_CKERNEL=1 PYDYN_REQUIRE_KORDER=1 DYNARE_PREPROCESSOR=<path>/dynare-preprocessor \
  python3 -m pytest -q tests/<file>.py -p no:cacheprovider
# acceptance runner: pydyn runs of Dynare's test suite in Octave mode, then the comparison
python3 tools/accept_pydyn.py --out <dir> --jobs 1 --force --only <test id, e.g. optimizers/fs2000_4>
python3 tools/accept_compare.py <dir> --report <file>          # verdicts per file, tolerance classes
```
`docs/ACCEPTANCE.md` is the generated report of the full sweep; `tools/accept_known.json` holds the project's explanation of each
`wrong` file (these are explanations, not independent proofs); `tools/accept_scope_pydyn.json` lists the excluded files.

## How to read the acceptance numbers

- `match` is strict: every stored field compared, none skipped. `partial` would have skipped fields or fields pydyn does not produce in `oo_`
  (none left). `wrong` has a field that differs (1 file, with an `accept_known.json` entry and a proven cause; see below).
- `dynare-failed` (60), `xfail` (28) and `no-comparison` (12) are in the compared set but carry no evidence about pydyn: 628 files have an actual
  comparison (634 match, 0 partial, 0 accepted, 0 refused, 0 wrong). Of the 634 matches, 232 are bit-identical (every compared value exactly equal) and 402 agree within their tolerance class; most of those differ by 1e-13 or less in absolute terms (operation order in sums and products), the rest sit in the looser classes (perfect-foresight paths 1e-6, numerically solved steady states 1e-5, MCMC and posterior densities). `dennis_1_estim`, accepted by Jacob on 9 Dec, is now a match: the posterior smoother solves with the estimation's `qz_criterium`, as `DsgeSmoother` does. `excluded` (113) files are out of scope by decision, not refused, and not in the 734.
- Tolerances are the comparer's classes (deterministic rtol 1e-8, steady states solved numerically 1e-5, perfect-foresight paths 1e-6; MCMC, noisy-objective and relaxed-pass files use their own classes: see "Relaxed passes" and the rule list in `docs/ACCEPTANCE.md`). A `match` is not "bit for bit".
- Folder counts below are `match/partial/refused/wrong`, then others, from `/home/claude/sweep_wb/_verdicts.json`.

## 1 Model input and preprocessing

| capability | status | evidence | caveats |
|---|---|---|---|
| Preprocessor runner, 7.2 JSON loader | done | whole sweep; `tests/test_options.py`, `tests/test_model_folder_files.py` | Only the 7.2 JSON layout. `matched_irfs` and `estimated_params_bounds` JSON are repaired; `model_comparison` and `colormap=` still fail to load; `shocks(overwrite)` is read from the macro-expanded source |
| parameters, initval, shocks, steady_state_model, model-local and auxiliary variables, equation tags, on-the-fly, macro processor, `model_info` | done | acceptance `equation_tags` 3/3, `on-the-fly` 6/6, `macro_processor` 2/2, `model_info` 3/3, `auxiliary_variables` 1/1, `AIM` 10/10, `block_bytecode` 5/5, `expectations` 4/4; `tests/test_auxiliary.py`, `tests/test_blocks.py` | `block` alone is solved as the default solver: intermediate iterations are not Dynare's; `bytecode` runs Dynare's MEX file (section 6). Unit-test driver files (`run_block_bytecode_tests` etc.) are no-comparison |
| `set_param` / `set_params` re-solve | done | `tests/test_params_derivs.py`, `tests/test_first_order.py` | the README "6 combinations" figure was not re-run |
| dates | done (dates only) | acceptance `dates` 2/2; `tests/test_dates.py` | dates in `initval_file`/`histval_file`/`learnt_in`/controlled paths: stated as not handled, not tested |
| dseries | partial | `tests/test_dseries_unified.py` | names, dates, arithmetic, lags/leads, assignment, MAT files; no transformations, tags, non-MAT formats |
| option policy (honoured / harmless / refused / unknown-refused) | done | `pydyn/option_policy.py`; `tests/test_option_policy.py`, `tests/test_ignored_option_refusals.py` (run, pass) | Refused: estimation 9 options (`dr_cycle_reduction_*`/`dr_logarithmic_reduction_*` tolerances outside `stoch_simul`, `proposal_distribution`, `skewed_kalman.*`, `updated_covariance`), occbin_setup 19 (particle filter, importance sampling), others (`fsolve_options` except display-type, identification 3, ...). Statements outside SPECS (`dynare_sensitivity`, `method_of_moments`, `ms_*`, `bvar`, heterogeneity) are refused whole; no test asserts this |
| Heterogeneous-agent models | not started | `pydyn/model.py` raises `ModelError`; 26 files excluded (`heterogeneity` 20, others) | |

## 2 MATLAB code in .mod files (interpreter)

| capability | status | evidence | caveats |
|---|---|---|---|
| Interpreter subset: control flow, matrices, N-d numeric arrays, 2-D struct arrays, cells, strings, `sprintf`, `error`/`try`, sandboxed file operations | done (documented subset) | `tests/test_matlab_octave_cases.py` (1960 test items over 1951 snippets in `reference/matlab_octave_cases/*_cases.txt`, run: pass), `tests/test_matlab.py`, `tests/test_struct_arrays_rf7.py`, `tests/test_nd_rng.py`; whole `.mod` files in the acceptance sweep | Compared with Octave 8.4 only. The earlier counts (212 files / 180 identical / 31 refused; 617 review cases; 650 cases) are superseded or not reproducible and are no longer used |
| `rand`/`randn`/`randi`/`randperm`, old RANLIB generators | done | `tests/test_octave_rng.py`, `tests/test_nd_rng.py`, `tests/test_old_generators_rf6.py` | bit-exact with Octave 8.4 only, not MATLAB |
| Refused: complex numbers (except complex standard deviations stored in `oo_`), classes, handles beyond simple ones, shell commands, clock | refused | `docs/GAPS.md` section 2 | |
| steady-state files and helper `.m` | done | acceptance `steady_state` 14 match (8 bit-identical), 1 xfail | files and helpers that run interpreted (not translated) warn once (`InterpretedCodeWarning`; README, "Steady states in Python"; `tests/test_interpreted_warning.py`) |
| Fields set from MATLAB code (`oo_.occbin.simul.regime_history`, `oo_.pfwee.controlled_paths_by_period`, `dr.g_0..g_3`, ...) | unverified | README says implemented; the GAPS list of refused fields was not re-tested field by field | |

## 3 Steady state

| capability | status | evidence | caveats |
|---|---|---|---|
| analytic block, numerical, steady-state files, `solve_algo` 0-4, 9, 12, 13, 14, random restarts, homotopy | done | acceptance `steady_state` 13/15 match, `solve_algo_12_14` 12/12; `tests/test_steady.py`, `tests/test_solve_algo2_rf5.py`, `tests/test_steady_random_guess.py`, `tests/test_homotopy_*.py` | wrong: `steady_state/homotopy/homotopy1_test` (Dynare stops at 1e-5; diff 5e-4), `model_diagnostics/example2_block_model_diag` (continuum of steady states). `solve_algo` 5-8, 10, 11 are not claimed |
| steady state under `pydyn.dynare()` follows Dynare's start-point rule | done | `tests/test_steady_state_reuse.py` | the plain API polishes to 1e-12 and differs from Dynare by 1e-5 on badly scaled models |
| `fsolve_options` | refused except display-type | option_policy | |
| `lyapunov=fixed_point` | done in `stoch_simul` only (`lyapunov_fp` ported); refused elsewhere at default tolerance | `tests/test_lyapunov_fp_rf5.py` | |

## 4 Local solution and simulation

| capability | status | evidence | caveats |
|---|---|---|---|
| Order 1: `ghx`/`ghu`, IRFs, simulation, moments, variance decomposition | done | acceptance `decision_rules` 16/16, `stochastic_simulations` 15/15 (`example1_noprint`: a failed `stoch_simul(noprint)` leaves Dynare's partial `oo_.dr`, produced since 2026-12-08), `irfs` 1/1, `moments` 7 match (+1 Dynare failure), `stat_functions` 4/4; `tests/test_first_order.py`, `tests/test_moments*.py` | the README accuracy figures (1e-13 rules, 1e-15 IRFs) were measured once; the tests assert 1e-9 |
| Order 2 (Dynare's default algorithm; C++ `korder`) | done | `tests/test_second_order.py`, `tests/test_korder.py`, `docs/SECOND_ORDER_NOTES.md` | |
| Orders 3-7, pruning, GIRFs, forecasts | done | `tests/test_higher_order.py`, `tests/test_irf_higher_order.py`, `docs/HIGHER_ORDER.md` rows 1-12 | the k-order library is not bit-reproducible from call to call at orders >= 3; "bit for bit" holds for small references only |
| Simulated moments | done; bit-identical to Octave only in Octave mode and only for the plain moments (mean, variance, skewness, kurtosis, correlations, autocorrelations, variance-decomposition `var`) given a series | `tests/test_sim_moments_octave.py` (one stored series) | not covered: HP/band-pass filters, measurement-error draw, shock inversion in the decomposition; not claimed for moments of series simulated at order >= 3 |
| Theoretical moments (HP, band-pass, pruned order 2 and 3) | done | `tests/test_moments.py`, `tests/test_moments3.py`, `tests/test_pruned_ss_rf4.py` | none above order 3, as Dynare |
| `loglinear` | done | acceptance `loglinear` 6/6; `tests/test_loglinear.py` | order 1 only, as Dynare |
| `dr=cycle_reduction` / `logarithmic_reduction` | done in `stoch_simul` | acceptance `decision_rules/first_order/walsh`, `fs2000_cr`; `tests/test_reduction.py` | the unit-test drivers `cyclereduction`/`logarithmicreduction` are no-comparison; refused for tolerances in other statements |
| `varexo_det` in stochastic models | done at orders 1-2 | `tests/test_varexo_det.py` (incl. the `exo_det_length = 0` case); acceptance `forecast/*varexo_det*`: 5 match (`dr.ghud`, `ghxud`, `ghudud`, `ghuud` included) | order 3 and above: Dynare's k-order solver computes no varexo_det terms (refused as Dynare does) |
| `oo_`/`M_`/`options_` results layer | done with gaps | acceptance (above) | not produced: `dr.restrict_var_list`/`restrict_columns` (3 files: `kalman_filter_smoother/compare_results_simulation/fs2000`, `..._loglinear`, `test_compute_Pinf_Pstar`), `mle_std_at_mode`/`posterior.optimization.Variance` in 4 files (`estimation/fs2000_calibrated_covariance`, 3 in `kalman/likelihood_from_dynare`) |
| `aim_solver` / `dr=aim` (order 1) | done: Dynare's AIM (`pydyn/aim.py`, ports of `matlab/AIM/SP*.m` and `AIM_first_order_solver.m`) in `stoch_simul`, `estimation`, `identification` and every `first_order` solve; `check` stays on QZ, as in Dynare; with `varexo_det` the run stops as Dynare 7.2 does ("structure has no member 'gx'") | acceptance `AIM` (5 `_AIM` files); `tests/test_aim.py`: `ghx`, `ghu`, `eigval` bit-identical to Octave 8.4 in Octave mode on Dynare's own Jacobians and on a `stoch_simul(dr=aim)`, an estimation with `aim_solver` (mode, log density) bit-identical, `identification` with `aim_solver` (analytic_derivation_mode 0, -1, -2) to 1e-8 as the other identification tests, AIM's failure codes | `fs2000x10*_AIM` differ from Octave by 2e-12 through the steady state (2e-13 already in the QZ files), not AIM. Identification solves fewer times than Dynare (19 vs 35 AIM solves with mode -1; mode -2 needs only steady states), so AIM's eigenvalue printout appears fewer times |
| Lyapunov, `qz_zero_threshold`, solver tolerances | done in `stoch_simul` | option_policy | other statements refuse looser tolerances |

## 5 OccBin and OBC methods

| capability | status | evidence | caveats |
|---|---|---|---|
| OccBin simulation, one and two constraints, `curb_retrench`, IRFs, options, error codes | done | acceptance `occbin`: 7 match, 2 Dynare failures (NKM, swpkfppf), 1 xfail; `tests/test_occbin*.py` | README's "regime history identical in 169 shock periods" was not re-run |
| OccBin filters, smoother, shock decomposition, estimation (mode, Laplace, MH) | done for the tested options | acceptance `occbin/filter`: `NKM_0_std_shocks`, `NKM_calib_smoother`, `NKM_non_restrict_state_space` match; `tests/test_occbin_estimation.py`, `tests/test_occbin_smoother_rf6.py` | refused: `filtered_vars`, `filter_step_ahead`, `filter_covariance`, `observation_trends`, `heteroskedastic_filter`, diffuse filter with the OccBin smoother, OccBin particle filter (19 options) |
| OccBin forecasts | done (checked against one stored Octave result) | `pydyn/occbin_forecast.py`, `tests/test_occbin_gaps.py` | no acceptance file covers it |
| OBC methods (`obc_method` news / minnorm, `obc_selection`, cubature, higher order, regime higher order, estimation) | done at the level of its own tests | `tests/test_obc*.py` (113 run in the audit, pass), `docs/OBC_*.md` | an extension: Dynare has no reference. Correctness rests on pydyn's own tests, GLPK/HiGHS references from Octave and hand-written news shocks; `OBC_PERF`, `HO_PERF`, `SOAK` figures were not reproduced; `docs/OBC_CONTRACT.md` may predate the higher-order work |

## 6 Perfect foresight, backward models, extended path

| capability | status | evidence | caveats |
|---|---|---|---|
| Perfect foresight: initval/endval/histval, shocks, mshocks, homotopy, linear, terminal period, backward/forward/static, complementarity (`lmmcp`) | done | acceptance `deterministic_simulations`: 68 match, 4 wrong, 2 Dynare failures, 2 xfail (76 files; 72 compared with a result); `lmmcp` 8/8; `tests/test_perfect_foresight.py`, `tests/test_homotopy_*.py`, `tests/test_pf_singletons_rf7.py` | wrong: 3 chaotic homotopy paths (`*condpaths`, final steady state ~1e5). Counts are those of the 8 Dec sweep; `rbc_det5`, counted wrong there, matches with the bytecode MEX file (next row) |
| `model(bytecode)` / `model(block, bytecode)` / `model_options(bytecode)`: Dynare's bytecode MEX file (perfect foresight, static steady state, `evaluate`, order-1 Jacobian, `print_bytecode_*_model`), `markowitz`, `minimal_solving_periods`, `steady_markowitz` | done for `stack_solve_algo` 0, 1, 4, 5, 6 and `solve_algo` 1, 2, 4, 5, 6, 9, 12, 13, 14; other values refused | acceptance, rerun on 8 Dec in Octave mode and in numpy mode (12 of 12 `match` in each, no relaxed pass): `rbc_det1` to `rbc_det5`, `rbc_det_exo_lag_2a`, `2c`, `block_bytecode/ireland`, `ep/rbc_bytecode`, `stat_functions/ramst_normcdf_and_friends_bytecode`, `optimal_policy/neo_ramsey_det_bytecode`, `steady_state_operator/bytecode_test`; `rbc_det4_endval_initval_xfail` stays xfail; `block_bytecode/ls2003` (macro-parameterised, no Dynare reference in the sweep) run for block 0/1, bytecode, `solve_algo` 1 to 9 and `stack_solve_algo` 0 to 7: the paths agree with the non-bytecode run to 8e-6 (block) and 1e-9 (no block), the refused values stop with the reasons below; `tests/test_bytecode.py`; `tests/test_lbj_block.py` (sim1_lbj and solve_block_decomposed_problem against Octave runs, `solve_algo` 1, 2, 4, 9, 12, 13, 14 with bytecode bit-equal to Octave, `markowitz`, `minimal_solving_periods`, `steady_markowitz` fixtures; details in `docs/reports/2026-12-08-bytecode-followups.md`) | The MEX file is Dynare's code, so iterates are Dynare's, but UMFPACK and BLAS are the system libraries, not Octave's. Refused: `stack_solve_algo` 2, 3 and `solve_algo` 7, 8 (MATLAB `ilu`/`gmres`/`bicgstab` callbacks), `solve_algo` 0, 3, 10, 11, external functions in the model, a library built without UMFPACK. `example1_varexo_det_bytecode` stops in the MEX file ("exogenous deterministic not supported"), which is Dynare's behaviour (no Dynare reference in the sweep). Dynare does not route `model_diagnostics` (print-only), discretionary policy residual checks or backward-model `simul` through the MEX file, and ignores the option at higher orders. Not bit-equal to Octave: lola-type models (initial steady state differs ~1e-12), complex numbers inside blocks |
| `stack_solve_algo` of the perfect-foresight solver (`perfect_foresight_solver_core.m`): 0 (`sim1.m`), 7 (`solve_stacked_problem.m`, `solve_stacked_linear_problem.m`, controlled paths, `linear`, `linear_approximation`), 2 and 3 (`lin_solve.m`: GMRES / BiCGStab, three preconditioners), 8 to 10 refused, 4 and 5 `Invalid value` | done (2 and 3: to `iter_tol`, not bit for bit) | Octave fixtures in `tests/data/stack_solve_algo` (rbc, ramst controlled paths, a linear Smets-Wouters-type model; every call of the Octave run logged and replayed): the call sequences and results of `stack_solve_algo=7` with `solve_algo` 0, 1, 2, 3, 4, 9, 12, 13, 14 and of the linear version are bit-equal to Octave's when Octave's own evaluations are replayed (the sw linear run, 12000 unknowns, 7329 calls); from pydyn's own evaluations they agree to 1e-14 relative (1-ulp differences of the model Jacobian, traced to the evaluation layer); `tests/test_stack_solve_algo.py` (31 tests: fixtures, 2/3 against 0 to `iter_tol` for the three preconditioners, errors for 8 to 10 and unsupported combinations, the warning once per run); acceptance rerun on 8 Dec (Octave mode): `deterministic_simulations/`, `ep/`, `block_bytecode/`, `optimal_policy/RamseyConstraints/test1`, `steady_state_operator/`, `equation_tags/`, `histval_initval_file/`, `examples/perfect_foresight/`: 104 files, all `match`, none worse than the sweep; details in `docs/reports/2026-12-08-stack-solve-algo.md` | scipy's `gmres` / `bicgstab` are not Octave's (restart and stopping details differ; pydyn applies Octave's criterion after the scipy run), hence the once-per-run warning. With `bytecode`, 2 and 3 stay refused (the MEX file calls MATLAB's `ilu`, `gmres`, `bicgstab` through `mexCallMATLAB`; `korder/mex_capi.cc` serves `svd` only). 8 to 10 need ParU / PARDISO, which pydyn does not have; the steps are those of 0. `dynatol.f` defaults to Dynare's 1e-5 (since 8 Dec) |
| `learnt_in`, pfwee, controlled paths, `shock_paths`, `initval_file`/`histval_file` | done | `tests/test_shock_paths_rf4.py`, `tests/test_pfwee_controlled_rf6.py`; acceptance `histval_initval_file` 4 match, 2 Dynare failures, 1 no-comparison | |
| `varexo_det` in perfect foresight | refused | README | no test of the refusal found |
| Backward models, `model_inversion` (with leads) | done | acceptance `model-inversion` 25/25, `stochastic-backward-models` 3/3; `tests/test_bwd_ep.py`, `tests/test_model_inversion_leads_rf7.py` | `histval` with `maximum_lag` > 1: no evidence either way |
| Extended path: deterministic and stochastic (dense tree, sparse `algo=1`, Stroud 3/5, TGQ, unscented, `hybrid` 2 and > 2, `extended_path_mc`) | done | acceptance `ep`: 13 match, 3 xfail, 1 Dynare failure (`burnside2`); `tests/test_ep_rf3.py`, `tests/test_bwd_ep.py` | `use_first_order_solution` (`ep.use_first_order_solution_as_initial_guess`): done, order 0 and the stochastic path; the rule is resol's (`oo_.dr` is set as Dynare sets it), the period's initial guess is `simult_` of it (bit for bit), `resol` failures are Dynare's messages (`tests/test_ep_first_order.py`, `ep_fo1`, `ep_fo2` against Octave); refused with `loglinear`, `maximum_lag > 1`, and a `resol` failure other than the Blanchard-Kahn counts under `noprint` |
| `solve_algo` 7 with exogenous lags/leads | done | `tests/test_pf_singletons_rf7.py` | |

## 7 Filtering, smoothing, decompositions

| capability | status | evidence | caveats |
|---|---|---|---|
| Kalman filter (standard, diffuse, univariate, missing data, trends, prefilter) and smoother | done at the likelihood/smoother level; whole files partly | acceptance `kalman` 11 match, 4 partial, 4 wrong, 1 no-comparison; `kalman_filter_smoother` 11 match, 11 partial, 5 wrong, 1 Dynare failure; `observation_trends_and_prefiltering` 20 match, 5 Dynare failures; `tests/test_smoother.py`, `tests/test_kalman*.py` | the partial/wrong rows come from optimiser end points (fs2000 ML without priors) or fields not produced (see section 4), not from filter differences where traced; `algoH1` is "optimiser path not yet traced" |
| `filter_initial_state` | partial | `kalman_initial_state`: 2 match, 2 partial, 1 xfail | remaining partials are optimiser end points |
| `estimate_initial_states_endogenous_prior` | done for the tested options | `estimation/slice/fs2000_estimate_initial_states`: match (the 15 fields once skipped now match through Octave's inverse CDFs in Octave mode, `pydyn/octave_specfun.py`) | slice sampler, one new chain, level model, multivariate filter only; the init draw, `set_init_state` and the slice chain are bit-equal to Octave given Dynare's prior bounds (`tests/test_initial_states.py`); the default path keeps scipy's inverse CDFs (more accurate than Octave's in the tails; 1.3e-8 relative on the posterior mean). Other samplers, several chains, loglinear, conditional_likelihood, dsge_var, heteroskedastic filter, kalman_algo other than 0/1, load/resume are refused. The `_log` variant has no Dynare reference. Report: `docs/reports/2026-12-08-initial-states.md`. |
| Shock, initial-condition and real-time decompositions, shock groups, squeeze, plots | done | acceptance `shock_decomposition` 5 match, 2 Dynare failures; `tests/test_shock_decomposition.py`, `tests/test_figures.py` | |
| `smoother_redux`, `filter_decomposition`, `with_epilogue` | done | `kalman_filter_smoother/fs2000_smoother_redux` match; `tests/test_refusals_rf2.py::test_filter_decomposition` | `smoother_redux` refused with a diffuse phase, `heteroskedastic_filter`, correlated measurement errors |
| `smoother2histval`, `filter_step_ahead` | done | `smoother2histval` 5/5 match; `filter_step_ahead` 3/3 match | |
| Skewed Kalman filter | not started | 4 files excluded; `skewed_kalman.*` refused | |

## 8 Estimation

| capability | status | evidence | caveats |
|---|---|---|---|
| Priors, likelihood, mode, Laplace, RWMH | done for the tested options | acceptance `estimation`: 31 match, 11 Dynare failures, 10 xfail, 1 no-comparison, 30 excluded; `tests/test_estimation.py`, `tests/test_prior_rf5.py`, `tests/test_posterior.py` | the 30 excluded files are univariate OLS / method of moments |
| Optimisers: `mode_compute` 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 101 and user functions | algorithms ported and checked call for call against Octave in `tests/test_optimisers.py` (19 tests), `tests/test_newrat*.py`, `tests/test_analytic_derivation.py`, `tests/test_mc6.py` (6: gmhmaxlik, bit for bit on short variants of `fs2000_6`, each with its own Octave run); whole-file agreement: see next row | | refused: 11-13, 102 |
| Optimisers, whole-file acceptance (`optimizers/`) | done | 14 match (including `fs2000_3` (fminunc, analytic gradient), `fs2000_10` (simpsa) and `fs2000_101` (solvopt)); `fs2000_6`: Dynare failure | `fs2000_102` is `match` on 3 rows (`dr.eigval`, `exo_steady_state`, `steady_state`) because its `estimation` call sits in `if ~isoctave() && exist('simulannealbnd','file')` and is never executed: it is no evidence for 102, which pydyn refuses (`NotImplementedError` in the mode-compute dispatcher, `pydyn/estimation.py`). |
| `newrat` Hessian 0/1/2, `csminwel`, `analytic_derivation` (score, OPG and the full analytic Hessian, `analytic_Hessian='full'`) | done | `tests/test_newrat.py`, `tests/test_newrat_hessian.py`, `tests/test_analytic_derivation.py` (score and full Hessian bit for bit with Octave in Octave mode, 7 models); acceptance `optimizers/fs2000_4`, `fs2000_5`, `analytic_derivatives/fs2000_analytic_derivation` and `_diag_H` (match) | the analytic Hessian needs the preprocessor's second parameter derivatives and `analytic_derivation_mode` 0; otherwise the Hessian at the mode differentiates the analytic score numerically, with a warning |
| Samplers: RWMH, slice, TaRB, independent MH, Student proposals, SMC (`hssmc`, `dsmh`) | done (replay of recorded Octave random draws) | `tests/test_samplers.py` (20); acceptance `estimation/slice*`, `particle/first_spec_hssmc` match | `dsge_base_HSSMC` and `estimation/hssmc/dsge_base_hssmc`: match (since `oo_.posterior.optimization` is stored empty as Dynare does for SMC); TaRB matches block by block only, whole-chain inconclusive; `dime_mcmc` refused, online (Liu-West) sampler excluded; SMC posterior analyses (`PosteriorIRF` etc.) refused |
| Metropolis files, `load_mh_file`, `mh_recover`, `mh_initialize_from_previous_mcmc`, `load_results_after_load_mh` | done | `tests/test_mh_files.py` (run, pass); acceptance `fs2000_recover*` | a partly filled last file written by Dynare cannot be continued |
| Posterior statistics, HPD, convergence diagnostics, `mode_check`, densities, posterior IRFs, `moments_varendo`, smoothed/filtered posterior | done for the tested options | `tests/test_posterior.py`, `tests/test_posterior_moments.py`; acceptance `moments/fs2000_post_moments` match | `smoothed_state_uncertainty` posterior refused; `filter_covariance` partly; `particle/first_spec_MCMC` match (848 rows, `PosteriorIRF` for all endogenous variables with `consider_all_endogenous`) |
| Heteroskedastic shocks, endogenous prior | done | `tests/test_heteroskedastic.py`, `tests/test_endogenous_prior.py` | |
| DSGE-VAR | done for the tested options | `tests/test_dsge_var.py` (3 tests); acceptance `dsge-var`: 3 match (`simul_hybrid`, `dsgevar_forward_calibrated_lambda`, `dsgevar_forward_estimated_lambda`; the smoothers and `options_.nobs` use the sample from `first_obs - dsge_varlag`, as Dynare); `bayesian_irf` in `tests/test_refusals_rf2.py::test_dsge_var_bayesian_irf` | |
| Particle and nonlinear filters, orders 2 and 3+, `gmf`, `nonlinear_filter_initialization=2` | done | acceptance `particle`: 12 match (7 bit-identical), 2 xfail, 1 Dynare failure, 1 excluded; `tests/test_nonlinear_estimation.py` (17), `tests/test_gmf_rf7.py` (run, pass), `tests/test_particle_k_rf7.py` | `gmf` with `distribution_approximation=montecarlo` refused |
| Forecasts: `forecast`, `estimation(forecast=)`, posterior forecast, `conditional_forecast` | done | acceptance `forecast` 9 match + 1 Dynare failure (the 3 `varexo_det` files included: rule-term fields produced); `conditional_forecasts` 6/6; `tests/test_forecast.py` (18), `tests/test_conditional_forecast_results.py` | recursive estimation (vector `nobs`) and rolling windows (vector `first_obs`): done, below |
| Conditional likelihood, `lik_init` 4, prefilter, trends | done | acceptance `estimation/conditional-likelihood` partial (end point, 7.8e-8); `observation_trends_and_prefiltering` 20/25 match | |
| `prior` command, `prior_sampler`, `prior_posterior_function` | oo_ validated; displays and files not produced | acceptance `prior_posterior_function` 1/1; `tests/test_prior_rf5.py` | |
| Method of moments | not started | 24 files excluded | |
| Estimation accuracy figures (median 7e-5 optimiser end-point difference, 3e-16 likelihood difference, 822 values, 1324 newrat calls) | not reproduced | README "Two arithmetic modes" | removed or marked as earlier measurements in the README |

## 9 Optimal policy

| capability | status | evidence | caveats |
|---|---|---|---|
| Ramsey (steady state, rules, welfare at orders 1-2, above 2 via `k_order_welfare`, `planner_objective`, instruments, `ramsey_constraints` with PF) | done | acceptance `optimal_policy`: 32 match, 2 xfail (`ramsey_ex_aux` (wrong) and `Ramsey_Example_estimation` (partial) differed through Octave's sparse QR in `mult = -A\y` of `dyn_ramsey_static`, now `match` with SuiteSparseQR as Octave calls it, `docs/reports/2026-12-08-spqr.md`); `tests/test_optimal_policy.py`, `tests/test_higher_order.py` | the Dynare-defect remark on `evaluate_planner_objective` shock ordering is unconfirmed |
| `discretionary_policy` | done | 6 match (`dennis_1_estim` was accepted by Jacob on 9 Dec for 10 kernel-density rows, `docs/reports/2026-12-08-quantiles-dsgevar-dennis.md`; it matches since the posterior smoother uses the estimation's `qz_criterium`), 1 excluded | |
| OSR: `opt_algo` 1, 3, 4, 7, 8, 9, `optim_weights`, planner objective, `osr_params_bounds`, `analytic_derivation` | done at test level; whole files mixed | acceptance `optimal_policy/OSR`: 12 match (all files, including `osr_objective_correctness_anal_deriv` through the Octave-exact analytic branch); `tests/test_optimal_policy.py`, `tests/test_analytic_derivation_octave.py` | `opt_algo=101` refused |
| `mult_elimination`, `evaluate_planner_objective` from .mod | done | `pydyn/results_est.py` | |
| Order > 1 for discretionary/OSR | refused, as Dynare | | |

## 10 Toolboxes

| capability | status | evidence | caveats |
|---|---|---|---|
| identification (order 1: moments, spectrum, minimal system, prior Monte Carlo, `advanced`, unit roots) | done | acceptance `identification`: 13 match, 2 xfail, 2 excluded (order > 1); `tests/test_ident_postmode_rf4.py`, `tests/test_params_derivs.py`, `tests/test_identification.py` (2 tests) | orders 2-3 parked by decision; the direct pytest file is thin, the evidence is the sweep |
| GSA (`dynare_sensitivity`), `irf_calibration`/`moment_calibration` | not started | 4 files excluded; `gsa/ls2003`, `ls2003ide` Dynare failures | `gsa/ls2003prior` is a match but checks prior draws only: not GSA evidence |
| MS-SBVAR, MS-DSGE, BVAR a la Sims | not started | 13 files excluded | |
| PAC, VAR, trend-component, `var_expectation`, `pac.estimate` (nls, iterative_ols) | done | acceptance `pac` 46 match, 17 Dynare failures, 10 excluded; `trend-component-and-var-models` 25/25; `var-expectations` 22 match, 1 xfail; `tests/test_var_models.py`, `tests/test_pac_estimate.py` (4) | 17 `pac` files are Dynare failures: they say nothing about pydyn. `dyn_ols`, `sur`, `pooled_*`, `cherrypick`, `equation.*` excluded (28 files, decision) |
| Recursive estimation and rolling-window forecasts (`estimation` with vector `nobs` / `first_obs`: `dynare_estimation.m`'s loop, `M_.dname = <fname>_<value>`, `oo_recursive_`, `oo_.RecursiveForecast`; `.xlsx` data read by `pydyn.xlsread`) | done | acceptance `recursive/ls2003`, `ls2003_bayesian`, `ls2003_bayesian_csv`, `ls2003_bayesian_xls`, `forecast/ls2003_rolling_window_forecast`: 5 match (`RecursiveForecast` and `M_.dname` checked against the Octave files by hand: 6e-14 relative); `tests/test_recursive_estimation.py` | the `<fname>_RecursiveForecasts_<k>` figure is drawn (`nograph=False`) and its calls match Dynare's under Octave (`fig_rec1` without, `fig_rec2` with a posterior sample: `tests/test_figures.py`); a run whose `first_obs` is unset counts as the scalar default |
| Heterogeneous agents, `bgp`, `partial_information`, skewed shocks, reporting, contribution plots | not started or refused | excluded in `tools/accept_scope_pydyn.json` | |
| LaTeX | partial | `docs/LATEX.md`; `tests/test_latex_output.py` (11, pass), `tests/test_latex.py` (1) | model files, stoch_simul/IRF/estimation/identification TeX tables, prior table done; tables of occbin/forecast/gsa/mom, `_Posterior_Mean_` tables, trace-plot loaders, convergence tables not done. The TeX comparison in `tools/accept_tex.py` is not a pytest and is not summarised in `docs/ACCEPTANCE.md`; the one TeX-folder file is a Dynare failure |

## 11 Output and plotting

| capability | status | evidence | caveats |
|---|---|---|---|
| MATLAB graphics calls recorded and rendered with matplotlib on request | done (own design) | `tests/test_mlgfx.py`, `tests/test_mlgfx_render.py`, `tests/test_figures.py`, `tests/test_plotting.py`, `docs/GRAPHICS_NOTES.md` | no acceptance comparison of images: tests compare recorded call data, not pixels; `savefig`/`hgsave`/`export_fig` refused |
| Decomposition, IRF, prior/posterior, MCMC diagnostics, OccBin plots | done | `tests/test_figures.py`, `tests/test_shock_decomposition.py` | not re-run |
| Dynare output folders and `.mat` files | done for MH files, `save_params_and_steady_state`, priors | `tests/test_mh_files.py` | "byte-identical" for `save_params_and_steady_state` not re-run |

## 12 Octave mode (`pydyn.reflapack`)

| capability | status | evidence | caveats |
|---|---|---|---|
| Octave 8.4 arithmetic via the netlib reference BLAS/LAPACK: products, `\`, `inv`, `chol`, `schur`, `ordschur`, `mjdgges`, `lyapunov_symm`, libm `log`/`exp` | done | `tests/test_reflapack.py` against stored Octave results | availability is self-checked at load: reference BLAS identified by symbols, a 17x17 `dgemm` against the sequential sum, and (new) a 64x64 `dpotrf` through LAPACK against stored reference bits, because `liblapack.so.3` binds its `libblas.so.3` by soname to whatever library with that soname the process already holds. On failure Octave mode is off with a `RuntimeWarning` and callers use the numpy path |
