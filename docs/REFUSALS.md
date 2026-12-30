# Refusals: classification and fix list

> **This file is a chronological log, not the current state.** Its rows are valid as of the pass that wrote them (header: main 41c15f1, 215 refused files). Later passes fixed many of the items listed here (shock_paths, stochastic extended path, order-3 particle estimation, `hybrid_order` 4, `load_results_after_load_mh`, `filter_decomposition`, `with_epilogue`, `model_inversion` with leads and others), and the file was not edited to say so row by row. The full sweep of 24 December has 0 refused files, 634 match, 0 partial, 0 wrong, 113 excluded (`docs/ACCEPTANCE.md`). For the current state of each capability, with its evidence and caveats, read `docs/CAPABILITIES_EVIDENCE.md`.

Generated from the full sweep of main 41c15f1 (`/home/claude/sweep_41c1`; 215 files refused). Every refused file is in exactly one class. The class is the cause of the first refusal, confirmed by reading the .mod file and what it would hit next; a file whose first blocker would be followed by an unported toolbox is classed by the toolbox (see the note under T).

| class | meaning | files |
|---|---|---|
| T | a Dynare toolbox / feature area pydyn has not ported: now `excluded` through `tools/accept_scope_pydyn.json` (reason: toolbox not ported (yet)) | 63 |
| F | fixable gap: a missing interpreter function, option or field, small feature (work queue below) | 122 |
| D | not comparable for reasons outside pydyn: depends on another test's outputs or on the Octave environment | 23 |
| O | other: explained below | 7 |
| total | | 215 |

After the scope update the sweep reports 152 refused (= F + D + O), 117 excluded (54 earlier + 63 T), and match 371 / partial 79 / wrong 26 are unchanged. Sizes: S under a day, M a few days, L a week or more (rough). Counts are files whose *first* blocker the item removes; a file may reach a further blocker afterwards, which this list cannot see.

## Pass rf: the 103 files that were `refused` on main

Result of the pass (`tools/accept_pydyn.py` then `tools/accept_compare.py`, scope file unchanged): 103 files refused before; now 63 refused, 21 match, 13 partial, 3 excluded, 3 wrong. Files that depend on an earlier file of their folder were run with it. `test_compute_Pinf_Pstar` stays `wrong` for the documented Dynare quirk (`tools/accept_known.json`).

### Fixed

| cause | file | before | after | what was done |
|---|---|---|---|---|
| shock_paths with exogenize/endogenize | `deterministic_simulations/ramst_shock_paths_controlled` | refused | match | fixed: `shock_paths` blocks with `exogenize`/`endogenize` run as the controlled-paths block (`Model.__init__` renames them; Dynare 7.2 stores them in `M_.perfect_foresight_controlled_paths`). |
| shock_paths with expressions (pfwee) | `deterministic_simulations/ramst_shock_paths_pfwee` | refused | refused | refused: `values self.x(-1) + 0.01`, `prev.x`, `learnt_in(2019Y).x(+1)`: Dynare compiles them into a generated evaluation function that pydyn would have to rebuild from the expression strings, and the preprocessor's JSON for this file is not valid (README, Known limits). M (2-3 days): expression grammar plus the three block kinds. |
| homotopy fallback records sim1/sim2 | `deterministic_simulations/homotopy_exclude_varexo` | refused | match | fixed: `oo_.deterministic_simulation.sim1/sim2` with their steady states, also after `homotopy_linearization_fallback`. |
| missing interpreter functions (fataltest, diff, evaluate_planner_objective, mult_elimination, setdiff, union, sample_hp_filter, cov, sample_autocovariance) | `deterministic_simulations/rbc_det_exo_lag_2b` | refused | match | fixed: Octave 8.4 semantics, checked with `octave-cli`. |
| missing interpreter functions (fataltest, diff, evaluate_planner_objective, mult_elimination, setdiff, union, sample_hp_filter, cov, sample_autocovariance) | `deterministic_simulations/rbc_det_exo_lag_2c` | refused | match | fixed: Octave 8.4 semantics, checked with `octave-cli`. |
| missing interpreter functions (fataltest, diff, evaluate_planner_objective, mult_elimination, setdiff, union, sample_hp_filter, cov, sample_autocovariance) | `moments/example1_hp_test` | refused | match | fixed: Octave 8.4 semantics, checked with `octave-cli`. |
| missing interpreter functions (fataltest, diff, evaluate_planner_objective, mult_elimination, setdiff, union, sample_hp_filter, cov, sample_autocovariance) | `optimal_policy/Ramsey/Gali_commitment` | refused | match | fixed: Octave 8.4 semantics, checked with `octave-cli`. |
| missing interpreter functions (fataltest, diff, evaluate_planner_objective, mult_elimination, setdiff, union, sample_hp_filter, cov, sample_autocovariance) | `optimal_policy/mult_elimination_test` | refused | match | fixed: Octave 8.4 semantics, checked with `octave-cli`. |
| missing interpreter functions (fataltest, diff, evaluate_planner_objective, mult_elimination, setdiff, union, sample_hp_filter, cov, sample_autocovariance) | `optimal_policy/neo_growth_ramsey` | refused | match | fixed: Octave 8.4 semantics, checked with `octave-cli`. |
| load/delete of a file pydyn wrote in a neighbouring folder | `preprocessor_checks/ramst_model_edit` | refused | match | fixed: `../<sibling>/file` is read or deleted if pydyn wrote it (SHA-256 record of the sibling folder); anything else is refused. |
| load/delete of a file pydyn wrote in a neighbouring folder | `var-expectations/4/example1` | refused | match | fixed: `../<sibling>/file` is read or deleted if pydyn wrote it (SHA-256 record of the sibling folder); anything else is refused. |
| load/delete of a file pydyn wrote in a neighbouring folder | `var-expectations/4-with-time-shift/example1` | refused | match | fixed: `../<sibling>/file` is read or deleted if pydyn wrote it (SHA-256 record of the sibling folder); anything else is refused. |
| dseries readers, set_time, data scripts, xlsx | `data/mod1a` | refused | partial | fixed: `dseries('x.m')` with path/date, `data(series=)`, implicit loops, `set_time` (`options_.initial_period`), `NAMES__/TEX__/FREQ__`, xls/xlsx data files with Octave io shapes, data scripts beyond the mini evaluator run in the interpreter, `calib_smoother` with the data command, loglinear forecast keeps exogenous-lag auxiliaries in levels. |
| dseries readers, set_time, data scripts, xlsx | `dates/dseries_interact` | refused | partial | fixed: `dseries('x.m')` with path/date, `data(series=)`, implicit loops, `set_time` (`options_.initial_period`), `NAMES__/TEX__/FREQ__`, xls/xlsx data files with Octave io shapes, data scripts beyond the mini evaluator run in the interpreter, `calib_smoother` with the data command, loglinear forecast keeps exogenous-lag auxiliaries in levels. |
| dseries readers, set_time, data scripts, xlsx | `dates/fs2000` | refused | partial | fixed: `dseries('x.m')` with path/date, `data(series=)`, implicit loops, `set_time` (`options_.initial_period`), `NAMES__/TEX__/FREQ__`, xls/xlsx data files with Octave io shapes, data scripts beyond the mini evaluator run in the interpreter, `calib_smoother` with the data command, loglinear forecast keeps exogenous-lag auxiliaries in levels. |
| dseries readers, set_time, data scripts, xlsx | `estimation/heteroskedastic_shocks/fs2000_het_dates` | refused | partial | fixed: `dseries('x.m')` with path/date, `data(series=)`, implicit loops, `set_time` (`options_.initial_period`), `NAMES__/TEX__/FREQ__`, xls/xlsx data files with Octave io shapes, data scripts beyond the mini evaluator run in the interpreter, `calib_smoother` with the data command, loglinear forecast keeps exogenous-lag auxiliaries in levels. |
| dseries readers, set_time, data scripts, xlsx | `estimation/no_init_estimation_check_first_obs/fs2000_init_check` | refused | partial | fixed: `dseries('x.m')` with path/date, `data(series=)`, implicit loops, `set_time` (`options_.initial_period`), `NAMES__/TEX__/FREQ__`, xls/xlsx data files with Octave io shapes, data scripts beyond the mini evaluator run in the interpreter, `calib_smoother` with the data command, loglinear forecast keeps exogenous-lag auxiliaries in levels. |
| dseries readers, set_time, data scripts, xlsx | `fs2000/fs2000_calib_dseries` | refused | match | fixed: `dseries('x.m')` with path/date, `data(series=)`, implicit loops, `set_time` (`options_.initial_period`), `NAMES__/TEX__/FREQ__`, xls/xlsx data files with Octave io shapes, data scripts beyond the mini evaluator run in the interpreter, `calib_smoother` with the data command, loglinear forecast keeps exogenous-lag auxiliaries in levels. |
| dseries readers, set_time, data scripts, xlsx | `fs2000/fs2000_dseries_a` | refused | partial | fixed: `dseries('x.m')` with path/date, `data(series=)`, implicit loops, `set_time` (`options_.initial_period`), `NAMES__/TEX__/FREQ__`, xls/xlsx data files with Octave io shapes, data scripts beyond the mini evaluator run in the interpreter, `calib_smoother` with the data command, loglinear forecast keeps exogenous-lag auxiliaries in levels. |
| dseries readers, set_time, data scripts, xlsx | `fs2000/fs2000_dseries_b` | refused | partial | fixed: `dseries('x.m')` with path/date, `data(series=)`, implicit loops, `set_time` (`options_.initial_period`), `NAMES__/TEX__/FREQ__`, xls/xlsx data files with Octave io shapes, data scripts beyond the mini evaluator run in the interpreter, `calib_smoother` with the data command, loglinear forecast keeps exogenous-lag auxiliaries in levels. |
| dseries readers, set_time, data scripts, xlsx | `parallel/ls2003` | refused | partial | fixed: `dseries('x.m')` with path/date, `data(series=)`, implicit loops, `set_time` (`options_.initial_period`), `NAMES__/TEX__/FREQ__`, xls/xlsx data files with Octave io shapes, data scripts beyond the mini evaluator run in the interpreter, `calib_smoother` with the data command, loglinear forecast keeps exogenous-lag auxiliaries in levels. |
| mh_posterior_mode_estimation with a particle filter | `particle/dsge_base_apf` | refused | match | fixed: prior-mode start with `mh_replic=0` (`dynare_estimation_1.m`); `mh_replic>0` is refused. `dsge_base_gmf` then stops at the Gaussian mixture filter (below). |
| mh_posterior_mode_estimation with a particle filter | `particle/dsge_base_cpf` | refused | match | fixed: prior-mode start with `mh_replic=0` (`dynare_estimation_1.m`); `mh_replic>0` is refused. `dsge_base_gmf` then stops at the Gaussian mixture filter (below). |
| mh_posterior_mode_estimation with a particle filter | `particle/dsge_base_gf` | refused | match | fixed: prior-mode start with `mh_replic=0` (`dynare_estimation_1.m`); `mh_replic>0` is refused. `dsge_base_gmf` then stops at the Gaussian mixture filter (below). |
| mh_posterior_mode_estimation with a particle filter | `particle/dsge_base_nlkf` | refused | match | fixed: prior-mode start with `mh_replic=0` (`dynare_estimation_1.m`); `mh_replic>0` is refused. `dsge_base_gmf` then stops at the Gaussian mixture filter (below). |
| mh_posterior_mode_estimation with a particle filter | `particle/dsge_base_sis` | refused | match | fixed: prior-mode start with `mh_replic=0` (`dynare_estimation_1.m`); `mh_replic>0` is refused. `dsge_base_gmf` then stops at the Gaussian mixture filter (below). |
| simult_ at orders 2 and 3, k_order_simul | `stochastic_simulations/fs2000_k_order_simul` | refused | partial | fixed: `simult_` orders 2 and 3 (pruned or not), the `k_order_simul` mex at orders 2 and 3, `dynare_resolve`, `compute_Pinf_Pstar`, `dyntable` (no-op); stale `oo_.gamma_y` cells reproduced. |
| simult_ at orders 2 and 3, k_order_simul | `kalman_filter_smoother/test_compute_Pinf_Pstar` | refused | wrong | fixed: `simult_` orders 2 and 3 (pruned or not), the `k_order_simul` mex at orders 2 and 3, `dynare_resolve`, `compute_Pinf_Pstar`, `dyntable` (no-op); stale `oo_.gamma_y` cells reproduced. |
| simult_ at orders 2 and 3, k_order_simul | `steady_state/Gali_2015_chapter_6_4` | refused | wrong | fixed: `simult_` orders 2 and 3 (pruned or not), the `k_order_simul` mex at orders 2 and 3, `dynare_resolve`, `compute_Pinf_Pstar`, `dyntable` (no-op); stale `oo_.gamma_y` cells reproduced. |
| occbin.make_chart / occbin.plot_regimes | `occbin/model_borrcon/borrcon` | refused | partial | fixed: graphics no-ops with their arguments evaluated. |
| occbin.make_chart / occbin.plot_regimes | `occbin/model_borrcon/borrcon_0_std_shocks` | refused | partial | fixed: graphics no-ops with their arguments evaluated. |
| c{:} comma-separated lists as call arguments | `estimation/method_of_moments/RBC/RBC_MoM_SMM_ME` | refused | excluded | fixed (then excluded by the existing scope entry): `save('f.mat', options_.varobs{:})` runs; the files then stop at `matched_moments`, which the method-of-moments scope entry's `expect` regex already matches. No scope change. |
| c{:} comma-separated lists as call arguments | `estimation/method_of_moments/RBC/RBC_MoM_SMM_ME_filter` | refused | excluded | fixed (then excluded by the existing scope entry): `save('f.mat', options_.varobs{:})` runs; the files then stop at `matched_moments`, which the method-of-moments scope entry's `expect` regex already matches. No scope change. |
| c{:} comma-separated lists as call arguments | `estimation/method_of_moments/RBC/RBC_MoM_prefilter` | refused | excluded | fixed (then excluded by the existing scope entry): `save('f.mat', options_.varobs{:})` runs; the files then stop at `matched_moments`, which the method-of-moments scope entry's `expect` regex already matches. No scope change. |
| options_.instruments in a Ramsey steady-state file | `examples/optimal_policy/nk_ramsey_steady_file` | refused | match | fixed: `options_.instruments` is a cell column for `_steadystate.m` files of `ramsey_model(instruments=...)`. |
| generate_trace_plots | `estimation/slice/fs2000_slice_use_prior` | refused | wrong | fixed (verdict wrong): graphics no-op. The file now runs; it is `wrong` because the posterior mode differs from Octave's before the sampler starts (alp 0.3653 vs 0.3602, same flat likelihood as other csminwel end-point cases); optimiser end point, owned by the other agent. |
| estimation under discretionary_policy | `discretionary_policy/dennis_1_estim` | refused | partial | fixed: `first_order` dispatches to `discretionary_policy_1` when the model has a `discretionary_policy` statement (as `compute_decision_rules.m`); `identification` resets `analytic_derivation_mode` to -1 (`+identification/run.m`). Partial: the mode differs by 9e-6 relative (optimiser). |
| M_.heteroskedastic_shocks.Qvalue/Qscale | `estimation/heteroskedastic_shocks/fs2000_het_sample_restriction` | refused | partial | fixed: filled after `estimation(heteroskedastic_filter)` as `dynare_estimation_init.m` does (periods shifted by `first_obs`). |
| initval_file(series=...) with a workspace dseries | `histval_initval_file/sim_exo_lead_lag_initvalf` | refused | match | fixed: the dseries is bound into the statement, date options become observation numbers, `oo_.initval_series` is filled and `Simulated_time_series` is merged with it (`construct_simulation_dseries.m`). |
| initval_file(series=...) with a workspace dseries | `histval_initval_file/ramst_initval_file_with_dseries` | refused | match | fixed: the dseries is bound into the statement, date options become observation numbers, `oo_.initval_series` is filled and `Simulated_time_series` is merged with it (`construct_simulation_dseries.m`). |
| fopen/fprintf/fclose | `histval_initval_file/ramst_data_generate` | refused | match | fixed: text files for writing in the .mod folder under the `save` sandbox rule. |

### Still refused or wrong, with the reason and a rough estimate (S under a day, M a few days, L a week or more)

| cause | files | verdict | reason / estimate |
|---|---|---|---|
| order > 3 (k-order solution and simulation) | `decision_rules/k_order/burnside_k_order`, `ep/burnside`, `optimal_policy/neo_growth_k_order`, `optimal_policy/neo_growth_ramsey_k_order` | refused | L (a week+). The 7.2 preprocessor output (`output=third`) only has derivatives to order 3, and pydyn's k-order library stops at 3; needs the preprocessor with a higher output option, derivatives of orders 4+ and `k_order_simul`/stoch_simul beyond 3. |
| stochastic extended path features | `ep/hybrid/rs`, `ep/integration/burnside`, `ep/rbc_mc`, `ep/zeroshocks/rs`, `ep/zeroshocks/rstrue` | refused | `hybrid_order` (M), `Stroud-Cubature-5` integration (S-M), sparse tree `algo=1` (M, 2 files), `extended_path_mc` (M). Not touched: `ep` code was outside this pass's budget. |
| rbc_det_stack_solve_algo_7 with exogenous lag/lead | `deterministic_simulations/rbc_det_stack_solve_algo_7_exo_lag`, `deterministic_simulations/rbc_det_stack_solve_algo_7_exo_lead` | refused | the test compares its trajectory with `rbc_det` at norm > 1e-30 (bitwise); pydyn solves every `stack_solve_algo` with the same sparse Newton and differs from the sibling by rounding. Not diagnosed further; likely not fixable without replicating Dynare's operation order (the base `rbc_det_stack_solve_algo_7` matches). |
| DSGE-VAR with bayesian_irf | `dsge-var/dsgevar_forward_calibrated_lambda`, `dsge-var/dsgevar_forward_estimated_lambda` | refused | M (2-3 days): inverse-Wishart draws of the DSGE-VAR IRFs in Dynare's RNG order. |
| load_mh_file / MH recovery / Dynare's own MH output files | (done: `docs/MH_FILES.md`; was `estimation/MH_recover/fs2000_recover`, `_2`, `_3`, `_tarb`, `moments/fs2000_post_moments`) | implemented | pydyn writes Dynare's `<fname>/metropolis/*_mh*_blck*.mat`, `_mh_history_*.mat` and `_posterior_draws*.mat` files and reads them for `load_mh_file` and `mh_recover`. |
| selected_variables_only with posterior smoother / filtered variables / covariances | `estimation/fs2000`, `observation_trends_and_prefiltering/ML/Trend_no_prefilter_selected_var` | refused | M: the restricted state space of the saved draws. |
| heteroskedastic filter: univariate smoother; theoretical moments with correlated measurement errors | `estimation/heteroskedastic_shocks/fs2000_het`, `estimation/heteroskedastic_shocks/fs2000_het_corr` | refused | M each. |
| SMC (hssmc) result post-processing | `estimation/hssmc/dsge_base_hssmc`, `particle/dsge_base_HSSMC` | refused | S-M: `SMCResult` is passed to `float()` by the posterior statistics. |
| estimate_initial_states_endogenous_prior | `estimation/slice/fs2000_estimate_initial_states` | ported 8 Dec (partial, see `docs/reports/2026-12-08-initial-states.md`); only the slice sampler with one new chain on level models is supported, the rest of the option's combinations are refused | - |
| prior_posterior_function | `estimation/system_prior_restriction/Gali_2015`, `examples/estimation/gali_2015`, `prior_posterior_function/fs2000_prior_posterior_function` | refused | M-L: runs a user function on prior/posterior draws with the whole `M_/options_/oo_/estim_params_/bayestopt_/dataset_` set. |
| the `prior` command | `gsa/ls2003prior` | refused | M: `prior plot|table|moments|simulate|optimize` (`matlab/cli/prior.m`: `prior_sampler`, `optimize_prior`, tables). Not part of the gsa toolbox, so not reclassified. |
| system('pdflatex') | `identification/as2007/as2007`, `identification/correlated_errors/fs2000_corr` | refused | S, but a policy decision: pydyn does not run external programs. These files call it at the end for the LaTeX report only. Decision needed (accept `system` of a pdflatex whitelist as a no-op that writes nothing, or leave refused). |
| identification: diffuse filter, parameter_set=posterior_mode | `identification/ident_unit_root/ident_unit_root`, `optimal_policy/Ramsey/Ramsey_Example_estimation` | refused | M (diffuse) and S-M (posterior mode). Identification orders 2-3 are done; these two are open. |
| lyapunov=fixed_point (lyapunov_fp) | `kalman/lyapunov/fs2000_lyap` | refused | M: refused on purpose (`option_policy.py`): Dynare's fixed-point iteration differs from the doubling algorithm by 1.6e-8 relative in smoothed variables, so honouring it needs the iteration itself in every place that computes the initial covariance. |
| oo_.FilteredVariablesShockDecomposition | `kalman_filter_smoother/check_variable_dimensions/fs2000_ML` | refused | M; also in `accept_known.json` as a Dynare quirk (stored steady state not a steady state at the final parameters). |
| smoother_redux | `kalman_filter_smoother/fs2000_smoother_redux`, `kalman_filter_smoother/trend_cycle_smoother_redux`, `occbin/filter/NKM_calib_smoother` | refused | M: the reduced-state smoother (also used by occbin `NKM_calib_smoother`). |
| perfect_foresight_problem (sw_newton) | `lmmcp/sw_newton` | refused | M: the stacked residual/Jacobian callable for user solvers. |
| model_inversion with leads | `model-inversion/nk-1/invert`, `model-inversion/nk-2/invert` | refused | M-L: a controlled-paths perfect-foresight problem per period. |
| occbin estimation/smoother inside the Dynare commands | `occbin/filter/NKM_0_std_shocks`, `occbin/filter/NKM_non_restrict_state_space`, `occbin/model_irrcap_twoconstraints/dynrbc`, `occbin/model_irrcap_twoconstraints/dynrbc_0_std_shocks` | refused | L: OBC code is out of scope for this pass (`pydyn.OccbinEstimation` exists for Python callers); `occbin.unpack_simulations`/`occbin_write_regimes_xls` bindings would also be needed for `dynrbc`. |
| optimisers (owned by the other agent) | `optimizers/fs2000_4_with_optim`, `optimizers/fs2000_5`, `optimizers/fs2000_w` | refused | `InitialInverseHessian='eye(9)*.0001'`, `newrat` with `Hessian=0|2`, `mode_compute=@fn` wrapper. |
| particle filters beyond order 2 and their options | `particle/dsge_base_Liu_West`, `particle/local_state_space_iteration_3_test`, `particle/first_spec`, `particle/local_state_space_iteration_k_test`, `particle/first_spec_MCMC`, `particle/dsge_base_gmf` | refused | order 3 estimation (L, 2 files), `nonlinear_filter_initialization=2` (M, 2 files), `particle.pruning` (M), Gaussian mixture filter (M-L). |
| shock_decomposition_backward | `shock_decomposition/shock_decomp_backward` | refused | M. |
| struct arrays in the interpreter (M_.aux_vars) | `smoother2histval/fs2000_simul` | refused | L: struct arrays (`[S.f]`, `{S.f}`, `S(i).f`) are not represented anywhere in the interpreter. |
| homotopy_setup(from_initval_to_endval) | `steady_state/homotopy/homotopy_from_initval_to_endval` | refused | S once the flag is known: the 7.2 JSON of the statement drops `from_initval_to_endval` (`HomotopySetupStatement::writeJsonOutput`), so the form cannot be told from an empty block. Needs the flag from the preprocessor (or a scan of the macro-expanded source). |
| pruned_SS package and local_state_space_iteration_2/3 | `stochastic_simulations/pruning/AS_pruned_state_space_red_shock`, `stochastic_simulations/pruning/AnSchorfheide_pruned_state_space`, `stochastic_simulations/pruning/fs2000_pruning` | refused | L: `pruned_state_space_system.m` is 1233 lines plus helpers; the mex iterations are small (S) but these three files need the package. |
| var_expectation model package functions | `var-expectations/10/example1`, `var-expectations/12/example1` | refused | M: `<model>.var_expectations.<name>.evaluate` of the generated package. |
| wrong, cause not proved | `steady_state/Gali_2015_chapter_6_4` | wrong | `irfs.pi_p_ann_eps_a`, `irfs.pi_w_ann_eps_a` differ by 5e-8 and 7e-10 (rtol 1e-8), the other IRFs agree; no cause found (annualised inflation in a Ramsey-type steady state). |

The tables of the earlier pass below keep their original text; the section above is the current status of every file that was refused when this pass started.

## Pass rf2: second pass over the 63 files still refused

Run with `tools/accept_pydyn.py --jobs 1` then `tools/accept_compare.py`; before-verdicts from `/home/claude/sweep_rfm`. Folders touched by shared changes (kalman, kalman_filter_smoother, observation_trends_and_prefiltering, moments, particle, pac, model-inversion, var-expectations, backward models, ecb, shock_decomposition, lmmcp, estimation/hssmc, estimation/heteroskedastic_shocks, dsge-var) were rerun: no file got worse (the ecb contribution-plots files stay excluded through a wider `expect`).

### Fixed

| cause | files | before -> after | what was done |
|---|---|---|---|
| SMC samplers (hssmc, dsmh) through `pydyn.dynare` | `estimation/hssmc/dsge_base_hssmc`, `particle/dsge_base_HSSMC` | refused -> wrong (known) | posterior statistics from the particles, `oo_.MarginalDensity.hssmc`; analyses that need MH draws are refused with a message. `wrong` is a Dynare quirk (`accept_known.json`): libm last-bit sensitivity of the steady-state residual check flips 43 of 1000 prior particles. |
| DSGE-VAR `bayesian_irf` | `dsge-var/dsgevar_forward_calibrated_lambda`, `dsge-var/dsgevar_forward_estimated_lambda` | refused -> partial | `oo_.PosteriorIRF.bvardsge` (inverse-Wishart / matrix-normal draws in Dynare's order, qr2 rotation). Partial only through the optimiser end point. |
| `oo_.FilteredVariablesShockDecomposition`, `selected_variables_only` with `filter_covariance` | `observation_trends_and_prefiltering/ML/Trend_no_prefilter_selected_var`, `kalman_filter_smoother/check_variable_dimensions/fs2000_ML` | refused -> partial, refused -> wrong (known quirk, stored steady state) | `filter_decomposition` in the multivariate and univariate smoothers. |
| `perfect_foresight_problem` | `lmmcp/sw_newton` | refused -> match | stacked residual callable. |
| `<model>.var_expectations.<name>.evaluate`, dseries `log/exp/diff`, `ds(-k)` | `var-expectations/10/example1`, `var-expectations/12/example1` | refused -> match | evaluated from the terms stored at `var_expectation.print`. |
| `shock_decomposition_backward` | `shock_decomposition/shock_decomp_backward` | refused -> match | port of `backward_model.shock_decomposition.m`. |
| univariate smoother with `heteroskedastic_filter`; theoretical moments with correlated measurement errors | `estimation/heteroskedastic_shocks/fs2000_het`, `fs2000_het_corr` | refused -> wrong (known) | time-varying Q in the univariate (and augmented, kalman_algo 2/4) smoother; moments use diag(M_.H) as Dynare. `wrong` = newrat end point (1e-4 mode difference, as the partial siblings). |
| `oo_.dr.full_rank` of backward models | (field) | | set to 1 as `stochastic_solvers.m`. |

### Still refused (reason, estimate)

| cause | files | estimate |
|---|---|---|
| lyapunov_fp | `kalman/lyapunov/fs2000_lyap` | left refused on purpose: Dynare's method 3 keeps a persistent warm start (maxit 300, tol 1e-10), so the result depends on call history; not reproducible faithfully. |
| smoother_redux | `kalman_filter_smoother/fs2000_smoother_redux`, `trend_cycle_smoother_redux`, `occbin/filter/NKM_calib_smoother` | M-L. Tried running the full smoother: `trend_cycle` then differs only in a field now fixed, but `fs2000` differs in `Smoother.Variance` (8.9e-2) and `Init_State` (up to 1e-2): needs the reduced state space and Dynare's static-variable reconstruction. |
| nonlinear_filter_initialization=2, particle.pruning | `particle/first_spec`, `local_state_space_iteration_k_test`, `first_spec_MCMC` | M-L: the 5000-period simulation draws from the global randn stream whose state depends on every earlier draw and filter evaluation. |
| estimate_initial_states_endogenous_prior | `estimation/slice/fs2000_estimate_initial_states` | done 8 Dec (partial). |
| the `prior` command | `gsa/ls2003prior` | M. |
| extended path (Stroud, sparse tree, hybrid, extended_path_mc) | 5 `ep/` files | M each, not started. |
| identification posterior_mode | `optimal_policy/Ramsey/Ramsey_Example_estimation` | blocked by the pdflatex decision as well; no file flips. |
| mode_compute=@fn, newrat Hessian 0/2, InitialInverseHessian | `optimizers/*` | optimiser owner. |
| L items, untouched | order > 3, OccBin estimation/smoother, struct arrays, pruned_state_space, model_inversion with leads, order-3 particle, MH_recover/metropolis | as in Pass rf. |

Decisions needed (unchanged): `system('pdflatex')` in the identification files, `homotopy_setup(from_initval_to_endval)` flag, sandbox widening.

## Pass rf3: third pass over the 48 files still refused

Run with `tools/accept_pydyn.py --jobs 1` then `tools/accept_compare.py`; before-verdicts from `/home/claude/sweep_wr4m`. Folders touched by shared changes (ep, gsa/ls2003prior, kalman_filter_smoother, particle, kalman, estimation, dsge-var, moments, shock_decomposition, observation_trends_and_prefiltering; 183 files) were rerun: no file got worse.

### Fixed

| cause | files | before -> after | what was done |
|---|---|---|---|
| Stochastic extended path: sparse tree (`algo=1`), Stroud-Cubature-3 and -5, `hybrid=2`, `extended_path_mc` | `ep/integration/burnside`, `ep/rbc_mc`, `ep/zeroshocks/rs`, `ep/zeroshocks/rstrue` | refused -> match (4 files) | ports of `ep_problem_1.m`, `setup_integration_nodes.m` (Stroud rules, Gauss-Hermite fallback for one shock), the hybrid correction `0.5*ghs2` on the lead block (state-space `oo_.dr` fields as `extended_path.m` leaves them) and `extended_path_mc.m` (order 0). Tests: `tests/test_ep_rf3.py` against Octave (`reference/oo/ep_sep2`, `ep_sep3`). |
| `smoother_redux` | `kalman_filter_smoother/fs2000_smoother_redux`, `trend_cycle_smoother_redux` | refused -> match | `DsgeSmoother`'s restricted state space: static variables rebuilt as `C a + D e`, lagged static variables without covariances, zero `Init_State` for static variables. Refused with `filter_decomposition` and diffuse periods (Dynare's diffuse code carries zeros there). |
| the `prior` command | `gsa/ls2003prior` | refused -> match | oo_/M_ as Dynare leaves them after `prior ...` (state-space fields of `oo_.dr`, `oo_.prior`, `options_.varlist`). The displays and files of the sub-commands (`plot`, `table`, `simulate`, `optimize`) are not produced; a warning says which. |
| `nonlinear_filter_initialization=2`, `particle.pruning` | `particle/first_spec` | refused -> partial (only `dr.g_0..g_3`, the folded tensors pydyn never builds) | `non_linear_dsge_likelihood.m`: 5000-period `simult` (pruned or not) from the run's Octave stream in Dynare's draw order, `cov` of periods 2001:5000, started at the steady state of the initial parameter values (what Dynare passes as `endo_steady_state`: a transient of 0.9965^t survives to 1e-5 in the variance). Reference `reference/nl_rbc_init2.mat`: variance 1e-10, likelihood 1e-9. `estimation` with a nonlinear filter and `mode_compute=0` goes on after the mode as Dynare does (`oo_.posterior.optimization`, `posterior_mode`, `posterior_std_at_mode`). `stoch_simul` keeps `restrict_var_list`, `restrict_columns`, `obs_var` of the previous `oo_.dr` (`resol.m`). |

### Still refused (reason, estimate)

| cause | files | estimate |
|---|---|---|
| hybrid stochastic extended path with `hybrid=4` | `ep/hybrid/rs` | L: needs the order-4 perturbation (`ghs2`, `ghs4` of k_order at order 4); pydyn's k-order library stops at 3. |
| order > 3 perturbation | `ep/burnside`, `decision_rules/k_order/burnside_k_order`, `optimal_policy/neo_growth_k_order` | L, as before. |
| `bayesian_irf`, `moments_varendo` at order 2 | `particle/first_spec_MCMC` | M: the particle-filter MCMC itself runs, the posterior IRFs need the second-order IRF code at each draw (and Dynare's draw order for the simulations; the likelihood's 5000-period simulation shares the chain's stream). |
| `tic`/`toc` and the mex functions `local_state_space_iteration_2/k`, `folded_to_unfolded_dr` | `particle/local_state_space_iteration_k_test` | M: the timing output is non-deterministic (refused on purpose by the sandbox rule), the functions themselves are small. Needs `first_spec` run first (reads `my_data.mat`). |
| `pruned_SS.pruned_state_space_system` | `stochastic_simulations/pruning/*` (3 files, `fs2000_pruning` also needs `local_state_space_iteration_2/3`) | M-L. |
| `shock_paths` statement | `deterministic_simulations/ramst_shock_paths_pfwee` | M: `self.`, `prev.`, `learnt_in(...)` expressions in the preprocessor output. |
| `smoother_redux` with OccBin | `occbin/filter/NKM_calib_smoother` | L (OccBin owner). |
| `prior_posterior_function` | 3 files | M-L. |
| the remaining causes of Pass rf2 | | unchanged. |

Decisions needed (unchanged): `system('pdflatex')` in the identification files, `homotopy_setup(from_initval_to_endval)` flag, sandbox widening. New: should the `prior` command's `plot`/`table`/`simulate`/`optimize` sub-commands, which have no oo_ effect, stay as a warning, or should they refuse the file?

## Pass rf4: fourth pass over the 40 files still refused

Run with `tools/accept_pydyn.py --jobs 1` then `tools/accept_compare.py`; before-verdicts from `/home/claude/sweep_rf3m`. Reran particle, prior_posterior_function, identification, deterministic_simulations/pfwee and the pruning files: no file in those folders got worse.

### Fixed

| cause | files | before -> after | what was done |
|---|---|---|---|
| `prior_function` / `posterior_function`, system priors | `prior_posterior_function/fs2000_prior_posterior_function`, `estimation/system_prior_restriction/Gali_2015`, `examples/estimation/gali_2015` | refused -> partial (3) | port of `execute_prior_posterior_function.m`, `<fname>_prior_restrictions.m` hooks in the estimation objective, `mh_optimal_bandwidth`, `kernel_density_estimate`. Test: `tests/test_ppf_rf4.py`. |
| Pruned state space | `stochastic_simulations/pruning/{AS_pruned_state_space_red_shock, AnSchorfheide_pruned_state_space, fs2000_pruning}` | refused -> partial (3) | `pruned_SS.pruned_state_space_system` (orders 1 to 3), mex `local_state_space_iteration_2/_3` as builtins (`pydyn/pruned_ss.py`). Test: `tests/test_pruned_ss_rf4.py`. |
| `shock_paths` in expression form | `deterministic_simulations/ramst_shock_paths_pfwee` | refused -> match | run the `shock_paths_N.m` functions the preprocessor writes (the 7.2 JSON is invalid and lossy). Test: `tests/test_shock_paths_rf4.py`. |
| Posterior IRFs / moments at order 2; `selected_variables_only` with posterior smoother; identification at posterior parameter sets | `particle/first_spec_MCMC` (now runs), `identification/Ramsey_Example_estimation` (stops only at `system('pdflatex')`) | refused -> wrong (first_spec_MCMC), refused -> refused (later statement) | generalised posterior IRFs, order-2 `moments_varendo`, `posterior_getter` in `Identification`. Test: `tests/test_ident_postmode_rf4.py`. |

### Still refused or wrong

- `particle/first_spec_MCMC`: **resolved** — matches in all 848 rows since 8 Dec (`PosteriorIRF` variable list per `check_list_of_variables`; `docs/reports/2026-12-08-not-produced-partials.md`).
- `identification/ident_unit_root`: needs the diffuse filter in the identification likelihood; judged expensive, left refused.
- `estimation/fs2000` with the posterior smoother: **resolved** — runs; partial only through skipped end-point rows (8 Dec).
- `Ramsey_Example_estimation`: `system('pdflatex')` (user decision).
- Prior draws from beta, gamma and inverse-gamma priors: **resolved** — Octave's draws are recorded and replayed in tests (#47).

## F: fix list, sorted by files unblocked per effort

Effort weights for the sort: S 0.5, S-M 1, M 2, M-L 3, L 5 days.

| # | group | files | size | exact missing piece |
|---|---|---|---|---|
| 1 | osr_opt_algo | 6 | S | `osr` with `opt_algo` 1, 3, 8, 9: map them to the scipy equivalents already used for `mode_compute` 1, 3, 7, 8, 9 (only csminwel, opt_algo=4, exists today). | **Status: DONE in work_f (runs; some files verdict wrong from optimiser end point, known_json entries pending).**
| 2 | char_matrix | 5 | S | char-matrix value type in the interpreter (`var_list_`, occbin `char` rows: padded rows, row indexing, `strvcat`/`char`/`deblank`). | **Status: DONE in work_f (ar_qz_test, Gali_discretion match; occbin files advance to unpack_simulations).**
| 3 | plot_noop | 4 | S | `figure`, `subplot`, `plot`, `legend`, `title`, `hold` etc. in .mod MATLAB code are refused ('pydyn draws nothing'). Policy decision: accept them as no-ops (or draw with matplotlib). Needs the owner's OK because it is a refusal by design. | **Status: DONE in work_f (accepted, draws nothing; print/saveas/savefig refused).**
| 4 | misc_small | 11 | mixed | eleven unrelated single-file gaps, listed below. |
| 5 | struct_fields | 7 | S-M | fields of `M_`, `options_`, `oo_` read by the mods: `M_.exo_partitions`, `M_.endo_partitions`, `M_.observed_exo_names`, `options_.varobs`/`varobs_id`, `oo_.initval_series`, `options_.heteroskedastic_shocks`, `M_.aux_vars` as a struct array, `oo_.FilteredVariablesShockDecomposition`. | **Status: PARTLY done in work_f (partitions, observed_exo_names, varobs/varobs_id; initval_series open).**
| 6 | consider_only_observed | 3 | S | `moments_varendo` with `consider_only_observed` after `estimation(...)`: the .mod lists no variables and uses no `consider_all_*`, so the refusal looks mis-triggered by `consider_only_observed` (to confirm); fix the option handling. | **Status: CODED in work_f, 3 files not re-run.**
| 7 | missing_functions | 11 | M | single Dynare internals or builtins called from .mod code, each small: `dynare_resolve`, `diff`, `mult_elimination`, `evaluate_planner_objective`, `shock_decomposition_backward`, `sample_hp_filter`, `generate_trace_plots`, `fataltest` (test helper), `perfect_foresight_problem` (lmmcp/sw_newton), `extended_path_mc`. |
| 8 | dseries_readers | 5 | S-M | `dseries('x.m')`, `dseries('x.csv')`, xlsx/`.xls` data files in `estimation(datafile=...)`, and `dseries('file')` with a path (only .mat is read today). | **Status: NOT done: see NOTES.md.**
| 9 | set_time | 2 | S | `set_time` statement (sets `M_.start_date`/`options_.initial_period`); needed before `dseries` data are aligned. | **Status: NOT done: see NOTES.md.**
| 10 | datafile_m_script | 2 | S | estimation data file written as a MATLAB script with statements other than `name = expression` (`clear`, a bare name, `reshape(...)`): extend the data-file mini-interpreter. |
| 11 | smoother_only_noparams | 4 | S-M | `estimation(...)` without an `estimated_params` block (smoother or filter at the calibrated parameters): allow an empty estimated set; Dynare then uses `M_.params` as the mode. |
| 12 | occbin_xls | 2 | S | `occbin_write_regimes_xls` (writes regimes to an .xls file): write csv/xlsx with the same cells, or accept as a documented no-op. |
| 13 | identification_misc (pdflatex) | 2 | S | `system('pdflatex ...')` at the end of `identification` files (as2007, fs2000_corr): incidental LaTeX build; allow `system` for a whitelist of commands that do not affect results, or skip. |
| 14 | est_params_multi | 3 | S-M | several `estimated_params` blocks in one file (second block adds to or replaces the first): merge as Dynare's `estim_params_` does. |
| 15 | mode_compute | 6 | M | `mode_compute` 2 (simulated annealing), 10 (simpsa), 101 (solvopt); `optim=(...)` option string `InitialInverseHessian='eye(9)*.0001'`; `newrat` with `Hessian=0|2` (outer-product Hessian from univariate filters); `mode_compute=@fn` custom optimiser wrapper (`fs2000_w`). |
| 16 | mh_posterior_mode | 6 | M | estimation option `mh_posterior_mode_estimation` (start an optimiser from the MH posterior mode), used by the six particle-filter files. |
| 17 | hssmc | 2 | S-M | `posterior_sampling_method='hssmc'`: the sampler returns an `SMCResult` that post-processing does `float()` on (`dsge_base_hssmc`, `particle/dsge_base_HSSMC`); wire the SMC result into the posterior statistics. |
| 18 | pruned_simult | 4 | M | `simult_` at order 2 and 3 with pruning, and the `pruned_SS` object (`pruned_SS.*`): simulations of the pruned state space. |
| 19 | particle_other | 5 | M-L | particle files: `nonlinear_filter_initialization=2` (ergodic variance from a 5000-period simulation; 2 files, M), `particle.pruning` (1, M), estimation at order 3 (2, L; only order 2 is implemented). |
| 20 | smoother_redux | 3 | M | `smoother_redux` (reduced-state smoother); also used by occbin `NKM_calib_smoother`. |
| 21 | shock_paths | 2 | M | `shock_paths` statement for controlled / anticipated shock paths in perfect foresight (`ramst_shock_paths_*`). |
| 22 | homotopy | 2 | M | `homotopy_setup` + the `homotopy` statement of `steady`/`perfect_foresight_solver`, incl. `homotopy_exclude_varexo` (`oo_.endo_simul` field `sim1`). |
| 23 | var_expectations_eval | 2 | M | `var_expectations` model package functions (`<model>.var_expectations.<name>.evaluate`). |
| 24 | dsgevar_irf | 2 | M | `bayesian_irf` with `dsge_var` (inverse-Wishart draws for the DSGE-VAR IRFs). |
| 25 | selected_vars_only | 2 | M | `selected_variables_only` combined with the posterior smoother / `filtered_vars` / `filter_covariance` / `smoothed_state_uncertainty`. |
| 26 | stack_algo7 | 2 | M | `stack_solve_algo=7` on models with exogenous lags/leads does not converge as in Dynare (`rbc_det_stack_solve_algo_7_exo_lag/lead`): diagnose. |
| 27 | corr_ME_theory | 2 | M | theoretical moments with correlated measurement errors (`fs2000_het_corr`) and the diffuse univariate smoother (`kalman_algo=4`) with correlated measurement errors (`fs2000_uncorr_ME_missing`). |
| 28 | identification_misc (diffuse) | 2 | M | `identification` with the diffuse filter (unit roots, `ident_unit_root`); `identification(parameter_set=posterior_mode)` (S, `Ramsey_Example_estimation`). |
| 29 | order_gt3 | 4 | L | stochastic simulation with `order` > 3 (burnside_k_order, neo_growth_k_order, neo_growth_ramsey_k_order, ep/burnside): the preprocessor output only has derivatives to order 3; needs preprocessor `output=` higher or pydyn's own k-order tensors. |
| 30 | sep | 4 | L | stochastic extended path: sparse tree (`ep.stochastic.order`, perfect/sparse tree), `hybrid_order`, plus `tic/toc` in `ep/integration/burnside`. |
| 31 | model_inversion_leads | 2 | M-L | `model_inversion` (`shocks` + `histval`/`inversion`) for models with leads: a perfect-foresight problem per period. |
| 32 | prior_command | 1 | M | the `prior` command: `prior plot|table|moments|simulate|optimize` (one file, gsa/ls2003prior). |
| 33 | occbin_filter | 2 | L | estimation with `occbin_constraints` (piecewise-linear Kalman / inversion filter for occbin models). |

### Files per group

**1. osr_opt_algo** (6, S)

- `optimal_policy/OSR/OSR_planner_objective`
- `optimal_policy/OSR/osr_example`
- `optimal_policy/OSR/osr_example_param_bounds`
- `optimal_policy/OSR/osr_obj_corr_algo_3`
- `optimal_policy/OSR/osr_obj_corr_algo_8`
- `optimal_policy/OSR/osr_obj_corr_algo_9`

**2. char_matrix** (5, S)

- `conditional_variance_decomposition/example1`
- `decision_rules/ar_qz_test`
- `discretionary_policy/Gali_discretion`
- `occbin/model_borrcon/borrcon`
- `occbin/model_borrcon/borrcon_0_std_shocks`

**3. plot_noop** (4, S)

- `estimation/system_prior_restriction/Gali_2015`
- `examples/estimation/gali_2015`
- `forecast/Hansen_exo_det_forecast`
- `steady_state/Gali_2015_chapter_6_4`

**4. misc_small** (11, mixed)

- `decision_rules/first_order/walsh`: S: call of a function in a namespace (`matlab.namespace.y_k(...)`) is not tokenised.
- `deterministic_simulations/Solow_no_varexo`: S: `perfect_foresight_solver` on a model without `varexo`: a None is multiplied (bug).
- `discretionary_policy/dennis_1_estim`: S-M: `estimation` boolean index size mismatch (4 vs 5): bug with discretionary policy and observables.
- `estimation/fs2000_estimated_params_remove`: S: `estimated_params_remove` statement.
- `estimation/fs2000_initialize_from_calib`: S: `estimated_params_init(use_calibration)` when a `corr` listed is not estimated.
- `estimation/slice/fs2000_estimate_initial_states`: ported 8 Dec (partial: prior-bound noise), see `docs/reports/2026-12-08-initial-states.md`.
- `examples/optimal_policy/nk_ramsey_steady_file`: S: the user steady-state file is run by the interpreter and `R` is unknown there (Ramsey steady-state file).
- `histval_initval_file/ramst_data_generate`: M: `fopen`/`fprintf`/`fclose` writing data files from the .mod (file-system calls are refused today).
- `histval_initval_file/ramst_initval_file_with_dseries`: S-M: `initval_file(series=ds)` reading a dseries of the workspace.
- `kalman_filter_smoother/SOE`: S: `calib_smoother(datafile=...)`: observed variables not found in the data (data file naming/macro; diagnose).
- `prior_posterior_function/fs2000_prior_posterior_function`: M: `prior_posterior_function` statement.

**5. struct_fields** (7, S-M)

- `estimation/heteroskedastic_shocks/fs2000_het_sample_restriction`
- `exogenous-observed-variables/preprocessor`
- `histval_initval_file/sim_exo_lead_lag_initvalf`
- `kalman_filter_smoother/check_variable_dimensions/fs2000_ML`
- `partitioning/partitions`
- `smoother2histval/fs2000_simul`
- `write/example1`

**6. consider_only_observed** (3, S)

- `estimation/fs2000_with_weibull_prior`
- `kalman_initial_state/fs2000_kalman_initial`
- `kalman_initial_state/fs2000_kalman_initial_2_lag`

**7. missing_functions** (11, M)

- `deterministic_simulations/rbc_det_exo_lag_2b`
- `deterministic_simulations/rbc_det_exo_lag_2c`
- `ep/rbc_mc`
- `estimation/slice/fs2000_slice_use_prior`
- `kalman_filter_smoother/test_compute_Pinf_Pstar`
- `lmmcp/sw_newton`
- `moments/example1_hp_test`
- `optimal_policy/Ramsey/Gali_commitment`
- `optimal_policy/mult_elimination_test`
- `optimal_policy/neo_growth_ramsey`
- `shock_decomposition/shock_decomp_backward`

**8. dseries_readers** (5, S-M)

- `data/mod1a`
- `dates/dseries_interact`
- `dates/fs2000`
- `estimation/heteroskedastic_shocks/fs2000_het_dates`
- `fs2000/fs2000_calib_dseries`

**9. set_time** (2, S)

- `fs2000/fs2000_dseries_a`
- `fs2000/fs2000_dseries_b`

**10. datafile_m_script** (2, S)

- `estimation/no_init_estimation_check_first_obs/fs2000_init_check`
- `parallel/ls2003`

**11. smoother_only_noparams** (4, S-M)

- `kalman_filter_smoother/fs2000_smoother_only`
- `kalman_filter_smoother/fs2000_smoother_only_ns`
- `kalman_initial_state/fs2000_ns_smoother_only_initial_state`
- `kalman_initial_state/fs2000_smoother_only_initial_state`

**12. occbin_xls** (2, S)

- `occbin/model_irrcap_twoconstraints/dynrbc`
- `occbin/model_irrcap_twoconstraints/dynrbc_0_std_shocks`

**13. identification_misc:pdflatex** (2, S)

- `identification/as2007/as2007`
- `identification/correlated_errors/fs2000_corr`

**14. est_params_multi** (3, S-M)

- `analytic_derivatives/fs2000_analytic_derivation`
- `analytic_derivatives/fs2000_analytic_derivation_diag_H`
- `moments/fs2000_post_moments`

**15. mode_compute** (6, M)

- `optimizers/fs2000_10`
- `optimizers/fs2000_101`
- `optimizers/fs2000_2`
- `optimizers/fs2000_4_with_optim`
- `optimizers/fs2000_5`
- `optimizers/fs2000_w`

**16. mh_posterior_mode** (6, M)

- `particle/dsge_base_apf`
- `particle/dsge_base_cpf`
- `particle/dsge_base_gf`
- `particle/dsge_base_gmf`
- `particle/dsge_base_nlkf`
- `particle/dsge_base_sis`

**17. hssmc** (2, S-M)

- `estimation/hssmc/dsge_base_hssmc`
- `particle/dsge_base_HSSMC`

**18. pruned_simult** (4, M)

- `stochastic_simulations/fs2000_k_order_simul`
- `stochastic_simulations/pruning/AS_pruned_state_space_red_shock`
- `stochastic_simulations/pruning/AnSchorfheide_pruned_state_space`
- `stochastic_simulations/pruning/fs2000_pruning`

**19. particle_other** (5, M-L)

- `particle/dsge_base_Liu_West`
- `particle/first_spec`
- `particle/first_spec_MCMC`
- `particle/local_state_space_iteration_3_test`
- `particle/local_state_space_iteration_k_test`

**20. smoother_redux** (3, M)

- `kalman_filter_smoother/fs2000_smoother_redux`
- `kalman_filter_smoother/trend_cycle_smoother_redux`
- `occbin/filter/NKM_calib_smoother`

**21. shock_paths** (2, M)

- `deterministic_simulations/ramst_shock_paths_controlled`
- `deterministic_simulations/ramst_shock_paths_pfwee`

**22. homotopy** (2, M)

- `deterministic_simulations/homotopy_exclude_varexo`
- `steady_state/homotopy/homotopy_from_initval_to_endval`

**23. var_expectations_eval** (2, M)

- `var-expectations/10/example1`
- `var-expectations/12/example1`

**24. dsgevar_irf** (2, M)

- `dsge-var/dsgevar_forward_calibrated_lambda`
- `dsge-var/dsgevar_forward_estimated_lambda`

**25. selected_vars_only** (2, M)

- `estimation/fs2000`
- `observation_trends_and_prefiltering/ML/Trend_no_prefilter_selected_var`

**26. stack_algo7** (2, M)

- `deterministic_simulations/rbc_det_stack_solve_algo_7_exo_lag`
- `deterministic_simulations/rbc_det_stack_solve_algo_7_exo_lead`

**27. corr_ME_theory** (2, M)

- `estimation/heteroskedastic_shocks/fs2000_het_corr`
- `kalman/likelihood_from_dynare/fs2000_uncorr_ME_missing`

**28. identification_misc:diffuse** (2, M)

- `identification/ident_unit_root/ident_unit_root`
- `optimal_policy/Ramsey/Ramsey_Example_estimation`

**29. order_gt3** (4, L)

- `decision_rules/k_order/burnside_k_order`
- `ep/burnside`
- `optimal_policy/neo_growth_k_order`
- `optimal_policy/neo_growth_ramsey_k_order`

**30. sep** (4, L)

- `ep/hybrid/rs`
- `ep/integration/burnside`
- `ep/zeroshocks/rs`
- `ep/zeroshocks/rstrue`

**31. model_inversion_leads** (2, M-L)

- `model-inversion/nk-1/invert`
- `model-inversion/nk-2/invert`

**32. prior_command** (1, M)

- `gsa/ls2003prior`

**33. occbin_filter** (2, L)

- `occbin/filter/NKM_0_std_shocks`
- `occbin/filter/NKM_non_restrict_state_space`

## T: toolboxes not ported (excluded through the scope file)

Scope entries in `tools/accept_scope_pydyn.json` (feature, ids and an `expect` regex of the refusal message). A file counts as T when the toolbox is the first blocker, or when the file is a test of that toolbox whose first blocker is a small gap that would not unblock it (noted).

| toolbox | files |
|---|---|
| method of moments (`method_of_moments`, `matched_moments`, `matched_irfs`) | 24, ported since: `docs/METHOD_OF_MOMENTS.md` |
| global sensitivity analysis (`dynare_sensitivity`) | 3 |
| `irf_calibration` / `moment_calibration` | 1 |
| Markov-switching SBVAR / DSGE (`svar_identification`, `markov_switching`): ported on 25 December 2026, `docs/MS_SBVAR.md` | 0 |
| BVAR (`bvar_density`, `bvar_forecast`; `bvar_and_dsge` first meets a data-file `clear`) | 2 |
| partial information solution | 4 |
| skewed shocks, skewed Kalman filter (ported 25 Dec 2026) | 4 |
| reporting package (first meets a dseries frequency mix in its data preparation) | 1 |
| balanced growth path package | 2 |
| `plot_contributions` (first meets a dseries parse/index gap) | 2 |
| semi-structural tools (existing entry, widened: first meets the dseries csv reader / `firstdate`) | 4 |

Method-of-moments files `RBC_MoM_prefilter`, `RBC_MoM_SMM_ME`, `RBC_MoM_SMM_ME_filter` first read `options_.varobs`, a field pydyn does not expose; fixing that alone does not run them (the `method_of_moments` command follows), so they are T.

## D: outside pydyn (23 files)

- **mode_file** (11): `mode_file` points at the output of another test (`algo1`, `algo3`, `algoH1`, `fs2000_*_ME`, `fs2000_het`...) that the sweep does not run first; a harness fix (run the producing test first, as the Dynare run order does) would let them compare. Not a pydyn gap.
  - `estimation/heteroskedastic_shocks/fs2000_het`
  - `kalman/likelihood_from_dynare/fs2000_corr_ME`
  - `kalman/likelihood_from_dynare/fs2000_corr_ME_missing`
  - `kalman/likelihood_from_dynare/fs2000_uncorr_ME`
  - `kalman/likelihood_from_dynare/fs2000ns_corr_ME`
  - `kalman/likelihood_from_dynare/fs2000ns_corr_ME_missing`
  - `kalman/likelihood_from_dynare/fs2000ns_uncorr_ME`
  - `kalman/likelihood_from_dynare/fs2000ns_uncorr_ME_missing`
  - `kalman_filter_smoother/algo2`
  - `kalman_filter_smoother/algo4`
  - `kalman_filter_smoother/algoH2`
- **mh_recover** (5): `MH_recover/*` and `fs2000_MCMC_jumping_covariance` copy/load Metropolis files written by an earlier run.
  - `estimation/MH_recover/fs2000_recover`
  - `estimation/MH_recover/fs2000_recover_2`
  - `estimation/MH_recover/fs2000_recover_3`
  - `estimation/MH_recover/fs2000_recover_tarb`
  - `estimation/fs2000_MCMC_jumping_covariance`
- **env_branch** (4): `optimizers/fs2000_1`, `fs2000_3`, `fs2000_7`, `kalman/lyapunov/fs2000_lyap` choose a branch with `user_has_octave_package(...)` or `exist("fminunc","file")`: the result depends on which packages the Octave of the reference had; pydyn refuses to guess.
  - `kalman/lyapunov/fs2000_lyap`
  - `optimizers/fs2000_1`
  - `optimizers/fs2000_3`
  - `optimizers/fs2000_7`
- **other_test_output** (3): `var-expectations/4`, `4-with-time-shift` load `../3/weights.mat`; `preprocessor_checks/ramst_model_edit` loads `../deterministic_simulations/ramst` results.
  - `preprocessor_checks/ramst_model_edit`
  - `var-expectations/4-with-time-shift/example1`
  - `var-expectations/4/example1`

## O: other (1 file after the follow-up)

Follow-up (work copy /home/claude/work_det, not yet regenerated into the counts above): 6 of the 7 O files were investigated.

- `kalman_filter_smoother/compare_results_simulation/{fs2000, fs2000_loglinear, fs2000_ML, fs2000_ML_loglinear}`: two pydyn bugs found and fixed. (1) The smoother read the `.m` data file with a plain-number reader and ignored the `gy_obs = log(gy_obs)` lines at the end of `fsdat_simul_logged.m`, so the smoothed observed variables were levels instead of logs. (2) `resol` under `loglinear` returned `dr.ys` equal to the live `oo_.steady_state` instead of the steady state at the parameters of the `M_` it was given. The files now run; `fs2000` and `fs2000_loglinear` are partial (MCMC end point, as for other MH files) and the two ML files are documented in `tools/accept_known.json` as optimiser end point differences (the ML likelihood is nearly degenerate, psi -> 1: a 1e-7 change of the starting alp moves newrat's end point from alp=0.683, rho=-0.40 to alp=0.707, rho=0.735; Dynare's is 0.726, 0.730).
- `forecast/example1_varexo_det`, `forecast/forecast_test_AR1_varexo_det_order_2`: the refusal at order > 1 was not needed. `pydyn.forecast` already replays Dynare's draw order; the results layer now passes its Octave stream to it. Both files run and every `oo_.forecast` field matches the Octave reference; the verdict is partial only because of `dr.exo_det_length`, `dr.ghud`, `dr.ghxud` (F item: fields of the varexo_det decision rule).
- `stochastic_simulations/example2long` (still refused): the mod compares `ghxx` of two equivalent models to 1e-12 absolute. pydyn gives a difference of 1.6e-12 (ghx 3.6e-14, ghxx values up to 43, so about 4e-14 relative) against Octave's 1.4e-14, and Octave's own `use_dll` path gives 3.3e-13. Each pydyn dr matches the Octave dr of the same model to 3e-13 (example1long) and 1.9e-12 (example2long). This is rounding noise in a threshold tuned to Octave's linear algebra, not a wrong result. `example2long_use_dll` passes in pydyn.

## Pass rf5: the six items (prior, prior_sampler, solve_algo=2, lyapunov_fp, homotopy_setup, complex standard deviations)

Run with `tools/accept_pydyn.py --out /home/claude/sweep_port --force` on `estimation/`, `kalman`, `steady_state`, `observation_trends_and_prefiltering`, `moments`, `gsa`, `block_bytecode` and `prior` (221 files), compared with `tools/accept_compare.py --scope tools/accept_scope_pydyn.json`; before-verdicts from `/home/claude/sweep_mhm/_verdicts.json`. No file got worse.

### Fixed

| item | files | before -> after | what was done |
|---|---|---|---|
| `lyapunov_fp` | `kalman/lyapunov/fs2000_lyap` | refused -> partial | fixed-point solver with Dynare's persistent warm start; the 12-call sequence of the file is replayed exactly. Test: `tests/test_lyapunov_fp_rf5.py`. |
| `homotopy_setup(from_initval_to_endval)` | `steady_state/homotopy/homotopy_from_initval_to_endval` | refused -> match | the flag is read from the macro-expanded source of the same preprocessor run (`savemacro=`, no second run, about 0.3 ms). Test: `tests/test_homotopy_endval_rf5.py`. |
| complex standard deviations in `oo_`, complex-aware comparer | `observation_trends_and_prefiltering/{MCMC,ML}/*` (12 files) | partial -> match | stored as complex numbers; `accept_compare.py` compares real and imaginary parts. Test: `tests/test_complex_std_rf5.py`. |
| `solve_algo=2` | no file changed verdict | | `dynare_solve` with `solve1`/`lnsrch1` on the Dulmage-Mendelsohn blocks. The `block` and `bytecode` options are not distinguished (known limit). |
| `prior` command, `prior_sampler`, `prior/definition.mat`, `compute_moments_varendo('prior')` | `moments/fs2000_post_moments` (still partial, prior moments now produced), `gsa/ls2003prior` (match, `prior` runs) | | the gamma, beta, inverse gamma and Weibull draws call Octave's unseeded `randg`/`rande`; tests replay an Octave recording (`docs/REPLAY.md`). Tests: `tests/test_prior_rf5.py`, `tests/test_replay.py`. |
| `mh_initialize_from_previous_mcmc` | `estimation/fs2000_init_from_previous` (Dynare fails in the reference run, so not comparable) | | falls out of the `definition.mat` writer; tested against Dynare in a small pair of runs (`reference/prior/mhi`). |

### Still refused or not comparable

- The existing acceptance reference was generated without recording `randg`, so the prior-moment fields of `moments/fs2000_post_moments`, `gsa/ls2003prior` and `estimation/fs2000_init_from_previous` cannot be compared.
- `prior optimize` ends at newrat's end point with a numerical Hessian; not bit-identical to Dynare's.
- Dynare 7.2 crashes in `prior irfs(distribution)` with auxiliary variables, and in `mh_initialize_from_previous_mcmc` when the previous run had two or more chains; pydyn does the sensible thing (`replicate_dynare_bugs` raises the first).
- With `drsave=0` Dynare's `prior_analysis` is broken; pydyn takes the parameters from the draws files.
- Info codes of the prior draws are approximations in two cases (NaN Jacobian; exit code 19 of a steady-state file is not told from the others).

Decisions needed: (1) the comparer's absolute tolerance of 1e-10 swallows imaginary parts below it; (2) whether the acceptance reference of the prior files should be regenerated with the Octave recording hook (`tools/replay_octave`); (3) `solve_algo=2` with `block`/`bytecode` is run as the non-block algorithm.

## Pass rf6: OccBin smoothers and estimation, old RANLIB generators, ident_unit_root, bayestopt_, pfwee struct arrays

Run with `tools/accept_pydyn.py --out /home/claude/sweep_obc --jobs 1 --force --only occbin/ identification/ estimation/ deterministic_simulations/`, compared with `tools/accept_compare.py --scope tools/accept_scope_pydyn.json`; before-verdicts from `/home/claude/sweep_portm/_verdicts.json`.

### Fixed

| item | files | before -> after | what was done |
|---|---|---|---|
| OccBin smoother in `calib_smoother`; `shocks(surprise, overwrite)` | `occbin/model_irrcap_twoconstraints/dynrbc`, `dynrbc_0_std_shocks`; `occbin/borrcon/borrcon`, `borrcon_0_std_shocks` | refused -> match (dynrbc pair), partial -> match (borrcon pair) | `occbin.DSGE_smoother` (linear smoother, piecewise Kalman smoother with regime iterations, conditional smoother, fallbacks) into `oo_.occbin.smoother`/`linear_smoother`; regime histories are struct arrays. The 7.2 JSON drops `overwrite`; the flag is read from the `savemacro=` source of the same preprocessor run (as for `homotopy_setup`). Tests: `tests/test_occbin_smoother_rf6.py`. |
| estimation of OccBin models (piecewise Kalman and inversion-filter smoothers/likelihood) | `occbin/filter/NKM_non_restrict_state_space`, `NKM_0_std_shocks` | refused -> match | `OccbinEstimation` behind `estimation(...)`; `dynare_estimation_init`'s deletion of earlier `shocks(surprise)` blocks is replicated. The data file is MATLAB v7.3. |
| `calib_smoother` with the inversion filter and `smoother_redux` | `occbin/filter/NKM_calib_smoother` | refused -> match | `evaluate_smoother.m` does not assign `oo_.occbin.smoother.regime_history` (it keeps the first call's 111 entries) and sets `error_flag`; the linear smoother under `smoother_redux` has `alphahat0` zero for static variables and a full-state `state_uncertainty0` with rows/columns zeroed only for the "ilagged" static variables; the main smoother's uncertainty is the restricted block embedded in zeros. |
| Octave's old RANLIB generators | none by itself (needed by the NKM files, which call `randn('seed',1)`) | | float32 L'Ecuyer combined generator, Ahrens-Dieter `snorm`, seed from the IEEE bit halves, global old/new switch cleared by `'state'`; checked bit for bit against `octave-cli` (`reference/rf6/old_generators_octave.txt`). Test: `tests/test_old_generators_rf6.py`. |
| MATLAB v7.3 (HDF5) files without h5py | NKM data file; `load` | | `pydyn/mat73.py`: contiguous numeric datasets only; chunked or filtered layouts are refused with a message. The install of h5py was denied in this environment. |
| diffuse filter in `identification` | `identification/ident_unit_root` | refused -> match | |
| `bayestopt_` in full, `save` of `oo_`/`M_`/`options_` with `-append` and subfolders, `load_results_after_load_mh` | `estimation/fs2000` (now stops later, see below) | refused -> refused further on | `set_prior.m` and `dynare_estimation_init.m` fields. |
| `oo_.pfwee.controlled_paths_by_period` | `pfwee_learnt_in*` and the 8 similar files | partial -> match | periods x periods struct array of Dynare 7.2. |

### Still refused or not comparable

- `estimation/fs2000`: stopped at `prior_posterior_statistics('prior', dataset_, ...)` in this pass (see Pass rf7a, where it is done).
- OccBin smoother options not ported (refused with a message): `filtered_vars`/`filter_step_ahead`, `filter_covariance`, `observation_trends`, `heteroskedastic_filter`, the diffuse filter.
- `occbin/filter/NKM` and `occbin/ppf/swpkfppf`: Dynare itself timed out in the reference run.
- `smoother_redux` with a diffuse phase, `filter_decomposition`, `heteroskedastic_filter` or correlated measurement errors and static variables outside the restricted state space stays an error. (Since 29 December only `filter_decomposition`, and a diffuse phase together with correlated measurement errors: `OPTIONS_REFUSED.md`.)

Decisions needed: (1) `fs2000`'s prior statistics (replay recording as in rf5, or leave); (2) `deltaM` is stored as a row here and as a column in Dynare (pre-existing); (3) `load_results_after_load_mh` recomputes and restores; (4) the v7.3 reader's limits.

## Pass rf7b: struct arrays, model_inversion with leads, singleton elimination, k-order particle helpers, gmf

| Item | Files (before -> after) | What was done |
|---|---|---|
| 1. Struct arrays in the interpreter | `smoother2histval/fs2000_simul` refused -> match; `M_.aux_vars` now a 1xn struct array (field order of the preprocessor) | `StructArray` (2-D, column-major) with indexing, assignment, deletion, concatenation, cs-lists (`[s.a]`, `{s.a}`, `[s.a] = deal(...)`), `struct` with cell arguments, `fieldnames`, `isfield`, `rmfield`, `orderfields`, `cell2struct`, `numfields`, `repmat`, `isequal`, `arrayfun`; MAT-file struct arrays read as such. 137 Octave snippets (`reference/matlab_octave_cases/pydyn_struct_cases.txt`): 2 refused (documented), 0 differ. Tests: `tests/test_matlab_octave_cases.py`, `tests/test_struct_arrays_rf7.py`. |
| 3. `model_inversion` with leads | `model-inversion/nk-1/invert`, `nk-2/invert` refused -> match | A perfect-foresight problem with controlled paths per informational period (first period controlled, 25 extra periods, observed exogenous variables as surprises). Test: `tests/test_model_inversion_leads_rf7.py` (nk-2 against Octave, 1e-9). |
| 4. `rbc_det_stack_solve_algo_7_exo_lag/_exo_lead` | both refused -> match | Cause: rounding of the sparse solve (SuperLU vs UMFPACK, which removes singletons before ordering). Row singletons are now eliminated first (`_solve_peeled`), so the two formulations of a model agree bitwise. Affects every stacked perfect-foresight solve at the rounding level. Test: `tests/test_pf_singletons_rf7.py`. |
| 6. k-order particle helpers | `particle/local_state_space_iteration_k_test` refused -> match; `particle/first_spec` partial -> match | `tic` with an output, `folded_to_unfolded_dr`, `local_state_space_iteration_k`, `oo_.dr.g_0..g_k`. Logic bug found by the Octave-mode triage: `initial_estimation_checks` evaluates the likelihood at the initial values for `order>1`, and `non_linear_dsge_likelihood` restores the generator state after the filter, so the `nonlinear_filter_initialization=2` simulation's `randn(nxs,5000)` is what a later `stoch_simul` continues behind. Test: `tests/test_particle_k_rf7.py`. |
| 7. `filter_algorithm=gmf` | `particle/dsge_base_gmf` refused -> match | Gaussian mixture filter with unscented or cubature proposals and distribution approximations (likelihoods of the three estimations of the file equal Dynare's to 1e-9). `distribution_approximation=montecarlo` (importance sampling and EM fit) is refused. Test: `tests/test_gmf_rf7.py`. |

### Not done

- Item 2, `estimation/slice/fs2000_estimate_initial_states`: no longer refused; ported on 8 Dec (`docs/reports/2026-12-08-initial-states.md`), result partial. The sentence that it stays refused is superseded.
- Item 5, `options_.ep.stochastic.hybrid_order = 4` (`ep/hybrid/rs`): needs a fourth-order perturbation (`dr.g_0` of order 4; `model.dynamic_sparse_derivs` and the k-order wrapper stop at order 3). Not a modest extension. Stays refused.
- Item 7, order-3 particle estimation (`dsge_base_Liu_West`, `local_state_space_iteration_3_test`): moved by the coordinator to the higher-order workstream.
- `particle/first_spec_MCMC` stays partial (`PosteriorIRF` has no value from the port), unchanged.

Decisions needed: (1) `x = s.a` for a struct array takes the first element as Octave does; other single-value uses of a cs-list raise; (2) `submodels.StructArray` (`M_.pac` components) is still a tainted value; (3) the `_solve_peeled` change in perfect-foresight solves.

## Pass rf7a: LaTeX output, replay of randg/rande in the acceptance references, estimation/fs2000

Run with `tools/accept_pydyn.py --out /home/claude/sweep_tex --jobs 1 --only identification/ estimation/ moments/ gsa/ particle/ examples/ TeX/ prior optimal_policy/`
and `tools/accept_compare.py --scope tools/accept_scope_pydyn.json`; before-verdicts from `/home/claude/sweep_fidm/_verdicts.json`.  Of the 160 files compared,
147 are unchanged, 13 better, none worse (a sequencing glitch of the first sweep run made `optimal_policy/nk_ramsey_expectation_a` refuse
once; rerun alone and in the sweep folder it is `match`).

### Fixed

| item | files | before -> after | what was done |
|---|---|---|---|
| LaTeX files of the model (`write_latex_original/static/dynamic/steady_state_model`) | `optimal_policy/Ramsey/Ramsey_Example_estimation` and the other files with `write_latex_*` in `accept_ref_tex` (`/home/claude/accept_ref_tex/_tex`) | warns, no file -> files equal to Dynare's | the preprocessor itself writes them (second run in a scratch folder on the macro-expanded source); `docs/LATEX.md` |
| TeX tables: `stoch_simul`/moments/IRF loader, estimation modes, identification collinearity, parameter/definition/prior tables, `collect_latex_files`, plot_priors loader, trace-plot loaders, `prior moments` | as2007, fs2000_corr, Ramsey_Example_estimation, gsa/ls2003prior, estimation/slice/fs2000_slice_use_prior, 12 more | not written -> equal to Octave's | `pydyn/latex.py`; `.tex` comparer `tools/accept_tex.py` in the acceptance |
| `system('pdflatex ...')` | the binder of `Ramsey_Example_estimation`-type files (`TeX/fs2000_corr_ME` calls it; Dynare timed out there) | refused -> run (only on a `.tex` pydyn wrote, `-no-shell-escape`, cwd the .mod folder) | `pydyn.latex.system_call`; any other `system()` stays refused |
| replay of `randg`/`rande` in every prior draw | see Pass table below | wrong -> match | `samplers.prior_draw` goes through `prior_sampler.draw` while a recording is active; `tools/accept_ref_overrides.json` |
| `estimation/fs2000` | | refused -> partial (optimiser end point 1e-7) | the complex number was `oo_.dr.eigval` in the decision-rule size of `select_posterior_draws` (`size_of_the_reduced_form_model.m` counts a complex number once); then `prior_posterior_statistics('prior', ...)` as a function call (prior draws through the replay, smoother and pm3 statistics over them, `oo_` structs of earlier runs are extended as pm3 does) |
| `mh_initialize_from_previous_mcmc` relative paths | `estimation/fs2000_init_from_previous` | dynare-failed in the old reference (run apart from fs2000) -> match | relative paths are relative to the .mod folder; the reference is made in the same invocation as fs2000 |
| classical smoother after the slice sampler's prior start | `estimation/slice/fs2000_slice_use_prior` | wrong -> match | `oo_.dr` is the one DsgeSmoother solves at the posterior mean; `oo_.convergence.*` struct arrays are saved; `raftery_lewis.parameter_names` is always set (mcmc_diagnostics.m) |

### Replay references (`/home/claude/accept_ref_replay`, 20 MB; `/home/claude/accept_ref_tex`, 3.9 MB)

| file | before | after |
|---|---|---|
| `estimation/system_prior_restriction/Gali_2015`, `examples/estimation/gali_2015`, `prior_posterior_function/fs2000_prior_posterior_function`, `moments/fs2000_post_moments` | wrong (unseeded draws) | match |
| `estimation/slice/fs2000_slice_use_prior` | wrong | match |
| `gsa/ls2003prior` | match (draws not compared) | match (with the tex files) |
| `estimation/fs2000` | refused | partial: only the optimiser end point of the first estimation (csminwel, 1e-7 in the mode) |
| `estimation/fs2000_init_from_previous` | dynare-failed | match |
| `identification/as2007/as2007`, `identification/correlated_errors/fs2000_corr` | refused (no tex) | match, including the collinearity tables of the HIGHEST/SMALLEST condition number draws |
| `particle/dsge_base_HSSMC`, `estimation/hssmc/dsge_base_hssmc` | wrong (quirk) | unchanged: no `randg` call at all (uniform/normal priors); the libm `pow` quirk of `accept_known.json` stays |

### Still not done

- `write_latex_*` of the statements of `occbin`, `forecast`, `gsa` and `mom` (their tables), the `_Posterior_Mean_<k>.tex` tables of `GetPosteriorParametersStatistics`
  and the loaders of the convergence, forecast and shock decomposition graphics: the `TeX` option of those commands still writes no file; `TeX/fs2000_corr_ME`
  (Dynare itself timed out in the reference run) is not compared.
- `convergence` tables of `mcmc_diagnostics` with `TeX` (Geweke, Raftery-Lewis, inefficiency factors).
