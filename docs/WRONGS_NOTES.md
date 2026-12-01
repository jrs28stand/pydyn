# Notes on the "wrong" and newly "refused" acceptance files

Work in `/home/claude/work_wr` (from pydyn `main`, local commits only). Verdicts are from `tools/accept_compare.py`; a file
explained by an `accept_known.json` entry keeps the verdict `wrong` (the entry only classifies it in the report).

## Fixed (verdict before -> after)

| file | before | after | root cause and change |
|---|---|---|---|
| stochastic_simulations/example2_simul_replic | refused | match | The .mod tests `isequal(oo_.var, ...)` of two `stoch_simul` calls. Dynare's solvers are deterministic; the C++ k-order library is not (same inputs: `ghxx` differs by 1e-15 between calls, buffer-alignment dependent), and the simulation kernels' rounding depends on memory layout. `pydyn/korder.py`: identical inputs (hash of ys, Sigma, params, derivative lists, order, pruning, qz) return the first result (copies, Fortran layout kept). Test `test_identical_inputs_give_identical_rules`. |
| conditional_variance_decomposition/example1 | wrong | match | `disp_moments.m` draws `randn(n_ME, periods)` for measurement errors on observed variables of the list, after the simulation; pydyn did not, so every later simulation of the file used a shifted Octave stream (and `variance_decomposition_ME` stayed stale). `moments.simulated_moments` now draws them (rng passed from `results_oo`) and computes `variance_decomposition_ME` (including disp_moments' index mixing for zero-variance cases). Test `test_simulated_moments_with_measurement_errors` (Octave 8.4 numbers, orders 1 and 2). |
| kalman_initial_state/fs2000_kalman_initial | wrong (refused earlier) | partial | A real bug: `filter_initial_state` entered the smoother but not the likelihood (`a = zeros`), so the posterior mode was computed with the wrong objective. `Estimation._minus_loglik` now starts the filter from `T*a` (set_Kalman_starting_values; refused for `lik_init=3`). Log posterior now equals Dynare's to 1e-12: 1205.989045381738 at Dynare's mode, -5410.802 at pydyn's old mode (Octave, mode_compute=0). The remaining difference is the end-point rule (mode differs 1.1e-4, same log density to 5e-5): partial. Test `test_filter_initial_state_enters_the_likelihood`. |
| deterministic_simulations/Solow_no_varexo | refused | match | homotopy scenario multiplied `None` (exogenous steady state of a model without varexo). `perfect_foresight.py`. Test added. |
| estimation/fs2000_initialize_from_calib | refused | partial | `estimated_params_init` listed `corr e_m, e_a` for an estimated `corr e_a, e_m`; a correlation is symmetric. Test added. |
| deterministic_simulations/homotopy, homotopy_histval, ecb/backward-models/irf/solow_1 | refused | match | `plot(dseries)`: see "mlgfx.py" below. |

## mlgfx.py (coordinator: reconcile with the graphics agent)

I changed `pydyn/mlgfx.py` once, before the change of scope, and kept it to one commit (`6b8914c`): in `_series` the argument
list is mapped so that a dseries argument is replaced by its `nobs x vobs` data matrix (one line per series, as dseries `plot`).
Three lines plus one test in `tests/test_mlgfx.py`. Drop it if the graphics agent covers dseries.

## Classified with evidence (accept_known.json), verdict stays `wrong`

* **kalman_filter_smoother/compare_results_simulation/fs2000_ML and fs2000_ML_loglinear**: the log likelihood at pydyn's end point is
  *lower* (1193.59 vs 1203.84; 1192.77 vs 1204.12), so the old entries (pure rounding argument) were not enough. Direct evidence from
  Dynare 7.2/Octave 8.4 on the same files, changing only the starting value of `alp` (0.356): ML: 0.3559999 -> 1203.9966, 0.35600000001
  -> 1204.0716, 0.356000001 -> 1203.9875, **0.3560001 -> 1193.4434** (rho -0.40, psi 0.9999947: pydyn's basin). Loglinear: 0.355 ->
  1203.7211, 0.3559999 -> 1204.3524, 0.3560001 -> 1203.9963, 0.3561 -> 1203.8466, 0.3565 -> 1204.2898, **0.357 -> 1193.5637**
  (rho -0.401, same basin). The likelihood is degenerate (psi -> 1, steady state of P, c, W, k explodes), newrat's line searches
  visit points with f of 1e18, and Dynare's own end point jumps between 1204 and 1193.5 for a start 1e-3 away. Not a pydyn bug as far
  as can be shown; entries rewritten with these numbers.
* **optimal_policy/OSR/osr_example, osr_example_param_bounds, osr_obj_corr_algo_3, _8, _9**: the OSR loss is identical in both
  programs (pydyn's `osr_objective` at Dynare's stored `optim_params` reproduces Dynare's `objective_function` to 1e-15, e.g.
  osr_example 0.4267093830810046 vs 0.4267093830810047) and pydyn's end point has the lower loss in all five: osr_example 0.4266626292
  vs 0.4267093831 (coefficients differ up to 0.26, flat valley), param_bounds 0.44219873785 vs 0.44219873796, algo_3/8/9 lower by
  8e-12, 2e-12, 9e-12 from a start where the loss is flat to 1e-11. **Caveat**: for opt_algo 1/3/8/9 pydyn uses scipy stand-ins, not
  ports of fmincon, fminunc, Dynare's simplex and cmaes.m (a warning says so). Porting them (simplex_optimization_routine.m 587
  lines, cmaes.m, Octave's fminunc) is the way to remove these entries; I did not do it. opt_algo=1 (osr_obj_corr_algo_1) already matches.
* **optimal_policy/OSR/OSR_planner_objective**: the OSR result is identical (alpha = 200 at its bound, objective 51.15717879864776
  on both sides); only the order-2 Monte Carlo `oo_.irfs` of the final `stoch_simul` differ (4e-5 relative). They are drawn from the
  Octave stream that Dynare's cmaes has already advanced; pydyn's stand-in does not consume it. Evidence that the IRF machinery itself
  agrees: same file with `osr(opt_algo=4, optim=('MaxIter',0))` (no draws in the optimiser): R_ann_epsilon(1) -0.00718231794792499
  in Octave vs -0.007182317947924975 in pydyn, and equally at (10), pi_ann(5). Needs the cmaes port to turn into a match.

## Not done / open

* **decision_rules/first_order/walsh** (updated): the clock refusal is lifted (`toc` output is a display-only value: displayed, compared, or
  steering display-only branches; any numeric use refuses). The file now stops at `stoch_simul(dr=cycle_reduction, dr_cycle_reduction_tol=...)`:
  pydyn solves with QZ, and the last case (tol = 200) makes Dynare's stored solution differ from QZ, so it stays refused until
  cycle_reduction.m is ported. Earlier note: package function call in `steady_state_model` (`matlab.namespace.y_k(...)`) is now supported
  (`model.package_names`, `steady._pkg`; test added), but the file then reaches `tic/toc` and prints/compares timings (`if e1<e2`),
  refused by the clock policy. Not comparable by design.
* **kalman_initial_state/fs2000_kalman_initial_2_lag**: `filter_initial_state` on a lagged variable (m(-1), m(0) of a `m(-2)` model) still
  refused; needs Dynare's mapping of lagged initial values onto the auxiliary state variables.
* **estimation/fs2000_estimated_params_remove**: needs `estimated_params_remove`, a second `estimated_params` block (append) and the
  `estim_params_` struct the .mod inspects; not started.
* Items 5-10: see the classification above (not fixed by porting the optimisers).
* Because `accept_known` leaves the verdict `wrong`, the ACCEPTANCE.md "wrong" counts will not drop for the classified files.

## Second round (work_wr2)

* **estimation/fs2000_estimated_params_remove**: refused -> partial. `estimated_params` blocks are concatenated (repeat is an error,
  `overwrite` honoured from the macro-expanded text because the preprocessor JSON lacks it), `estimated_params_remove` and
  `estim_params_` are implemented. Remaining difference: optimiser end point (mode differs 2.3e-4).
* **kalman_filter_smoother/fs2000_smoother_only, _ns**: refused -> match (estimation without estimated_params block; diffuse_filter sets
  steadystate.nocheck as Dynare's preprocessor does).
* **kalman_filter_smoother/algo2, algo4, algoH2**: refused -> wrong; they read the mode file of algo1/3/H1, so the optimiser end point
  difference (5e-5) propagates. Classified in accept_known. kalman_algo=4 with correlated measurement errors now re-derives Pinf/Pstar on the augmented system.
* **kalman_initial_state/fs2000_kalman_initial_2_lag**: refused -> partial (`filter_initial_state` on a lagged variable maps onto AUX_ENDO_LAG).
* **kalman_initial_state/fs2000_(ns_)smoother_only_initial_state**: refused -> wrong, entirely the corrected period-0 bug (match with
  replicate_dynare_bugs=True).
* **kalman/likelihood_from_dynare/fs2000(ns)_(un)corr_ME(_missing)**: refused -> wrong (7 files) / partial (fs2000_uncorr_ME_missing:
  FilteredVariablesShockDecomposition not produced). ML end points on a flat likelihood; evidence in accept_known (Dynare under Octave with
  perturbed start moves alp 0.093 -> 0.0968/0.0330/0.0351). Likelihood at Dynare's mode reproduced to 1e-12.
* **estimation/heteroskedastic_shocks/fs2000_het**: still refused (univariate smoother with heteroskedastic_filter not implemented).
* **analytic_derivatives/fs2000_analytic_derivation(_diag_H)**: past the mode file and optim-package branch; refuse at mode_compute=101 (optimiser).
* **kalman/lyapunov/fs2000_lyap**: refuses at `lyapunov_fp`; **moments/fs2000_post_moments**: needs the posterior_draws file pydyn does not write.

## Other changes

* `tools/accept_known.json`: rewritten notes of fs2000_ML(_loglinear); new entries for the six OSR files above.
* Tests added in `tests/test_korder.py`, `tests/test_mlgfx.py`, `tests/test_accfix.py`.
