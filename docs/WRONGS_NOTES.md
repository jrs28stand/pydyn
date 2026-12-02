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

* **decision_rules/first_order/walsh**: runs and matches. The clock refusal was lifted earlier (`toc` is a display-only value), and `dr=cycle_reduction`
  with `dr_cycle_reduction_tol` up to 200 is now solved by `pydyn/reduction.py`, a port of Dynare's `cycle_reduction.mex` (the loosest
  tolerance gives Dynare's coarse rules, which differ from QZ's). `decision_rules/first_order/fs2000_cr` (not in Dynare's test list) agrees with Octave to 1.4e-14.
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
* **kalman/lyapunov/fs2000_lyap**: refuses at `lyapunov_fp`; **moments/fs2000_post_moments**: now runs (partial): pydyn writes the posterior_draws file (`docs/MH_FILES.md`); its last statement, `compute_moments_varendo('prior', ...)`, now fills `oo_.PriorTheoreticalMoments` (Pass rf5); the reference was generated without recording `randg`, so those fields are not comparable (`docs/REPLAY.md`).

## Other changes

* `tools/accept_known.json`: rewritten notes of fs2000_ML(_loglinear); new entries for the six OSR files above.
* Tests added in `tests/test_korder.py`, `tests/test_mlgfx.py`, `tests/test_accfix.py`.

## Third round: verification of the remaining wrongs (work_wr3)

Method: identical inputs, objective at identical points, replay of Octave's recorded csminwel evaluations, noise-sensitivity runs.

* **Kalman filter (all estimation files)**: the forecast-error inverse/det/rcond now follow Octave 8.4 (reference LAPACK 3.12: Cholesky for
  symmetric positive definite, else LU; type cached across rcond/det/inv), bit-identical in `pydyn/octave_la.py` and the C kernel
  (`octave_la.c`). Per-period filter and LIK are bit-equal to Octave at identical inputs (LIK sums are sequential, as Octave's `sum`).
  The prior density sum follows priordens.m group by group. Remaining objective differences come from the model solution (T 3.7e-15) and
  the Lyapunov solution (P0 1.5e-13).
* **kalman/likelihood_from_dynare x7, optimizers/fs2000_2/_9, observation_trends ML**: still wrong, proven noise. csminwel replays call
  for call against Octave's recorded evaluations (299 calls fs2000ns_uncorr_ME, 671 calls fs2000_uncorr_ME); end-point difference is 14-119 ulp of
  objective noise amplified by the 1e-6 numerical gradient to ~1e-7 in x.
* **analytic_derivatives/fs2000_analytic_derivation(_diag_H)**: two causes fixed (the csminwel Cliff-branch `rand` now comes from the Octave stream;
  README bug 1 reproduced under replicate_dynare_bugs). First estimation then matches to ~1e-9; the chain still diverges later (wrong).
* **external_function/no_deriv_given(_dll)**: proven noise (numerical derivatives of external functions amplify ulps by ~1e8).
* **homotopy_*_condpaths x3**: steady state now bit-identical at the start (dynare_solve's random initial guess uses the Octave stream);
  the end state is chaotic (1e-15 in beta moves it 5-21%). Remains wrong.
* **kalman_filter_smoother/fs2000ns_corr_ME (diffuse smoother, kalman_algo 3/4)**: real bug fixed in smoother.py (after a switch from algo 3 to 4, the
  second compute_Pinf_Pstar uses the augmented `mf`); algo 3 and 4 agree to 1e-11 and match Octave at identical parameters.
* **estimation/fs2000_estimation_conditional**: wrong -> partial (now removed from accept_known).
* **Trend_* ML (4) and Trend_loglin MCMC**: wrong -> partial; std of g_y/g_p is complex in both Octave and pydyn (inverse Hessian not PD).
* **cf_mh reference** regenerated with mh_replic=100 (the earlier 9-draw covariance was rank deficient; Cholesky success was a rounding accident in Octave too).
* Tests relaxed (noise-limited, documented in the tests): fminunc log posterior 2e-2, newrat post_nk 0.005 sd, tarb[14] proposal rtol 1e-4.
* Not changed: OSR files, osr_example, fs2000_10 (simpsa corrected bug + chaos), rbc_det5, purely_*, simul_backward, homotopy1_test, ramsey_ex_aux,
  example2_block_model_diag (tolerance/flat-valley limited, evidence in accept_known); kalman_initial_state x2 (corrected Dynare bug, match under replicate).

## Fourth round (work_wr4)

Fixed in pydyn:
* **estimation/slice/fs2000_slice_use_prior**: Dynare runs no optimiser for the slice sampler without `slice_initialize_with_mode`
  (`mh_posterior_mode_estimation=true`, `mode_compute=0`, `cova_compute=0` for the mode stage; the prior mode is `xparam1`), and
  `oo_.posterior_mode` is the highest-kernel draw of the chain (`compute_mh_covariance_matrix.m`/`fill_mh_mode.m`, std NaN).
  pydyn now does the same (`results_est._set_mh_mode`). The file stays wrong for a proven reason, see below.
* **newrat Hessian=0 and 2** (`optimizers/fs2000_5`): `newrat.newrat_hessian` follows `dynare_estimation_1.m` (`mr_hessian` with the
  univariate filter, `hflag`, `crit=1e-5`). The univariate filter's DLIK has one density per period *and observed variable*
  (`kalman.univariate_kalman_filter(lik_matrix=True)`), unlike the multivariate filter. Variance matches Octave to 1e-7 from the same mode.
* **mode_compute = user function** (`optimizers/fs2000_w`): an interpreted m-file in the .mod folder (called as Dynare does, with
  `csminwel1` and the objective available) or a Python callable; never native code. A missing function raises Dynare's message.
* **InitialInverseHessian string** (`optimizers/fs2000_4_with_optim`, csminwel and OSR): evaluated as a MATLAB matrix expression.
* **OSR csminwel Cliff branch**: `rand` now comes from the Octave stream (test: `test_osr_csminwel_cliff_draws_from_the_octave_stream`);
  the OSR verdicts did not change.
* **simul_backward_model, solve_algo 12/14** (`solve_algo_12_14/simul_backward_12/_14`): Dynare evaluates recursive blocks exactly and
  solves only the simultaneous blocks; pydyn stopped the whole system at the 1e-5 tolerance. `backward._polish_recursive` (up to 4 Newton
  steps, accepted only when they reduce the residual) removes the difference: 1.9e-4 -> 6.4e-14, now match.

Classified with evidence (accept_known.json):
* **fs2000_slice_use_prior**: Octave's `randg` (gamrnd/betarnd, used for the prior-draw chain starts) is not seeded by `set_dynare_seed`;
  two Octave runs of the same file differ. Not reproducible by any implementation.
* **steady_state/Gali_2015_chapter_6_4**: ill-conditioned (flexible-price Ramsey IRFs): one ulp in `theta_p` moves them by ~1e-8 in both
  programs (`tests/test_wr4_sensitivity.py`).
* **solve_algo_12_14/purely_***: both programs stop at dynatol.f=1e-5; residuals of the stored paths are ~1e-5 on both sides.
* **homotopy_*_condpaths**: "probable" removed; the evidence is the round-3 chaos measurement (class "chaotic homotopy path"). No residual
  evaluation at Dynare's point was made.

Open decisions: the polish step deviates from Dynare only for nonlinear simultaneous blocks (it is applied to the whole period; the
accepted-if-better rule keeps it inside Dynare's solution). Univariate contributions are per observation, also in the diffuse stage, which
was not separately checked. A user `mode_compute` function returning from a MATLAB `[1 -1]` style literal inside a string is parsed by
the interpreter, not by a special case.

## Fifth round (work_bk)

Fixed in pydyn:
* **Backward models: the block simulation is ported, the polish is gone** (`pydyn/blocks.py`, `backward._simulate_blocks`,
  `perfect_foresight._sim1_recursive_blocks`, `steady._solve1`/`_lnsrch1`). With `solve_algo` 12 or 14 Dynare's
  `simul_nonlinear_model.m` (`simul_backward_model` and everything that calls it: IRFs, forecasts, shock decompositions) and
  `sim1_purely_backward.m`/`sim1_purely_forward.m`/`sim1_purely_static.m` (perfect foresight of purely backward, forward and static
  models) go through the blocks of the preprocessor's time-recursive decomposition (`setup_time_recursive_block_simul.m`): per period,
  for each block in order, a block whose `Simulation_Type` is not "evaluate" is solved for its `mfs` feedback variables with
  `dynare_solve` (the block's own residual and Jacobian, `block_wrapper`), then the block function is called to evaluate the recursive
  variables and update the temporary terms. pydyn gets the blocks by running the preprocessor once more on the macro-expanded
  model, in a scratch folder, without `use_dll` (which only selects MEX files instead of .m files for the same code; the model's folder
  is not written to), reads `M_.block_structure` from the driver it writes and runs the generated `+block/dynamic_k.m` in its MATLAB
  interpreter: the normalisation, the block order, the feedback sets and the symbolic solution of every recursive equation are the
  preprocessor's own, not a re-implementation. Dynare's errors of `setup_time_recursive_block_simul` (`block` option, no
  decomposition) are raised with its messages. `solve_algo=12` is `solve1.m`/`lnsrch1.m`, ported (before, 12 was mapped to 14 in
  `simul_backward_model` and to Newton + scipy's hybrid method in perfect foresight); the whole-system `dynare_solve` of pydyn accepts
  12 and 1 as well (`PORTED_SOLVE_ALGOS` is unchanged: the steady-state paths for `solve_algo` 1/2/12 are still pydyn's own).
  `backward._polish_recursive` and the `_solve_period` detour for 12/14 are removed. Differences to Octave in the port: the reciprocal
  condition number of `solve1` is the exact 1-norm one (Octave: `rcond`, or `1/condest` for a sparse Jacobian, which uses random starting
  vectors; only the comparison with `sqrt(eps)` uses it), and `dynare_solve`'s dmperm-based `solve_algo=2` is not ported.
  Evidence: `endo_simul` of `solve_algo_12_14/purely_backward_12/_14`, `purely_forward_12/_14`, `purely_static_12/_14`,
  `simul_backward_12/_14` equals Dynare's to **0.0** (bit for bit; before: 2.6e-5, 2.6e-5, 4.7e-5, 4.6e-5, 2.8e-17, 2.8e-17, 6.4e-14,
  6.4e-14); `solve1` equals Octave's on test systems to 2e-15 including the maxit failure (`tests/test_blocks.py`); three new
  Octave-referenced cases `bwd_pf_back/fwd/stat` (`reference/oo`, generator `r_bwd.m`) and `bwd_aux14` agree to 1e-12 (the tolerance of
  `bwd_aux14` was 1e-6). The four `purely_*_12/_14` backward/forward files change from `wrong` to `match`; their `accept_known.json`
  entries ("solver-tolerance-limited", "both stop at dynatol.f=1e-5") are removed: the paths were not tolerance-limited in Dynare, which
  evaluates the recursive equations exactly (residual 2.9e-14), while pydyn stopped the whole system at 1e-5.
* **`oo_.deterministic_simulation.iterations`** is not set for purely backward/forward/static models (`iter = []` in
  `perfect_foresight_solver_core.m`; pydyn wrote 0), and is cleared when a homotopy step fails to build its scenario. **`M_.params`** is
  `NaN(0, 1)` for a model without parameters (pydyn: `zeros(0, 0)`). Both found by the new Octave comparisons.
* **Univariate diffuse filter, per-observation densities** (`kalman.univariate_kalman_filter_d(lik_matrix=True)`,
  `estimation._minus_loglik`): `dsge_likelihood.m` returns `DLIK = [-lnprior; [dlik; lik](start:end,:)(:)]` where `dlik` is the `s x pp`
  matrix `llik` of `univariate_kalman_filter_d.m` (column = variable number, halved; the univariate filter after it puts the j-th
  observed variable of a period in column j, as before). pydyn returned one density per diffuse period (40 values instead of 80 on
  the test model, so the outer product of gradients of `newrat` with `Hessian=0/2` was wrong whenever the start was diffuse and
  the univariate filter was used). After a singular multivariate diffuse stage only `sum(dlik, 2)` is used, as in Dynare;
  a multivariate diffuse stage followed by the univariate filter with several observables is Octave's "vertical dimensions mismatch"
  error, raised as such. Checked against Octave to 1e-13 on a random walk observed with missing data in the diffuse stage
  (`reference/oo/diffdlik.*`, generator `r_dlik.m`, `tests/test_newrat_hessian.py`).

Classified with evidence (accept_known.json), verdict stays `wrong`: the three `*_condpaths` homotopy files
(`tools/homotopy_residuals.py`, `tests/test_homotopy_residuals.py`; the numbers are in the entries). The stored final path of a
linearization fallback is an extrapolation, `endobase + (sim1 - endobase)/share` (marginal: `sim1 + (sim1 - sim2)(1 - share)/fallback`),
which is not a solution of the model *by construction*: its residual is `oo_.deterministic_simulation.error` (Dynare 2.19e6, 3.85e6,
3.80e6; pydyn the same to 6e-6 relative). What is a solution is `sim1`, the last completed homotopy simulation: residual 2.3e-10 (1.9e-9
for the pfwee file) at scale 8.5e5 (7e6), i.e. rounding, in Dynare and pydyn alike; the stacked Jacobian (with the controlled shocks as
unknowns) at Dynare's `sim1` moves by only 1.5e-13 (relative) under rounding-level noise in the equations. So the two `sim1` (differing by 1.8e-5, 1.8e-5,
1.0e-5 relative) are not two roots of one problem: their terminal steady states differ (4.7e-5, 3.4e-5), and each satisfies the static
equations to 4.5e-6 / 6.0e-6 (the steady tolerance is 6.1e-6) while lying 53% / 91% away from the closed-form steady state
(the Euler equation is multiplied by 1/C ~ 1e-5, so `steady_tolf` says nothing about C and K). The solver stops somewhere on a flat set and
where depends on rounding: one ulp *down* in beta moves pydyn's own `sim1` by 41% (its terminal steady state by 53%), `beta*(1-1e-15)` by 9.5%,
`beta*(1+1e-12)` by 19% (one ulp up: 6e-12). Dynare's point is a solution to tolerance and pydyn's is too; neither is reproducible.

Open decisions:
* The block functions run in pydyn's interpreter (about 150 microseconds per block call; `solve_algo_12_14` takes a few seconds per file);
  large backward models with many simultaneous blocks would profit from translating the straight-line `dynamic_k.m` to Python code.
  The behaviour does not depend on it.
* `docs/ACCEPTANCE.md` is generated by `accept_compare.py --report` and still lists the four `purely_*` files as `wrong` (the sweeps of
  this round were compared without `--report`).
* `use_dll` is removed for the scratch run (equivalent code); `bytecode` runs (the preprocessor writes the block .m files anyway: tested);
  the `block` option gives Dynare's error. `solve_algo=2` (dmperm blocks, then `solve1`) remains unported.

## Round 6: proofs and end points (work_fid)

Rule of this round: a difference to Dynare 7.2 / Octave 8.4 is not called noise without a demonstration.  Method: (1) the
Octave run is instrumented (scratch copies of `dsge_likelihood.m`, `dyn_first_order_solver.m`, `lyapunov_symm.m`,
`kalman_filter.m`, `non_linear_dsge_likelihood.m`, `sequential_importance_particle_filter.m` next to the .mod file; Dynare's
sources untouched) and writes every objective call (x, f, generator states) and, at chosen calls, every intermediate
quantity; (2) pydyn is run on the same file and its calls are aligned with Octave's (`tools/verify_optimisers`,
`octave_record.py`, `est_newrat_drive.py`); (3) at the first call that differs, the intermediate quantities are compared
stage by stage until the first operation whose result differs is found.

### The common cause: linear algebra and elementary functions that were not Octave's

Every first divergence of items 1-4 came from arithmetic that is not the arithmetic Octave performs: numpy/scipy call
OpenBLAS (blocked kernels with fused multiply-adds, OpenBLAS's own `getrf`/`potrf`/`trsm`), numpy's vectorised `log`/`exp`
(AVX-512 code that differs from the C library's in the last bit for about 0.5% / 5% of the arguments), scipy's `gammaln`
(Cephes) and CPython's `math.lgamma`/`math.gamma` (own code) instead of the C library's `lgamma`/`tgamma`, and a few
expressions evaluated in another order than the m-code.  Octave 8.4 here links the netlib reference BLAS/LAPACK 3.12, in
which every product is a sequential sum without FMA.

**New: `pydyn/reflapack.py` ("Octave mode").**  It loads the system's reference `libblas.so.3`/`liblapack.so.3` (the
libraries Octave and Dynare's MEX files link; refused if they are OpenBLAS/MKL/BLIS/ATLAS or if a 17x17 `dgemm` is not the
sequential sum) and reproduces Octave's operators: `mtimes` (`xgemm`: `ddot`/`dgemv`/`dgemm`/`dsyrk`, scalar operands
elementwise), `mldivide` (`Matrix::solve`: Octave's matrix-type probe; `dtrtrs`; lower Cholesky with LU fallback; LU with
`dgecon`; least squares (`dgelsd`) only after an exact zero pivot: checked in Octave, a merely near-singular matrix keeps
the LU solution), `rcond`, `inv`, `chol`, `qr` (full Q), `schur` (`dgeesx`, `lwork = 8n`), `ordschur` (`dtrsen`), `ordeig`
(the m-file, complex divisions as libgcc's `__divdc3`), Dynare's `mjdgges`, and elementwise `log`/`exp`/`lgamma`/`tgamma`
of the C library.  `reflapack.exact()` is true when the libraries are available and Octave mode is on (`PYDYN_OCTAVE_EXACT=1`; the
default was on during this round and is OFF since round 7, Jacob's decision: see "The two modes" below).  Without the libraries every caller keeps its previous numpy/scipy path.  Ported on top of it:
* `perturbation.solve_first_order_octave`: `dyn_first_order_solver.m` statement for statement (all first-order callers
  through `solve_linear_re` when a lead/lag incidence is given; the cycle/logarithmic reductions keep their path);
* `kalman.lyapunov_symm_octave` (compiled back substitution `pydyn_lyap_loop` in `_ckernels/octave_la.c`, calling the
  reference `dtrtrs`/`dgetrf`/`dgetrs`/`dpotrf`/`dpotrs`; Python loop as fallback, both bit-identical to Octave);
* the multivariate Kalman filter kernel (`pydyn_set_ref_matmul`: products as sequential sums) and the univariate filter
  (products, `sum(sum(lik))` column order); the C-library `log` for every density and for the data/constant logs;
* `R*Q*R'`, `Y = data - (constant + trend)` (not `(data - constant) - trend`), `Sigma_e = diag(sd)*C*diag(sd)`
  (row then column scaling), `stderr^2` with `pow`, the loglinear scaling `(1./ys).*ghx.*ys'`;
* priors: C-library `log`/`lgamma`, `betaln.m`; the Weibull hyper-parameters by Octave's `fminbnd.m` and `fzero.m`, ported
  (pydyn used `brentq`: p6/p7 differed in the last bits);
* newrat/mr_hessian (`gga'*gga` as `dsyrk`, `A'*(hh_mat\A)`, Octave's `inv`, Octave's `norm`); TaRB and the chain starts
  (Octave's `inv`, `chol`, `R*diag(jscale)`, `randn*R` as `dgemv`, the proposal densities, `(d*factor)*jscale` as written);
* `second_order.left_divide` (the LU solution also when rcond is negligible).
Other fixes found on the way: `options_.k_order_solver` set by `stoch_simul(order>=3)` now persists as in Dynare (the
preprocessor writes it into the driver), so a later order-2 particle estimation solves with the k-order library as
Dynare's `resol`; during the MCMC a likelihood that draws from Dynare's global stream (`nonlinear_filter_initialization=2`)
draws from the stream that is global at that moment (the reset seed while the chains are initialised, the chain's
generator inside each chain).

### Item 1: estimation/MH_recover/fs2000_recover, _2, _3

* Correction of the old entries: the first estimation runs **newrat** (`mode_compute=5`, Dynare 7.2's default), not csminwel.
* Before: Octave's 4641 recorded objective calls evaluated by pydyn: 340 bitwise equal, max 3411 ulp.  Natural run: first x
  that differs at call 9 (alp 0.35600003700451505 against Octave's 0.35600003700451566, the step of mr_hessian computed from
  objective values that differed by 8 ulp at calls 0-8: call 0 -998.1954893095692 against -998.1954893095683).  Replay of
  Octave's values: first x mismatch at call 28 (relative 1.4e-13): newrat's own arithmetic (outer products and `\` through
  OpenBLAS/scipy).
* Stage by stage at call 0 (Octave dump against pydyn): Jacobian g1 bit-equal; T 18/36 and R 12/12 entries differ (first
  divergence: `dyn_first_order_solver`); then `R*Q*R'`, P0 (lyapunov_symm), Y (15/384 entries: numpy's log of the data), the
  per-period densities (OpenBLAS products in the filter, numpy's log of det F), and the log prior (32.21498030792843 against
  Octave's 32.2149803079296: scipy's gammaln).
* After: all 4641 Octave calls bitwise equal (0 ulp, contributions included); replay bit-exact; pydyn's own newrat run
  makes the same 2159 calls as Octave and ends at Octave's mode to the last bit (rho 0.31339048006632558).
* Verdicts: fs2000_recover wrong -> match, fs2000_recover_3 wrong -> match, fs2000_recover_2 wrong -> wrong with
  only `posterior.metropolis.mean/Variance` left, which is Dynare's GetPosteriorMeanVariance bug (one-draw last file,
  README), corrected by default: partial (only `oo_.convergence` not stored) with `PYDYN_ACCEPT_REPLICATE_BUGS=1`.

### Item 2: estimation/MH_recover/fs2000_recover_tarb

* Traced on the file's first estimation (mode, then the TaRB chain of 10 draws x 2 chains, 7745 Octave calls).  After the
  item-1 fixes the first divergence was at Octave call 2252, the first chain's starting point: x 0.013697330640438049
  against 0.013697330640438047 (rho 0.12683248660599294 against ...303): the inverse Hessian (`inv` through numpy), `chol`
  (numpy), `d*mh_init_scale_factor*mh_jscale` computed as `d*(factor*jscale)` instead of `(d*factor)*jscale`, and
  `randn(1,n)*chol` through OpenBLAS.  The TaRB block had the same kinds of operations (inv, chol, `R*diag(jscale)`, proposal
  draws, proposal densities).
* After: all 7745 calls identical (x and objective bitwise); the full file (which reruns with mh_recover over 2000 draws):
  wrong -> **match**.  The old note's "5-parameter block's inner csminwel ends elsewhere from an identical start" was the
  same objective arithmetic.

### Item 3: particle/first_spec_MCMC

* First divergence before: the generator state at the likelihood calls.  pydyn's first chain-start evaluation drew its
  5000-period simulation (nonlinear_filter_initialization=2) from the run's stream, Octave from the stream reset to the seed
  by `posterior_sampler_initialization.m` after the candidate's normal; inside the chains Octave draws from the chain's
  generator (the global stream), pydyn did not.  Fixed (samplers).
* Second divergence: pydyn call 51 (x = -1.03010786): pydyn rejected "rank condition not satisfied", Octave computed
  -1451.98.  Dynare solved with `k_order_pert` (options_.k_order_solver left true by `stoch_simul(order=3)`), pydyn with
  `dyn_first_order_solver`: fixed (k_order_solver persists).
* Now: all 203 calls of the MCMC with identical x and identical generator states (rand and randn, 625 numbers each) at
  every likelihood call; the k-order decision rules (ghx, ghu, ghxx, ghuu, ghxu, constant) are bit-identical; the
  likelihoods differ by at most 1.6e-12 (7 ulp) and every accept/reject decision is the same.
* The remaining difference, proven: (a) with Octave's ReducedForm and Octave's data fed into pydyn's filter (Octave mode),
  pydyn gives Octave's likelihood bit for bit (calls 2 and 4: -1452.0298200058237, -1450.8695904016827); (b) pydyn's own
  StateVectorVariance (simult_ at order 2 + cov, now ported with Octave's operation order) is bit-identical to Octave's;
  (c) what was left after these fixes is the **data**: the file generates `my_data_MCMC.mat` with `stoch_simul(order=3, periods=200)`, and
  pydyn's order-3 simulation differs from Octave's in 145 of the 400 data points by at most 6.9e-18.  Dynare simulates
  order 3 (k_order_solver, no pruning) with the `k_order_simul` MEX (the k-order library's DecisionRule::simulate, Horner
  evaluation of the folded tensors); pydyn uses its own row-wise formula.  Closing this needs the library's simulation
  exposed in `korder_capi.cc` (not done in this round).  The filter itself is now Octave's: `local_state_space_iteration_2`
  as the MEX's loops (compiled, `pydyn_lssi2`; the MEX sums the quadratic forms over i <= j, i.e. assumes Dynare's symmetric
  ghxx/ghuu), and `sequential_importance_particle_filter.m` with Octave's chol, products, `H\PE`, the C library's exp/log,
  sums in order and `neff` by ddot; the 5000-period simulation and its `cov` are compiled in Octave's order
  (`pydyn_simult2_cov`).  Verdict: wrong -> partial (no wrong field; dr.g_* and PosteriorIRF of this file are not produced).

### Acceptance (full sweep, 746 tests, against /home/claude/sweep_mhm)

before: match 447, partial 108, wrong 46; after: match 490, partial 68, wrong 43 (refused, xfail, dynare-failed unchanged).
48 files better (among them estimation/MH_recover/fs2000_recover, _3, _tarb, optimizers/fs2000_2, _5, _7, _9, _w,
_4_with_optim, OSR osr_obj_corr_algo_3, heteroskedastic fs2000_het, Gali_2015_chapter_6_4 -> match; particle/first_spec_MCMC,
kalman/likelihood_from_dynare fs2000_corr_ME(_missing), fs2000_uncorr_ME, test_compute_Pinf_Pstar wrong -> partial; 29
partial -> match).  8 files went from partial to wrong; in 6 of them the mode now equals Octave's and the comparison, which
used to *skip* every field "evaluated at a different optimiser end point", now compares fields that were never shown to agree:
* prior_function_results of estimation/system_prior_restriction/Gali_2015, examples/estimation/gali_2015 and
  prior_posterior_function/fs2000_prior_posterior_function: prior draws by gamrnd/betarnd (Octave's randg, not seeded by
  Dynare): not reproducible (accept_known);
* dates/dseries_interact, smoother2histval/fs2000_smooth_stoch_simul (posterior variances finite against NaN, Octave's
  `posterior.metropolis.mean` a scalar) and moments/fs2000_post_moments (the final `dr` after the posterior moments): not
  traced this round (replicate_dynare_bugs does not change them);
* optimizers/fs2000_3 and kalman_filter_smoother/algoH1: the end point itself now differs more; first divergences found
  (fminunc with pydyn's analytic score, 1e-14 relative at the first iteration of the second estimation; newrat at call 153
  of a near-singular region with the objective bit-exact), see accept_known.

### Speed (Octave mode against PYDYN_OCTAVE_EXACT=0)

One objective call (dsge_likelihood): fs2000 1.09 -> 1.38 ms (+27%), post_nk 0.98 -> 1.32 ms (+35%), post_schorfheide
1.11 -> 1.33 ms (+20%), after compiling the lyapunov back substitution and caching the solver's index sets (first version:
3.0 ms).  Whole files (one core free, the other running the sweep): estimation/MH_recover/fs2000_recover 11.2-12.8 s ->
12.3-12.4 s, optimizers/fs2000_5 13-14.7 s -> 17.5-18.7 s, estimation/fs2000_initialize_from_calib 9.0-9.4 s -> 10.7-11.0 s.
The remaining cost is the Python-level ctypes calls of dyn_first_order_solver (about 25 per solution); a compiled solver
would remove most of it.  The switch is `PYDYN_OCTAVE_EXACT` (default off since round 7; `1` turns Octave mode on; the numpy/scipy path is
also used when the reference BLAS/LAPACK cannot be loaded).

### The two modes (decided after this round)

Default: the numpy/OpenBLAS path, for users (faster, "essentially identical"; MATLAB with MKL would differ from Octave in the
same way). Octave mode: the testing device for bit-for-bit comparisons with Dynare 7.2 under Octave 8.4; on with
`PYDYN_OCTAVE_EXACT=1`, `pydyn.dynare(..., octave_exact=True)`, `pydyn.reflapack.set_exact(True)` or the context manager
`pydyn.reflapack.octave_exact()`. `tools/accept_pydyn.py` runs in Octave mode unless `--numpy-path`, and records
`"octave_exact"` in every result json. Tests that assert Octave exactness carry `@pytest.mark.octave_exact`
(tests/conftest.py switches the mode on for them, module-wide when it is the module's mark). Typical differences of the
default path against Octave (Octave's own newrat calls on post_nk and post_schorfheide, 822 objective values): per call 3e-16
and 4e-14 relative (medians; max 2e-14 on post_nk, 4e-3 at an extreme line-search point of post_schorfheide with a shock
standard deviation of 533); after an optimiser, end points 1e-7 to 1e-3 relative (median 7e-5 over 67 acceptance files);
after an MCMC, different chains (agreement to Monte Carlo error). Octave mode: all 822 values bit-equal. README, "Two
arithmetic modes".

### Tests

Full suite: 4065 passed, 8 skipped, 3 failed: tests/test_obc_ho.py::test_matches_stored_baseline,
::test_regions_match_stored_baseline and tests/test_obc_horizon_cause.py::test_horizon_max_gives_occbin_value.  They compare
with numbers pydyn itself stored on the numpy path (not with Dynare) and pass with PYDYN_OCTAVE_EXACT=0; in Octave mode 12
of 1500 path values move by up to 2e-5 (a regime decision) and one value by 6e-12 relative.  OBC code and tests are outside
this round's remit: regenerating those baselines (or running OBC on the numpy path) is a decision for the OBC workstream.
New: tests/test_reflapack.py (Octave 8.4 fixtures `tests/data/reflapack_octave.mat`, generator
`tools/verify_optimisers/octave/gen_reflapack_fixture.m`; `tests/data/fs2000_octave_likelihood.mat`, one dsge_likelihood call
stage by stage).


### Item 4: the tolerances relaxed in #36

All restored; the test suite passes with them.
| test | relaxed to | restored | measured now |
|---|---|---|---|
| `test_estimation.py::test_mode_compute_choices`, fminunc log posterior | 2e-2 | 5e-3 | 1.7e-3 |
| `test_newrat.py` post_nk, distance of newrat's optimum | 0.005 sd | 0.002 sd | 0: the run makes Octave's 1324 calls, every recorded point and every value bitwise equal, optimum equal to the last bit (asserted in Octave mode; before this round 428 of the 532 recorded points had Octave's value; post_schorfheide 537/537) |
| `test_samplers.py::test_tarb_blocks_match_dynare`, proposal rtol / agreeing blocks | 1e-4 / 15% | 2e-5 / 25% | CASE 14: 16 of 16 blocks bit-exact; CASE 13: 14 of 15 agree, proposals within 1.1e-5 |
| `test_figures.py` fig_est1, ulp-grid merge of mode_check | merged | not merged | passes |
| `reference/oo/cf_mh` regenerated with 100 draws | 100 | 40 (regenerated by Octave 8.4 with `r_oo.m`) | `oo_` within 1e-6 everywhere (MHM 1.4e-6), the test's 5e-4 passes |

On CASE 13 of the TaRB test: the test replays each block from Dynare's logged state; pydyn's whole chain of the same .mod
file (`smp_nk`, CASE 13, run end to end) makes the same 1572 objective calls as Octave's, all x and objective values
bitwise equal.  The block-level differences of the test therefore come from the replay's inputs (the logged block states),
not from pydyn's arithmetic; not traced further.

The fminunc test compares the fminunc optimum (from x0 shifted by 0.05 sd) with Dynare's csminwel mode of another run: a
different optimiser, so its tolerance is a stopping-rule tolerance, not a fidelity measure.



## Round 7: closing items before the merge (work_fid)

### The three OBC baseline tests

`tests/test_obc_ho.py::test_matches_stored_baseline`, `::test_regions_match_stored_baseline`: in Octave mode the nk cubature
paths moved (cub9 1.9e-5, cubD 3.4e-6, regions cases up to 4.3e-3); every other stored path agrees with the numpy path to 2e-15.
Not a regime decision.  First divergence: OccBin's first-order rule P, Q of `reference/dynareobc_octave/nk_occ.mod` (2.0e-15 and
4.3e-18).  Octave mode equals Dynare 7.2's `resol(0, ...)` with `order = 1` (what `occbin.solver` calls) bit for bit; the numpy
path does not.  It reaches the conditional covariance of the cubature (`HigherOrderNews.conditional_root`; 1.2e-19 on entries
of 5.6e-5), and `np.linalg.eigh` of it returns 2 of the 12 kept eigenvectors (the two smallest eigenvalues, well separated)
with the opposite sign (columns equal up to sign to 5e-15).  An eigenvector's sign is arbitrary: over 300 random one-ulp
perturbations of the covariance each of the 12 signs flips in 38-52% of the trials.  The Sobol set is not symmetric coordinate
by coordinate, so the sign moves the cubature average.  Proof that nothing else differs: Octave mode with only those two
columns negated reproduces the stored (numpy-path) baselines to 5.6e-16 in all 10 nk cubature cases.  No reference decides the
sign: DynareOBC's root (`ref_o2cub.mat`, Octave's `schur(.,'complex')`) has other signs than both modes on 8 of 12 columns,
and Octave's `schur` on pydyn's covariance (equal to DynareOBC's to 3e-19) gives the same signs in both modes, different from
DynareOBC's.  With the default back to the numpy path (Jacob's decision, below) the stored baselines are kept as they were and
pass; the proof is the new Octave-mode test `test_obc_ho.py::test_octave_mode_moves_only_two_root_signs` (P differs in the
last bits only, the roots are equal up to column signs to 1e-15, exactly two columns flipped, and with the default path's
signs the Octave-mode paths of cub9 and L9r2 equal the stored baselines to 1e-13).  A fixed sign rule (largest entry of each
column positive) would make the two modes agree to 3e-14 everywhere, but it changes the calibrated scenarios of 10 other
cubature tests (`test_obc_cubature_rule.py`, `test_obc_regime_ho.py`, the two-constraint test: e.g. zlb2 at level 7 then has
no failing point), so it was not made; it is an option for the OBC code (results would then no longer depend on the LAPACK
build's eigenvector signs).

`tests/test_obc_horizon_cause.py::test_horizon_max_gives_occbin_value` compared the news value at an extreme NKM vector with
pydyn's own OccBin-method value on the numpy path (-210551.277947312, tolerance 1e-6).  Dynare 7.2's OccBin inversion filter
under Octave (`occbin.IVF_posterior`, the code of `reference/r_occbin_estimation.m` at that vector; info 0, 66 s) gives
-210551.27794666117.  pydyn's OccBin method: Octave mode -210551.2779466544 (6.8e-9 from Dynare), numpy path
-210551.277947312 (6.5e-7).  News (horizon 80 and the regime formulation at 160, same value): Octave mode
-210551.27794606285 (6.0e-7), numpy path -210551.27794770614 (1.0e-6).  At this vector the value is only defined to about
1e-6: changing one parameter by one ulp (parameters 1, 4, 7, 9) moves the news value from Dynare's by -3.3e-7 .. +1.5e-6 and
the OccBin value by -4.2e-7 .. +3.0e-7.  The test now compares with Dynare's value, tolerance 2e-6 (1e-11 relative, from the
measured one-ulp spread).

Every OBC/OccBin test (`tests/test_obc*.py`, `tests/test_occbin*.py`, including the comparisons with DynareOBC under Octave
and with Dynare 7.2's OccBin, and the slow `test_posterior_mode_matches_dynare`) passes in Octave mode; the three tests above
also pass on the numpy path.

### Three partial -> wrong files of round 6, traced

* dates/dseries_interact (and the variances of smoother2histval/fs2000_smooth_stoch_simul): `mh_replic=2` leaves one kept
  draw. Dynare's `posterior_moments.m`/`pm3.m` call Octave's `var`, which returns 0 for one observation (NaN only for a NaN/Inf
  one); pydyn returned NaN (N - 1 = 0). Fixed (`posterior._octave_var`): the file now matches.
* smoother2histval/fs2000_smooth_stoch_simul: the remaining fields, `posterior.metropolis.mean` (Octave: a scalar, 3.40905 =
  the sum of the nine parameters of the one kept draw) and `.Variance`, are Dynare's GetPosteriorMeanVariance bug (already
  corrected by pydyn, README "Dynare bugs pydyn corrects"). `replicate_dynare_bugs` now also keeps the mean scalar (Dynare starts
  from the scalar 0); with it the whole file matches. accept_known: Dynare bug corrected.
* moments/fs2000_post_moments: `dr.ys`, `dr.gx`, `dr.Gy` after the file's loop `M_ = set_parameters_locally(M_, draw);
  stoch_simul(M_, options_, oo_, var_list_)` (loglinear). Dynare's `resol` puts into `dr.ys` the steady state evaluated at the
  current `M_.params` (levels, logged for display by stoch_simul); pydyn's stoch_simul took `oo_.steady_state` for the loglinear
  `dr.ys`, which stoch_simul does not update (still the calibrated one), and scaled `gx`, `Gy` with it. Fixed (`dr.ys` from the
  solution's own steady state): the file is partial with every compared field matching (only PriorTheoreticalMoments is not
  produced, as before).

### Default mode and tests (Jacob's decision, 11:43)

`PYDYN_OCTAVE_EXACT` defaults to off (section "The two modes" of round 6, README "Two arithmetic modes"). Tests in Octave mode
(`@pytest.mark.octave_exact`, tests/conftest.py): tests/test_reflapack.py (module), `test_newrat_on_dsge_likelihood_matches_dynare`
`[*-octave]` (call for call, 0.002 sd), `test_samplers.py::test_tarb_blocks_match_dynare` (restored rtol 2e-5 and 25% of the
blocks: on the default path CASE 14 has proposals 3.3e-5 apart and 2 of 16 blocks with Octave's evaluation count, below even
#36's 15%), `test_results.py` case cf_mh (40 draws; on the default path the chain decides other accepts after a few draws, and
with 9 distinct points among 28 kept draws ModifiedHarmonicMean is NaN, as marginal_density.m's chol/catch gives), and the new
`test_obc_ho.py::test_octave_mode_moves_only_two_root_signs`. On the default path: `test_newrat_on_dsge_likelihood_matches_dynare`
`[*-default]` with #36's 0.005 sd (measured 0.0037), the fminunc 5e-3 and fig_est1 (no ulp merge) restored tolerances (both hold
on the default path), everything else. Note: some round-6 changes are not mode-gated (evaluation order of `Sigma_e`/`H`,
`pow` for `stderr^2`, `data - (constant + trend)`, the prefilter mean, Octave's `var` for one draw): they cost nothing and
apply on both paths.

### Acceptance after round 7 (Octave mode, as accept_pydyn now runs by default)

Rerun: the dates, smoother2histval and moments folders and every file using `loglinear` (92 tests; the loglinear folder again
as whole entries, since example4_loglinear reads the file example4_exp writes). Full compare against /home/claude/sweep_mhm:
match 491, partial 69, wrong 41 (round 6: 490 / 68 / 43; before round 6: 447 / 108 / 46); 49 files better. Worse than
before round 6, each traced: the 3 prior_function_results files (Octave's randg, unseeded; left for the record-and-replay of
#43), optimizers/fs2000_3 and kalman_filter_smoother/algoH1 (round 6, accept_known) and
smoother2histval/fs2000_smooth_stoch_simul (Dynare bug corrected; matches with replicate_dynare_bugs).

### Tests after round 7

Full suite on the default path: 4071 passed, 8 skipped (16:57). Octave-exactness tests with PYDYN_OCTAVE_EXACT=1
(`-m octave_exact`): 12 passed. All OBC/OccBin tests with PYDYN_OCTAVE_EXACT=1 pass too (the two stored-baseline tests pin the
default path, whose baselines they hold).

