# Agent report: acceptance files marked wrong, and the Dynare-bug registry

Working copy: /home/claude/agent_misc (pydyn main 5e7e4f63, base commit 126ae84 of the throwaway repo). Octave-mode runs use
`PYDYN_OCTAVE_EXACT=1`, the preprocessor built at /home/claude/dl/src72/build-octave, Octave 8.4.

## Task 1: the 12 files that were "wrong"

| File | Before | After | Cause (evidence) | Change |
|---|---|---|---|---|
| estimation/hssmc/dsge_base_hssmc | wrong | partial (only the not-produced posterior.optimization row) | Four last-bit sources, found by comparing the 20623 likelihood calls with Octave's (now all bit-equal): (1) residuals evaluated from the generated m-files (their temporary terms fix the order of the products; the JSON residual text drops the parentheses, which decided the steady-state check at solve_tolf); (2) `Prior.density` (dprior arithmetic, not priordens.m) in the SMC tempered likelihood; (3) hssmc arithmetic (Octave `exp`, sequential `sum`, reference gemv/gemm, potrf); (4) posterior_moments mean and var (Octave `sum` is sequential, `mean = sum/n`, `var = sumsq(center)/(n-1)`) | `pydyn/resid_m.py` (new), `model.py` (`_resid_override`, cache tag), `priors.py`, `samplers.py`, `posterior.py` |
| estimation/particle/dsge_base_HSSMC | wrong | partial (same row) | same | same |
| external_function/no_deriv_given | wrong | match | pydyn's `trust_region`/`dogleg` used numpy/scipy arithmetic; the steady states differed in the last bits and the numerical second derivatives (already bit-equal) followed | `steady.py` `_la()` (Octave-exact solve, norm, product, column sums of squares) |
| external_function/no_deriv_given_dll | wrong | match | same | same |
| steady_state/homotopy/homotopy1_test | wrong | match (homotopy2 and 3 too) | pydyn jumped to the final values; Dynare's `steady` homotopy_mode 1/2/3 walks a path with Octave range semantics and stops at its tolerance | `pydyn/homotopy_steady.py` (new), `results_oo.py` `st_steady` (start values captured before the statement runs; NaN initial values take the current value) |
| model_diagnostics/example2_block_model_diag | wrong | match | pydyn solved the full static system; `model(block)` without bytecode makes `evaluate_steady_state.m` solve the preprocessor's static blocks one after the other (the a/b block already holds at initval, so a = b = 0 and the continuum is resolved) | `blocks.py` (`parse_block_structure(field=)`, `static_block_model`, `solve_static_blocks`), `steady.py` `_numerical`, builtin `getPowerDeriv` in `matlab.py` |
| kalman_filter_smoother/check_variable_dimensions/fs2000_ML | wrong | partial (only not-produced rows) | `reflapack.mldivide` used the Cholesky solve for an SPD matrix whose dpocon rcond (8e-17) says singular; Octave's `Matrix::fsolve` drops the factor (warning) and re-solves with LU. That changed newrat's `mr_hessian` `ihh`, the optimiser path and the mode; the first ~2300 distinct objective calls are now bit-equal | `reflapack.py` `mldivide` (same text as the other workstream's fe81950, see below) |
| optimal_policy/Ramsey/ramsey_ex_aux | wrong | wrong on 3 rows only (skewness, kurtosis, autocorr); `dr.ghx` etc. now match | UNRESOLVED. find_c csolve iterations are bit-identical to Octave's. The outer csolve has f(r=1) = 3fbde710a6089cf6 in Octave and ...cf8 in pydyn: the multipliers come from `-A\y` with A an 11x10 SPARSE matrix, which Octave solves with sparse QR (SPQR); the two solutions differ by 2 ulp. The remaining differences are in `pai`, whose variance is 1.2e-19 (rounding noise) | `csolve.py` (new port of csolve.m), `optimal_policy.py` (single instrument uses it; the steady state ran twice because `"steady" in model.options` was always true: now only with a `steady` statement) |
| deterministic_simulations/homotopy_linearization_condpaths | wrong | wrong | UNRESOLVED. Traced with an instrumented perfect_foresight_solver.m against pydyn: the 31 homotopy iterations have identical share and success patterns; iterations 1-3 are bit-identical; the first successful Newton (iteration 6) differs by 1.5e-13 (UMFPACK against SuperLU); the difference grows to 5e-9 at iteration 30 (values 2.4e5) and to 15 at iteration 31 (values 8.5e5, ill-conditioned). Octave's sparse LU is not bit-reproducible by pydyn | note in `tools/accept_known.json` |
| deterministic_simulations/homotopy_marglinearization_condpaths | wrong | wrong | UNRESOLVED, same trace and cause | note |
| deterministic_simulations/pfwee_homotopy_linearization_condpaths | wrong | wrong | UNRESOLVED, shares the solver and model | note |
| deterministic_simulations/rbc_det5 | wrong | wrong (5.3e-5 on endo_simul) | UNRESOLVED. Dynare uses the bytecode block Newton (Interpreter.cc), pydyn the stacked Newton. Both stop below dynatol.f = 1e-5 (error 6.9e-6 against 5.7e-6) along different iterates; porting the bytecode interpreter was out of scope | note |

Overlap with the other workstream (`git -C /home/claude/agent_opt show fe81950`, read only): commit 7d77496 here makes the hunk of
`reflapack.mldivide` identical to theirs (the SPD-to-LU fallback), so the two merge without conflict. They also changed `mr_hessian`
(newrat.py), which I did not touch. The files that were mine to fix and the ones the other agent owns (OSR, kalman/likelihood_from_dynare,
analytic_derivatives, compare_results_simulation, algoH1/H2, optimizers/fs2000_10 and _3, trend_cycle_decomposition) were not mixed.

Tests added: tests/test_octave_exact_ports.py, tests/test_homotopy_steady.py, an example2 static-block test in tests/test_blocks.py.

## Task 2: Dynare bugs under the registry

Every bug below is `if dynare_bug("<id>", replicate):` at the branch point, corrected by default, Dynare's with
`replicate_dynare_bugs=True`, one `DynareBugWarning` per bug per run and only where the paths differ for the input at hand, a README
section anchored `dynare-bug-<id>` and a test of both modes in the file named. Local switches that predate the registry stay as
explicit overrides that never warn (`dynare_rounding`, `dynare_indexing`, `as_dynare`).

Status values: registered; already corrected and now registered; judged intended; needs the owner's decision.

| Bug | Id | Dynare source evidence | Status | Test |
|---|---|---|---|---|
| epilogue rounds to 6 decimals (`sprintf('%f')`), reads a lead as a lag in the vector case | epilogue-six-decimal-rounding | `epilogue_dynamic.m` generated by the preprocessor, dseries `from` loop | already corrected (local switch `dynare_rounding`), now registered; the model flag decides, the argument overrides | tests/test_epilogue.py |
| `occbin_write_regimes(periods=...)` rows | occbin-write-regimes-rows | `+occbin/write_regimes_to_xls.m`: `regime_history(tp)` with the row number | already corrected (switch `dynare_indexing`), now registered | tests/test_occbin_estimation.py |
| OccBin inversion filter: csolve random search draws from the global stream | occbin-inversion-filter-rng | `optimization/csolve.m` called by the IVF | already corrected, now registered; replicate draws from the run's Octave stream | tests/test_occbin_estimation.py |
| `check_ahead_periods` above the maximum | occbin-check-ahead-periods | `+occbin/solver.m` lines 77-80 (message uses undefined `simul`) | already corrected, now registered; replicate raises | tests/test_occbin.py |
| forecast with prefilter and a var_list | forecast-prefilter-var-list | `+forecasts/run.m` lines 196-203: `oo_.dr.ys(i_var_obs)`, a position in var_list | already corrected, now registered (replicate also fails when an observed variable is missing) | tests/test_forecast.py |
| posterior smoother statistics under loglinear: -Inf for auxiliary variables | posterior-smoother-auxiliary-loglinear | `estimation/prior_posterior_statistics_core.m` lines 344-349 (`log(SteadyState(dr.order_var))` for all) | registered | tests/test_posterior_moments.py |
| OccBin IRF `exo_pos` (`shocks(surprise)` covering fewer shocks) | occbin-irf-exo-pos | `+occbin/setup.m` line 61, `+occbin/irf.m` | NOT PRESENT in pydyn: `Occbin.irf_occbin` takes explicit shocks and no setup state leaks; the m-function `occbin.irf` is not reachable from a .mod. Not registered (no call site possible) | none |
| backward model: history of the auxiliary variable of a lagged exogenous variable | backward-lagged-exogenous-history | `+backward_model/initialize.m` lines 49-53 (`M_.exo_histval(M_.orig_endo_nbr+i)`) | existed in pydyn ("to the letter"); now registered, corrected default | tests/test_bwd_ep.py |
| `pm3.m` FilteredVariablesKStepAheadVariances holds the means | pm3-k-step-ahead-variances | `estimation/pm3.m` line 324 copies `Mean_filter_step_ahead` (`Var_filter_step_ahead` computed, unused) | registered | tests/test_posterior_moments.py |
| `pm3.m` FilteredVariables right only when `filter_step_ahead(1)=1` | pm3-filtered-variables-step | `estimation/pm3.m` line 108 `stock(1,:,1+1:1+n2,:)` | registered (the one-step forecast is computed on the side when 1 is not listed) | tests/test_posterior_moments.py |
| posterior statistics add log(ys) to auxiliary variables kept in levels | posterior-smoother-auxiliary-loglinear | as above | registered (same id) | as above |
| `check_for_calibrated_covariances` drops calibrated structural covariances when no correlation is estimated | check-calibrated-covariances-no-correlation | `estimation/check_for_calibrated_covariances.m`: the Sigma_e search is inside `if estim_params_.ncx`, its measurement-error twin is after the `if ncn` block; `set_all_parameters.m` lines 118-126 rebuilds from `Correlation_matrix` | registered; the earlier plain UserWarning is now the DynareBugWarning | tests/test_estimation.py |
| `estimated_params` bounds enforced during MCMC | (none) | manual (`the-model-file.rst` lines 7106-7113: "no consequences for the MCMC") against `dynare_estimation_init.m` lines 276-285 (`bounds.lb = max(bounds.lb, lb)`, the `bounds` struct reaches the sampler) | needs the owner's decision: manual and code disagree, which one is the defect is not decidable from the source; changing it alters every MCMC with user bounds | none |
| `mcmc_jumping_covariance` file matrix inverted | mcmc-jumping-covariance-file | `utilities/estimation/set_mcmc_jumping_covariance.m`: `hess = jumping_covariance; invhess = inv(hess./(hsd*hsd'))./(hsd*hsd')`; manual says the file holds the covariance | already corrected (switch `as_dynare`), now registered; `pydyn.dynare()` no longer inverts unconditionally | tests/test_posterior.py |
| DSGE-VAR counts lag observations in the sample size | dsge-var-sample-size | `estimation/dsge_var_likelihood.m` line 95 (`dataset_.nobs`, which `makedataset` raised by the lags) against `var_sample_moments.m` (`FirstObservation = dates(1)+nlag`, Y has nobs rows) | registered; the Dynare-reference tests run with the flag | tests/test_dsge_var.py |
| posterior measurement-error draws use the upper Cholesky factor | posterior-measurement-error-cholesky | `estimation/prior_posterior_statistics_core.m` lines 475-477 (`chol(H)*randn`), against line 714 (`chol_S'`) and `+forecasts/stochastic_classical.m` line 121 (`randn'*chol`) | registered; the existing replay test never had correlated errors (`@#define VARIANT = 0` overrides `-DVARIANT`), the new test does | tests/test_forecast.py |
| particle: resampling=generic threshold times periods | particle-resampling-threshold | `nonlinear-filters/sequential_importance_particle_filter.m` line 113 (`threshold*sample_size`), same in apf, cpf (`T`), gf; manual: times the number of particles | registered | tests/test_nonlinear_estimation.py |
| particle: sis with generic and no resampling does not move the particles | particle-sis-generic-no-resampling | `sequential_importance_particle_filter.m` lines 122-127 (only `elseif status.none` updates `StateVectors`) | registered | same |
| particle: stratified resampling broadcasts to N x N | particle-stratified-resampling | `resample.m` line 40-41 (`rand(size(weights))`, a column) and `traditional_resampling.m` (`noise.^(1./(N:-1:1))`) | registered | same |
| particle: apf squares a squared distance | particle-apf-student-weights | `auxiliary_particle_filter.m` line 101 (`z` is a squared Mahalanobis distance, then `z.^2`) | registered | same |
| particle: gf/nlkf ignore resampling options | (none) | `gaussian_filter.m` line 123 resamples only for a Monte Carlo distribution approximation; sigma points are deterministic | judged intended | none |
| particle: gf adds 1e-6 to weights | (none) | `gaussian_filter.m` line 118 | needs the owner's decision: reads as a safeguard against a zero total weight, but it biases the likelihood | none |
| `dynare_solve` solve_algo 2/4: row indices for the columns of later blocks | dynare-solve-block-columns | `optimization/dynare_solve.m` lines 249-266 (`blockcolumns = s(i+1)-s(i)` computed, `j2(j)` passed) | registered; the steady-state callers did not pass the flag to `dynare_solve` before and now do | tests/test_steady.py |
| dseries `merge` re-sorts names | (none) | `dseries/src/@dseries/merge.m` line 34 (`[q.name, IBC] = unique([o.name; p.name], 'last')`) | needs the owner's decision: the sort is a side effect of `unique`, nothing in the documentation promises an order, and no value changes | none |

Also registered earlier (22 ids before this work): see `pydyn/dynare_bugs.py`; the registry now has 40.
`pydyn.nonlinear_filters.DYNARE_QUIRKS` was reproduced by default; it now lists only the two items that remain (gf weights, gf/nlkf resampling).
`docs/GAPS.md` section 4 was rewritten around the registry.

Found on the way, not registered: `posterior_moments.py` (docstring) says Dynare stops with an undefined variable
(`observable_name_requested_vars`) for `nodecomposition` with `conditional_variance_decomposition` and a measurement error on a listed
observed variable; pydyn computes the result. That is a corrected Dynare error without a switch.

Caveat: some changes alter what `pydyn.dynare()` returns by default (the pm3 outputs, DSGE-VAR likelihood, particle filters, jumping
covariance, calibrated covariances, steady-state solves on singular systems); the acceptance runner passes `replicate_dynare_bugs=True`.
Full suite (Octave mode, 713 s): 4352 passed, 8 skipped, 5 failed; the five (batch posterior moments in Octave mode, the apf order-3 reference, est_fc_mhj, a chained comparison refused by resid_m, which had regressed) were fixed in the last commit and re-run green individually; the suite was not re-run whole afterwards. `gf_um_generic` in tests/test_nonlinear_estimation.py is chaotic (it passed and failed on identical code in two runs; its docstring says the last bits decide a particle collapse).
