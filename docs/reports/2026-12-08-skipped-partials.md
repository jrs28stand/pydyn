# Partials with skipped fields (optimiser end points, posterior means): first divergences against Dynare 7.2 / Octave 8.4

Work in `/home/claude/agent_skip` (git-archive copy of pydyn main 53d9e49, local commits only). Testing standard: Octave mode
(`PYDYN_OCTAVE_EXACT=1`, reference BLAS/LAPACK) with Dynare's bugs reproduced, as `tools/accept_pydyn.py` runs.

## Method

As in `2026-12-08-optimiser-files.md`, extended (scratch tools, outside the repository, `/home/claude/agent_skip_runs/tools/`):

* `rec.py` (from `tools/verify_optimisers/octave_record.py`): runs the test (and its predecessors, `--pre`) under Octave with
  shadow copies of `dsge_likelihood.m`, `dsge_var_likelihood.m` and `dsge_conditional_likelihood_1.m` that log **every** objective
  call (x, fval, info(1), info(4)), a marker at every start of `dynare_minimize_objective` (with the optimiser's number), the
  analytic gradients when there are any, and `chk_stage(...)` dumps (`.mat`) at chosen call indices of any stage of any Dynare
  file (`--insert file|pattern|code[|before]`: steady state, T, R, Pstar, Y, per-period filter states, `dynare_solve` input and
  blocks, the discretionary engine's inputs and outputs, ...).  `PYDYN_REPLAY_RECORD` records Octave's unseeded `randg` draws
  of the run so that pydyn can replay the same numbers.
* `pyprobe.py`: runs the test through `pydyn.dynare()` with every evaluation of the objective logged (`Estimation.log_posterior`
  and newrat's `estimation_objective`, serial MCMC so that the chain's calls are logged too); `cmpseq.py` compares the two call
  sequences (x bit for bit, value, code), resynchronising over single extra calls.
* `pystage.py`, `pydiff.py`, `pysolve.py`, `pygrad.py`: pydyn's stages at Octave's x of a given call, compared with the dumps.

Rule followed: a file is fixed when the whole call sequence (optimiser, Hessian and, where there is one, the Metropolis chain)
is bit-equal to Octave's; every remaining difference is traced to the operation responsible.

## Result

Verdicts: baseline `/home/claude/sweep_wb/_verdicts.json` -> after (`/home/claude/agent_skip_runs/full`, full sweep of this copy).

| file | before | after | first divergence and cause | change |
|---|---|---|---|---|
| estimation/no_init_estimation_check_first_obs/fs2000_init_check | partial | **match** | newrat call 9 (alp moved), 22 ulps. Data, T, R equal at call 0; at call 9 the numerically solved steady state differs (9 of 15 entries, 8.6e-15). `dynare_solve` dump: its **starting point** differs (0.69 relative): Dynare's `dynare_estimation_init.m` (line 512) stores the steady state at the *initial values of the estimated parameters* in `oo_.steady_state` (and `check_steady_state_changes_parameters.m` evaluates it again), and every `dsge_likelihood` call starts its search there; pydyn started from the calibrated steady state of the earlier `steady` command. | `ResultsEstimation._estimation_init_steady_state` (both evaluations, Dynare's error when it fails). **2777/2777 calls equal.** |
| estimation/heteroskedastic_shocks/fs2000_het_corr | partial | **match** | newrat call 0, 3 ulps: T, R, Q, Pstar, Y equal; `lik` differs from period 1: `R*Qvec(:,:,t+1)*R'` of `kalman_filter.m` computed with `einsum`. | Octave mode: the products of the m-file (`heteroskedastic.rqr`). **909 optimiser and Hessian calls equal.** |
| kalman_initial_state/fs2000_kalman_initial, _2_lag | partial | **match** | (1) newrat call 246, 1 ulp: T, R, Pstar, Y equal, `lik` from period 0: the `filter_initial_state` start `a = T*a0`; `a0` from `set_Kalman_starting_values.m`, which `eval`s the block's expression in Octave (scalar exp/log/pow of the C library) and takes `log(eval) - log(ys)`: pydyn used numpy's vectorised `exp`/`log` (shown by switching the two parts separately: the expression's numpy exp/log alone accounts for it). (2) call 86: Octave info **46**, pydyn 45 (same penalty 0.1, same path): `log(det(F))` of a negative determinant is complex in Octave (JDyn checklist item 2: a file reaches it). | Octave mode: the expression on Python floats with the C library (`Model.eval_expr(libm=...)`), C log, `T*a` by the reference BLAS; the Kalman filter returns the complex sum when a determinant is negative and `dsge_likelihood` gives info 46 (both modes). **6766/6766 optimiser and Hessian calls equal; MCMC (2001 draws) and everything after match.** |
| kalman/lyapunov/fs2000_lyap | partial | **match** | Three estimations (`lyapunov=doubling`, `square_root_solver` (Octave's control package is installed), `fixed_point`). Call 0 of each, 1-10 ulps; Pstar differs: pydyn ran **doubling and square_root_solver as the Schur method** (`option_policy` called them harmless: an option not honoured), and its fixed point used numpy products. | `kalman.lyapunov_solver` = `lyapunov_solver.m`: doubling as `disclyap_fast.f08` (dgemm, then `P1 = P0 + Ptmp*A0'` by dgemm with beta=1, as the MEX's `matmul_add`; gfortran's NaN-skipping `maxval`), square root by the control package's `dlyapchol` = SLICOT `SB03OD` called on the system libslicot exactly as `__sl_sb03od__` (30 random cases bit-equal to Octave), fixed point with Octave's products and column sums; the smoother (`DsgeSmoother.m` also calls `lyapunov_solver`) uses the same function; the three options are now *honoured* in `option_policy`. **All calls of the three estimations equal.** |
| kalman_filter_smoother/fs2000a, fs2000/fs2000a | partial | **match** | csminwel call 62, 4 ulps (diffuse filter): T, R, Pinf, Pstar and the diffuse stage equal; per-period dumps: `v` differs at one period because **Y** does: `observation_trends` coefficient `log(mst)-gam` evaluated with numpy's log (`compute_trend_coefficients.m` evals it in Octave). | Octave mode: every parameter expression (`Model.eval_expr`) with the C library's scalar functions (numpy for non-scalar expressions). **All csminwel calls equal.** |
| kalman_filter_smoother/algo4a, algo4b, arima/mod2b | partial | **match** | algo4a call 0, 1 ulp: prior equal; the multivariate diffuse filter is singular in both (dLIK=Inf), so both switch to the univariate diffuse filter: its Pstar differs (19 entries, 8e-17): `univariate_kalman_filter_d.m` computes `Pstar + Kinf*(Kinf_Finf'*(Fstar/Finf)) - ...` and `Pstar - Kstar*(Kstar'/Fstar)`, pydyn `outer(Kinf,Kinf_Finf)*(Fstar/Finf)` and `outer(Kstar,Kstar)/Fstar` (another association), numpy products, numpy SVD rank. Then the multivariate filter: `P` differs after period 0 with equal inputs: after the diffuse initialisation `dsge_likelihood.m` sets **Zflag=1**, so `kalman_filter.m` forms `K*Z*P` (sum over the states in their order) where pydyn summed `K*P(Z,:)` over the observations in their order (the observed states are not in increasing order in algo4a: different rounding with 3+ observables). | Octave mode: `_univariate_kalman_filter_d_octave` (statement for statement), `kalman_filter(zflag=True)` from the diffuse path (Python loop with the states' order when the observed states are not increasing). **706/706 calls equal (algo4a).** |
| dsge-var/dsgevar_forward_calibrated_lambda, _estimated_lambda | partial | **wrong** (see note) | `dsge_var_likelihood.m` and `var_sample_moments.m` were numpy (`Y'*Y`, `X'*X`, inv, det, gammaln of scipy, np.log): as JDyn reported (dsyrk, glibc lgamma). | Octave mode: `dsge_var._minus_loglik_octave` and the moments by dsyrk/dgemm. **All 1492 optimiser and Hessian calls equal; the mode, the Metropolis chain and the posterior statistics now match.** Note: the files go partial -> *wrong* because 55 smoother rows that were hidden as "skipped" are now compared: Dynare's smoother after a DSGE-VAR estimation runs on 94 periods (the dataset `makedataset` extends by the `dsge_varlag` initial observations: `dataset_.nobs` = 90 + 4), pydyn's on 90. Not changed: this is the DSGE-VAR dataset handling the other agent is working on (`oo_.dsge_var`); left for the coordinator. **Proven** (sizes 94 vs 90 in every smoother row; the mode and draws are equal). |
| discretionary_policy/dennis_1_estim | partial | **wrong** (see note) | newrat calls 0-2 at the *same* x: Octave's values differ from call to call, pydyn's did not: `discretionary_policy_1.m` keeps the previous solution (`persistent Hold`) as the start of the next, so the solution depends on the history. Causes found in order: (1) pydyn reused cached solutions (`steady_state_reuse`) at an unchanged x: Dynare solves again; (2) the engine (`discretionary_policy_engine.m`) was numpy: Hold after the `discretionary_policy` command already 2 ulps off (sum); (3) pydyn's `evaluate_planner_objective` re-solved the model (Dynare reads `oo_.dr`), moving Hold; (4) the evaluation pydyn makes at the end of `Estimation.mode` (Dynare takes fval from the optimiser) moved Hold before the Hessian (551 ulps at the next call). | No solution reuse for discretionary models; Octave-mode engine (association order of every product, Octave's inv, `\`, `norm(.,1)`, NaN-skipping max); `evaluate_planner_objective` and the extra evaluation keep the persistent state (`_persistent_state_kept`, also for lyapunov_symm's fixed-point state). **All 2202 calls (newrat, Hessian, 2000 MH draws) equal**; mode and chain match. Note: partial -> *wrong* because 93 rows hidden as "skipped" (posterior moments, posterior smoother/IRF statistics: 1e-10 to 4e-5) are now compared. **Not proven**: they come after the chain, where Dynare re-solves each sub-draw from the persistent Hold; the engine-call sequences differ in length (Octave 6228, pydyn 6216 after the chain, aligned) — not traced further. |
| estimation/conditional-likelihood/1/fs2000_estimation_conditional | partial | **match** | call 0, 3 ulps: `dsge_conditional_likelihood_1.m` was numpy (`slogdet`, `np.linalg.solve`, `cholesky(inv(Q))`). | Octave mode: `chol(inv(Q))`, `[L,U]=lu(R(Z,:))` with L the row-permuted factor and `U\(L\Y)` with Octave's `\`, reference products, `dot`, C log, sequential sums. **9910/9910 calls (csminwel, Hessian, 2 x 5000 MH) equal.** |
| estimation/fs2000 | partial | **match** (+ the other agent's 20 not-produced rows) | optimiser path (newrat, Hessian, csminwel of `additional_optimizer_steps=[4]`) bit-equal after the fixes above, but the reported mode still differed: the file's later `estimation(mode_compute=0, mode_file=...)` commands ran csminwel again in pydyn: **`additional_optimizer_steps` stays in options_ and pydyn ran it after loading the mode file**; `dynare_estimation_1.m` skips the whole optimisation block when `mode_compute=0`. | `Estimation.mode`: no additional steps with mode_compute=0. |
| optimizers/fs2000_101 | partial | partial | First estimation (solvopt): all 1804 calls equal. Second estimation (solvopt with `analytic_derivation`): call 2 x differs. **Proven:** the analytic gradients at Octave's points differ in 8 of 9 elements, up to 1.5e-14 of max|g| (`pygrad.py` against Octave's logged DLIK), objective values equal: the open analytic-score item of the previous report (`get_perturbation_params_derivs.m` / `computeDLIK` not ported operation for operation). | none |
| optimal_policy/Ramsey/Ramsey_Example_estimation | partial | partial | newrat call 0, 2 ulps. **Proven:** T, R, Pstar differ because the Ramsey steady state does: the original variables are equal, the 11 Lagrange multipliers differ (Octave: exact zeros and -0.025 to the last bit; pydyn: 1e-16 noise). `dyn_ramsey_static.m` computes `mult = -A\y` with `A` from `ramsey_multipliers_static_g1` — a **sparse** tall matrix: Octave solves it by SuiteSparseQR (SPQR); pydyn by LAPACK `gelsy`. | none: needs SPQR's least-squares solve (libspqr is on the system) called as Octave 8.4's `sparse_qr` does. |
| estimation/slice/fs2000_slice_use_prior, estimation/fs2000_init_from_previous | partial | partial | slice sampler: the first 5 calls equal (with Octave's `randg` replayed), call 6 is the stepping-out bound `R = L + W` of `e_a`, 10 ulps off. **Proven:** the slice bounds and widths come from `prior_bounds.m` with `prior_trunc=1e-10`, i.e. the statistics package's `gaminv`, `betainv`, `norminv` (Octave's `gammaincinv`, `betaincinv`, `erfcinv`); pydyn uses scipy's quantiles: `e_a`'s upper bound 1999.9956546684411 (Octave) vs 1999.995654668444 (scipy), `betainv(1e-10,2.5,3.5)` 3.8512385973595831e-05 vs 3.851238507904686e-05 (2.3e-8: Octave's Newton iteration stops at its own tolerance), `norminv(1e-10,0.0085,0.003)` -0.010584022698485247 vs -0.010584022707212166. | none: needs ports of Octave 8.4's `gammaincinv.m`/`gammainc.m`, `betaincinv.m`/`betainc.m` and `erfcinv`. These bounds are also the optimisers' bounds of every estimation with priors (they matter only near a bound). |

## Commits (local, `git log 86cb720..`)

1. Estimation: `oo_.steady_state` at the initial parameters before the optimiser (dynare_estimation_init.m, check_steady_state_changes_parameters.m).
2. Octave mode: heteroskedastic filter's `R*Qvec(:,:,t)*R'` with Octave's products.
3. Octave mode: filter_initial_state values with the C library; `T*a` with Octave's product.
4. Kalman filter: complex likelihood for a negative determinant -> info 46 (JDyn item 2); Octave-mode rescaled log det.
5. `lyapunov_solver.m` ported (doubling, square root via SB03OD, fixed point with Octave's operations; smoother too); options honoured.
6. Octave mode: parameter expressions with the C library's scalar functions (`Model.eval_expr`).
7. Octave mode: `univariate_kalman_filter_d.m`; Zflag order of `K*Z*P`.
8. Octave mode: `dsge_var_likelihood.m`, `var_sample_moments.m`.
9. Discretionary policy: Octave-mode engine; persistent Hold kept by the solves Dynare does not make; no solution reuse.
10. Octave mode: `dsge_conditional_likelihood_1.m`.
11. `mode_compute=0` runs no optimiser (additional_optimizer_steps).
12. Tests `tests/test_skipped_partials.py` (+ `tests/data/skipped_partials.mat`, written by
    `tools/verify_optimisers/octave/gen_skipped_partials_fixture.m` under Octave).

Mode gating: arithmetic changes are Octave mode only (`reflapack.exact()`); logic changes apply in both modes (steady state at the
initial values, info 46, lyapunov=doubling/square_root_solver honoured, no reuse for discretionary models and the persistent
state kept, mode_compute=0).  Shared files touched (minimal changes): `pydyn/results_post.py` (one call in
`_initial_estimation_checks`), `pydyn/option_policy.py` (three options moved to honoured), `pydyn/model.py` (`eval_expr`).

## JDyn checklist items

* det(F) < 0 -> info 46: **fixed** (fs2000_kalman_initial reaches it at newrat call 86).
* mr_gstep's robust branch: not reached by any file of this list (no `robust` option); unchanged.
* Weibull prior via fminbnd/fzero; set_all_parameters' pow/correlation order: none of these files has a Weibull prior or estimated
  correlations; not re-checked by a run.

## Other observations

* pydyn evaluates the objective once more than Dynare at the end of `Estimation.mode` (and newrat's Hessian re-evaluates f0);
  harmless for the values (now with the persistent state kept), visible as one extra call in the sequences.
* het_corr's later `estimation(mode_compute=0, mode_file=..., kalman_algo=1..4)` commands: `likelihood_at_initial_parameters`
  1-2 ulps from Octave's (within det tolerance, not traced).

## Regression check (acceptance)

Full acceptance sweep of this copy (`/home/claude/agent_skip_runs/full`, 747 tests, Octave mode, Dynare's bugs reproduced),
compared with `/home/claude/sweep_wb/_verdicts.json`.  Note: that baseline file was rewritten at 11:29 today (after this work
started) by a sweep of main with the other agent's additions, so it already holds fields that this copy (53d9e49) does not produce.

* Better (11): arima/mod2b, estimation/conditional-likelihood/1/fs2000_estimation_conditional, estimation/heteroskedastic_shocks/fs2000_het_corr,
  estimation/no_init_estimation_check_first_obs/fs2000_init_check, fs2000/fs2000a, kalman/lyapunov/fs2000_lyap,
  kalman_filter_smoother/algo4a, algo4b, fs2000a, kalman_initial_state/fs2000_kalman_initial, _2_lag (all partial -> match).
  estimation/fs2000: its 54 skipped rows match; only the 20 not-produced rows (the other agent's) remain.
* Worse by verdict (12), each checked:
  - dsge-var/dsgevar_forward_calibrated_lambda, _estimated_lambda, discretionary_policy/dennis_1_estim: partial -> wrong because
    rows that were *skipped* are now compared (mode and chain equal to Octave's); see the table.
  - estimation/slice/bf, forecast/forecast_test_AR1_varexo_det(_order_2), forecast/fs2000_forecast_varexo_det,
    stochastic_simulations/example1_noprint, estimation/hssmc/dsge_base_hssmc, particle/dsge_base_HSSMC, particle/first_spec_MCMC:
    only *not-produced* rows (dr.order_var, dr.ghud, dr, posterior.optimization of hssmc, PosteriorIRF): the outputs the other agent
    adds, present in the new baseline, absent from 53d9e49.  Not caused by these changes.
  - deterministic_simulations/rbc_det5: endo_simul 5.3e-5 (pf class); the base commit 86cb720 run the same way gives the same
    wrong row: not caused by these changes (the new baseline's match comes from main).
* Totals of this sweep: 602 match, 13 partial, 12 wrong, 1 refused, 105 excluded (+ dynare-failed / xfail / no-comparison).

## Tests

* Full suite (default path, `PYDYN_CKERNEL=1 PYDYN_REQUIRE_KORDER=1`): **4388 passed, 8 skipped** (15 min).
* New `tests/test_skipped_partials.py` (12 tests, Octave-marked where they compare with Octave): lyapunov_solver's three algorithms
  (6 random systems each, bit-equal to `disclyap_fast`, `dlyapchol` and `lyapunov_symm` method 3), `univariate_kalman_filter_d.m`
  and the Zflag `kalman_filter.m` (fails with the observation-order product: checked), the discretionary engine at dennis_1_estim's
  first likelihood call, the dsyrk/dgemm cross products of `var_sample_moments.m`, the complex likelihood of a negative
  determinant, `eval_expr` with the C library, the persistent state kept.

## Summary of the 19 files

| result | files |
|---|---|
| partial -> match (12) | arima/mod2b, estimation/conditional-likelihood/1/fs2000_estimation_conditional, estimation/heteroskedastic_shocks/fs2000_het_corr, estimation/no_init_estimation_check_first_obs/fs2000_init_check, fs2000/fs2000a, kalman/lyapunov/fs2000_lyap, kalman_filter_smoother/algo4a, algo4b, fs2000a, kalman_initial_state/fs2000_kalman_initial, _2_lag; estimation/fs2000 (all skipped rows match; 20 not-produced rows left to the other agent) |
| skipped rows match, newly compared rows wrong (3) | dsge-var/dsgevar_forward_calibrated_lambda, _estimated_lambda (smoother on 94 vs 90 periods, proven), discretionary_policy/dennis_1_estim (posterior statistics after the chain, not proven) |
| still partial, cause proven (4) | optimizers/fs2000_101 (analytic score), optimal_policy/Ramsey/Ramsey_Example_estimation (SPQR sparse least squares of the Ramsey multipliers), estimation/slice/fs2000_slice_use_prior and estimation/fs2000_init_from_previous (Octave's gammaincinv/betaincinv/erfcinv quantiles of the truncated prior bounds) |

## Open items

| item | status |
|---|---|
| Analytic score (`get_perturbation_params_derivs.m`, `computeDLIK`): fs2000_101's second estimation | **proven** (gradients at Octave's points differ, 1.5e-14 of max abs, values equal); port not attempted |
| Ramsey multipliers `-A\y` with sparse tall `A`: Octave uses SuiteSparseQR | **proven** (only the 11 multipliers differ, Octave's exact zeros vs 1e-16); needs a ctypes port of Octave 8.4's sparse_qr solve on libspqr |
| Prior truncation bounds (`prior_bounds.m`): statistics package quantiles vs scipy | **proven** (values above); needs ports of gammaincinv.m/gammainc.m, betaincinv.m/betainc.m, erfcinv |
| DSGE-VAR smoother on the extended dataset (94 periods) | **proven** (sizes); belongs with the other agent's DSGE-VAR dataset work |
| dennis_1_estim posterior statistics (re-solves after the chain from the persistent Hold) | **not proven**: engine-call sequences differ in length after the chain (6228 vs 6216); not traced |
| het_corr's mode-file estimations: likelihood_at_initial_parameters 1-2 ulps | **not proven** (within tolerance; not traced) |

Scratch tools are kept in `/home/claude/agent_skip_runs/tools/` (rec.py, pyprobe.py, cmpseq.py, pystage.py, pydiff.py, pysolve.py,
pygrad.py, the Octave wrappers and chk_stage.m); the sweep's verdicts in `/home/claude/agent_skip_runs/full/_verdicts.json`.

