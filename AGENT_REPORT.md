# Optimiser end points on flat objectives: first divergences against Dynare 7.2 / Octave 8.4

Work in `/home/claude/agent_opt` (git-archive copy of pydyn main 5e7e4f63, local commits only). Testing standard: Octave mode
(`PYDYN_OCTAVE_EXACT=1`, reference BLAS/LAPACK) with Dynare's bugs reproduced, as `tools/accept_pydyn.py` runs.

Method, for every file: the Octave run was instrumented (scratch copies only; Dynare's sources untouched) to log every objective
call with x, the value, `info(1)` and `info(4)` (`/home/claude/agent_opt_runs/tools/dsge_likelihood.m`, a variant of
`tools/verify_optimisers/octave/dsge_likelihood.m`), and where needed the internals of the stage in question
(`kalman_filter.m`, `kalman_filter_d.m`, `compute_Pinf_Pstar.m`, `missing_DiffuseKalmanSmootherH3_Z.m`, `csminit1.m`,
`mr_hessian.m`, `dyn_first_order_solver.m`, `dsge_likelihood.m`'s parameter derivatives).  pydyn's objective was then
evaluated at every x of Octave's run (value, code and penalty compared bit for bit), and pydyn's optimiser was run on its own
objective with every x compared with Octave's (first x mismatch).  At the first difference the stages were compared until the
operation responsible was found.  Predecessor files (data generators) were run in the same scratch folder on both sides
(`/home/claude/agent_opt_runs/tools/rec2.py --pre ...`).

## Result

| file | before | after | first divergence and cause | change |
|---|---|---|---|---|
| kalman_filter_smoother/compare_results_simulation/fs2000_ML | wrong | **match** | (1) newrat call 2: objective 1 ulp off; contributions equal up to period 32, then a few ulps; per-period dump: `v` differs at period 9 while `a`, `P` are equal, i.e. the **data**: `fsdat_simul_logged.m` ends with `gp_obs=log(gp_obs)`, which pydyn's `.m` data reader evaluated with numpy's vectorised log (30 of its 812 values 1 ulp from glibc's log; 527 of 1396 calls differed). (2) 110 of the 1396 calls are rejected points where Octave gives info 6 (80), 19 (11), 22 (9), 7 (5), 21 (3) with penalties such as 49.21, 1.3e18, 4.4e-27, and pydyn gave 20 (or 3/5) with 0.1: Octave evaluates the steady state and the Jacobian in complex arithmetic (negative base, fractional exponent) and Dynare's `evaluate_steady_state_file.m` / `evaluate_steady_state.m` / `stochastic_solvers.m` reject with those codes and `info(2)`; code 7 came from `mjdgges` (-30) but `_bk_penalty` recomputed 3/5. (3) `Variance` (Dynare: inv of a NaN Hessian = NaN) and `dr.restrict_var_list/columns` after the file's own `resol` call were not produced. | glibc log/exp/log10 in `.m` data files (Octave mode); new `pydyn/octave_complex.py` (Octave's scalar semantics, glibc `clog/cexp/csqrt/cpow/cabs`, libgcc complex `*` and `/` via `_ckernels/octave_cplx.c`; 3600 random operations bit-exact against Octave); steady_state_model blocks follow `evaluate_steady_state_file.m`; Jacobian checks of `stochastic_solvers.m`; the solver's own info used; `dsge_likelihood`'s info(4) mapping; Variance from any Hessian; `resol` keeps dr_in's fields. **Now all 1396 calls equal Octave's (value, code, penalty), pydyn's newrat makes the same 1396 calls and ends at 1203.837021899198 (Octave 1203.8370218991979).** |
| kalman_filter_smoother/compare_results_simulation/fs2000_ML_loglinear | wrong | **match** | 137 of 2064 calls: (1) 129 where Octave rejects with 26 (`resol.m` tests the log-linear steady state *before* the Jacobian) and pydyn reported the Jacobian's 6/7/3; (2) 3 calls where the static residuals are complex in Octave (log of a negative steady-state value) and pydyn's real evaluation gave NaN (19 with 0.1 instead of 19 with 1.5625 / 2.25; 22 instead of 26); (3) call 180: Blanchard-Kahn penalty 4 ulp off: `E`, `D` equal to Octave's, `dgges` output equal, but `mjdgges.f08` divides `cmplx(ar,ai)/beta` component by component (gfortran) while pydyn used numpy's complex/real division (a reciprocal multiply), so `dr.eigval` differed by 1 ulp. | info 26 before the Jacobian with `resol.m`'s penalty; Octave-semantics residuals when the real ones are not finite; component-wise eigenvalue division. **2064/2064 calls equal, same newrat path, end 1204.1185882279585 as Octave.** |
| kalman/likelihood_from_dynare/fs2000ns_uncorr_ME, fs2000ns_uncorr_ME_missing | wrong | **match** | csminwel call 1: 17 ulp max (123 of 299 calls equal). Data, steady state, ghx, ghu equal; per-period contributions differ from period 0 (diffuse); `Pstar`, `Pinf` of `compute_Pinf_Pstar` differ by 2e-15: the routine used scipy's schur and numpy products; `kalman_filter_d` used numpy inv/det/products and numpy's SVD for `rank`. | Octave-exact ports `compute_Pinf_Pstar_octave` (statement for statement with reference `schur`/`ordschur`/`ordeig`, products, `\`, `inv`, Octave's vector norm) and `_kalman_filter_d_octave` (rank by `dgesvd` = Octave's `svd`, rcond/det/inv of one variable, m-file product order) for Octave mode. **299/299 calls equal, same csminwel path.** |
| kalman/likelihood_from_dynare/fs2000ns_corr_ME, fs2000ns_corr_ME_missing | wrong | **match** | Mode equal after the row above; left: `SmoothedMeasurementErrors` NaN at 151/199 (the test's generator reuses the NaN-filled `endo_simul`, so even `fs_ns_dat_simul_corr_ME` has missing data; with correlated errors and kalman_algo=4 `DsgeSmoother.m` stores `epsilonhat = etahat(end-vobs+1:end,:)`, pydyn stored `Y - Z*alphahat`), and `FilteredVariablesShockDecomposition` 1.4e-8 relative: the smoother's own `compute_Pinf_Pstar` copy (scipy `solve_discrete_lyapunov`) gave `Pinf`/`Pstar` of the expanded system 1.6e-4 / 1.5e-4 relative off Octave's (dumped from `missing_DiffuseKalmanSmootherH3_Z.m`). | epsilonhat of the expanded-state smoother; the smoother's `compute_Pinf_Pstar` calls the exact port in Octave mode (now bit-equal to Octave's dump). |
| kalman_filter_smoother/algoH1 | wrong | **match** | (1) `gen_data.mod`'s data (`stoch_simul(periods=2000)`) 1.4e-15 off: `simult_.m` works in deviations (`epsilon = ghu*ex_'`, `y_(order_var,i) = ghx*yhat + epsilon(:,i-1)`, steady state added at the end) and `simult.m` draws `transpose(randn)*chol(Sigma_e)`; pydyn added and subtracted the steady state every period, with numpy's cholesky and products. (2) newrat call 152 (x 1 ulp off, objective bit-equal before): csminit1 dump shows x, g equal and `H0` 4.5e-12 off at the 16th line search; `mr_hessian`'s `hh_mat\A` with `hh_mat` symmetric, rcond 5e-23: Octave (checked directly) abandons the Cholesky factor whose condition estimate is negligible and solves by LU; `reflapack.mldivide` kept the Cholesky solution. | Octave-exact order-1 simulation and shock draws; LU fallback in `reflapack.mldivide`. **833/833 calls equal, end 1276.8301100313415 as Octave.** |
| kalman_filter_smoother/algoH2 | wrong | **match** | reads algoH1's mode file: fixed with algoH1. (algo1–algo4 and algoH3, all reading gen_data's data: partial -> match.) | |
| filter_step_ahead/trend_cycle_decomposition | wrong | **match** | Previously classified as a 8.8e-10 csminwel end-point difference; matches after the fixes above. *Not traced which fix closed it* (candidates: Octave's vector norm with `x*x`, the diffuse-filter ports). | |
| optimal_policy/OSR/osr_obj_corr_algo_4 | wrong | **match** | The OSR loss differed by 1-2 ulp in 221 of the first csminwel's 458 calls (numpy Lyapunov/products; `weights(:)'*vx(:)` of a *sparse* matrix sums the non-zeros in column order). After making it exact pydyn's csminwel made 234 calls, all equal to Octave's, then stopped: the file sets `options_.osr.tolf=1e-20` in a MATLAB line; `osr.run` turns it into `'TolFun'` of `optim_opt`; pydyn read tolf only from the statement and kept csminwel's 1e-7 (**an option silently ignored**). | `st_osr` passes `options_.osr.tolf/maxit` (num2str-rounded as `osr.run` writes them); Octave-mode loss (`lyapunov_symm.m` port returning `u`, m-file product order, sparse sum order). **All four csminwel runs equal Octave's calls; optimum equal.** |
| optimal_policy/OSR/osr_example, osr_example_obj_corr_non_stat_vars, osr_example_objective_correctness | wrong | **match** | Same objective code as above (the loss was 1-2 ulp off at about half of the calls). Not traced call for call individually; they match after the loss became Octave's. | |
| optimizers/fs2000_10 (simpsa) | wrong | **match** | Call 3074: Octave 3071.63, pydyn Inf. The multivariate filter's F is badly conditioned, both switch to the univariate filter; in its steady-state part pydyn returned NaN for a negative Fi, while `univariate_kalman_filter_ss.m` skips any observation with `Fi <= kalman_tol` (only the time-varying part tests Fi < 0) — the JDyn checklist item 3. | skip, as the m-file. **pydyn's simpsa makes Octave's 12931 calls.** |
| kalman_filter_smoother/check_variable_dimensions/fs2000_ML (not in the list) | wrong | **match** | same model and causes as fs2000_ML. | |
| optimal_policy/OSR/osr_objective_correctness_anal_deriv | wrong | wrong | **Proven first divergence:** the loss is now bit-equal at Octave's points (246 of 247 calls; the 247th is the call after the optimiser), but the analytic gradient (`osr.objective` with `analytic_derivation`: `get_perturbation_params_derivs` + `pruned_state_space_system`) differs from Octave's already at the first call by 1-2 ulp (2.8e-16 of max|g|; 60 of 60 compared records differ). pydyn's `_osr_gradient` is a numpy implementation (`params_derivs`, numpy Lyapunov), not the m-files' operations. | open: same port as fs2000_3 |
| optimizers/fs2000_3 | wrong | wrong | **Proven first divergence:** the second estimation (fminunc, `analytic_derivation`), its first call: objective bit-equal, analytic gradient differs by 1.2e-14 of max|g| (all 335 recorded gradients differ). Stage dump at that call: `DT` and `DOm` (the parameter derivatives of the decision rules from `identification.get_perturbation_params_derivs`) differ from pydyn's in 161 and 249 of 324 entries, up to 4.6e-15 relative. pydyn's `params_derivs.py` / `analytic_derivation.py` are numpy implementations (also the score's own `R*Q*R'`, Lyapunov solution and filter products), not operation-for-operation ports. | open: needs an Octave-exact port of `get_perturbation_params_derivs.m` (order 1), of the analytic Kalman score (`computeDLIK`, `kalman_filter_ss` score) and of the Lyapunov derivative. Not a rounding claim: the cause is these non-ported operations. |
| analytic_derivatives/fs2000_analytic_derivation, _diag_H | wrong | wrong | Same analytic score (csminwel, fminunc, fmincon, solvopt, newrat with `analytic_derivation`); not traced separately this round. By the fs2000_3 evidence the score is not Octave's operation for operation, so the paths cannot be expected to agree. | open, same port |

Before/after for the 18 target files: 14 now match (fs2000_ML, fs2000_ML_loglinear, 4 × fs2000ns, algoH1, algoH2, trend_cycle_decomposition,
4 OSR, fs2000_10), 4 remain wrong (fs2000_3, fs2000_analytic_derivation(_diag_H), osr_objective_correctness_anal_deriv), all with the analytic
score as the cause. Collateral: check_variable_dimensions/fs2000_ML wrong -> match; algo1, algo2, algo3, algo4, algoH3 partial -> match.

## Commits (local, `git log a3da5e6..`)

1. Octave mode: C-library log/exp/log10 in .m data files.
2. Dynare's error codes and penalties for complex or failed steady states and Jacobians (`pydyn/octave_complex.py`, `_ckernels/octave_cplx.c`, `steady._dynare_steady_state_file`, `Estimation._dynare_jacobian_checks`, `_info_penalty`, solver `info` used; tests `tests/test_octave_complex.py`).
3. Variance at the mode from a non-finite or indefinite Hessian (dynare_estimation_1.m always inverts).
4. `resol` called from a .mod file keeps dr_in's restrict_var_list, restrict_columns, obs_var.
5. Octave mode: mjdgges's eigenvalues divided component by component.
6. loglinear: info 26 before the Jacobian; Octave's complex residuals when the real ones are not finite.
7. Octave mode: compute_Pinf_Pstar.m and kalman_filter_d.m with Octave's operators (+ `reflapack.svd_values`, `rank`).
8. Octave's vector norm squares by multiplication (`refblas.norm2`: `pow2(x)=x*x`, Python's `**2` is glibc's `pow`, which differs from `x*x` for about 1 in 1400 arguments); bounds penalties `sum((lb(k)-x(k)).^2)` as Octave (a one-element index result is a scalar: `pow`; an array: `x.*x`).
9. Smoothed measurement errors of the expanded-state univariate smoother.
10. Octave mode: the smoother's diffuse initialisation is the exact port.
11. Octave mode: stoch_simul's order-1 simulation as simult.m/simult_.m.
12. Octave mode: `A\b` LU fallback for a symmetric matrix with negligible Cholesky rcond; mr_hessian's hflag>0 block in Octave's operations (not reached by newrat's iterations, `flagit=0`).
13. OSR: options_.osr.tolf/maxit from MATLAB lines; Octave-mode loss.
14. Univariate steady-state filter skips `Fi <= kalman_tol`, negative included.
15. Tests `tests/test_octave_exact_paths.py` (+ `tests/data/octave_exact_paths.npz`, Octave values).

Mode gating: arithmetic changes (data log, exact ports, simulation, mldivide fallback, mjdgges division, OSR loss order, bounds sums)
are Octave mode only; logic changes (error codes/penalties incl. the complex evaluation, loglinear order, Variance, resol fields,
smoothed ME, univariate Fi<0, osr.tolf) apply in both modes. `refblas.norm2` is "Octave's norm" in both modes, as before.

## Checklist of the JDyn porting errors

| # | item | pydyn before | now |
|---|---|---|---|
| 1 | newrat OPG with univariate filter uses `lik(:)` | already (round 4/5) | unchanged |
| 2 | det(F) < 0: complex log, info 46 | pydyn: NaN log -> LIK NaN -> rejected with **45**; penalty 0.1 in both, so the optimiser sees the same value; only the code differs. Not changed. | open (cosmetic) |
| 3 | univariate ss filter skips Fi <= tol even if Fi < 0 | **wrong** | fixed (fs2000_10) |
| 4 | loglinear: info 26 with resol's penalty; scaling order; glibc log | 26 missing (code 20 after solving) | fixed; scaling order and glibc log were already right |
| 5 | Weibull prior via fminbnd/fzero | present (round 6) | not re-verified by a run this round |
| 6 | set_all_parameters: pow, `(sd_i*C_ij)*sd_j` | present | not re-verified by a run this round |
| 7 | complex steady states/Jacobians: 19, 21, 22, 26, 6, 7, 5, 4 with penalties | **missing** | fixed (fs2000_ML: 110 calls) |
| 8 | mr_hessian: dsyrk, Cholesky with LU fallback, scaling, mr_gstep robust branch | dsyrk yes; **LU fallback missing**; scaling block not exact | fallback fixed (algoH1); scaling block ported (unexercised); mr_gstep robust branch (`linspace`, `lstsq`, NaN-ignoring `min`) **not changed** — `robust` is off by default and no target file uses it |
| 9 | csminit/bfgsi: Octave's norm, reference dot products, glibc pow | norm used `pow(x,2)` | fixed |
| 10 | simpsa: glibc log | already | unchanged |

## Not resolved

* **Analytic score (4 files)** — proven above for fs2000_3: the parameter derivatives `DT`, `DOm` already differ at the first call.
  To close it: port `get_perturbation_params_derivs.m` (the order-1 path used by `dsge_likelihood` and by `osr.objective`) and the
  score part of `kalman_filter.m`/`computeDLIK.m` with `pydyn.reflapack`, then repeat the call-for-call check. Not attempted
  (1600-line routine).
* JDyn item 2 (code 45 vs 46) and the mr_gstep robust branch (item 8) are not reached by the target files; listed for completeness.
* `trend_cycle_decomposition`: matches, but which of the fixes closed it was not traced.

## Regression check (acceptance)

95 files of the folders touched (optimizers/, kalman/likelihood_from_dynare/, kalman_filter_smoother/, estimation/MH_recover/,
optimal_policy/OSR/, kalman_initial_state/, observation_trends_and_prefiltering/, filter_step_ahead/, kalman/lyapunov) rerun and
compared with the baseline `/home/claude/sweep_wb/_verdicts.json`: no file got worse; 26 better (the 15 wrong -> match above plus
partial -> match: kalman/likelihood_from_dynare/fs2000_corr_ME, _corr_ME_missing, _uncorr_ME; kalman_filter_smoother/algo1..4,
algoH3, compare_results_simulation/fs2000, fs2000_loglinear, test_compute_Pinf_Pstar). Results: `/home/claude/agent_opt_runs/regr`.
The rest of the acceptance suite was not rerun (the full sweep takes hours); the unit-test suite was.

## Tests

* Full suite (default path): 4341 passed, 8 skipped.
* Octave-exact marked tests (`-m octave_exact`): 41 passed (incl. the new ones).
* In Octave mode: test_accfix(2), test_estimation, test_newrat(_hessian), test_optimal_policy, test_optimisers, test_reflapack,
  test_smoother, test_steady*, test_analytic_derivation: 268 passed.

## Tools used (outside the repository)

`/home/claude/agent_opt_runs/tools/`: `dsge_likelihood.m` (logs info codes; eval mode dumps ss, eigval, ghx, ghu, DLIK, data),
`evalcmp.py` (pydyn's newrat objective at Octave's calls, codes and penalties; `NATURAL=1` for the path), `pyprobe.py`, `octeval.py`,
`rec2.py` (Octave recording with predecessors), shadows `kalman_filter.m`, `kalman_filter_d.m`, `compute_Pinf_Pstar.m`,
`missing_DiffuseKalmanSmootherH3_Z.m`, `csminit1.m`, `mr_hessian.m`, `dyn_first_order_solver.m`, `dsge_likelihood_orig.m`;
recordings in `/home/claude/agent_opt_runs/oct/`.
