# Optimisers: what is ported, what is not (pydyn vs Dynare 7.2 under Octave 8.4)

## Inventory

| Dynare value | Dynare routine | pydyn before | pydyn after |
|---|---|---|---|
| `mode_compute=1` | `fmincon` (optim package) | scipy SLSQP stand-in (warns) | unchanged, stand-in (see "Not done") |
| 2 | `simulated_annealing.m` (Dynare) | refused | `pydyn/simulated_annealing.py` (already used by the PAC code), now wired, SAOPT options, Octave `rand` stream |
| 3 | Octave `fminunc` | scipy BFGS stand-in | `pydyn/fminunc.py`, port of Octave 8.4 `fminunc.m` (double-dogleg trust region, `cholupdate`, forward differences) |
| 4 | `csminwel1.m` | ported | unchanged |
| 5 | `newrat.m` | ported | unchanged |
| 6 | `mode_compute=6` Monte-Carlo based | refused | refused |
| 7 | Octave `fminsearch` | ported | unchanged |
| 8 | Dynare `simplex_optimization_routine.m` | scipy Nelder-Mead stand-in | `pydyn/simplex.py` (existing port), wired with Dynare's `n0`/function count bookkeeping |
| 9 | `cmaes.m` v3.56 | scipy differential evolution stand-in | `pydyn/cmaes.py`, draws `randn(N,1)` per offspring from `Results.rng` (the Octave-compatible normal stream), exactly as `cmaes.m` |
| 10 | `simpsa.m` | refused | refused |
| 11, 12, 13 | `lsqnonlin`, `cmaes` variants, `fminsearch` least-squares forms | refused | refused |
| 101 | `solvopt.m` | refused | refused |
| 102 | `simulated annealing` + fminsearch | refused | refused |
| `osr` `opt_algo=1` | `fmincon` | scipy SLSQP stand-in | unchanged stand-in |
| `osr` `opt_algo=3` | `fminunc` | stand-in | `pydyn/fminunc.py` |
| `osr` `opt_algo=4` | `csminwel1` | ported | unchanged |
| `osr` `opt_algo=7` | `fminsearch` | ported | unchanged |
| `osr` `opt_algo=8` | simplex | stand-in | `pydyn/simplex.py` |
| `osr` `opt_algo=9` | `cmaes` | stand-in | `pydyn/cmaes.py`, stream shared with the run |

Dynare options of the ported optimisers are honoured or refused (`optim` options unknown to a routine raise
`NotImplementedError`, except `FiniteDifferenceType` for `fminunc`, which Octave's `optimset` itself ignores with a
warning). `CMAESResume=1` is refused (it needs files).

## Ported from where

* `pydyn/fminunc.py`: Octave 8.4 `scripts/optimization/fminunc.m` (GPL-3.0-or-later), with Dynare's options (`MaxFunEvals`
  100000, `TolFun` 1e-8, `TolX` 1e-6) and `cholupdate` after the library routine.
* `pydyn/cmaes.py`: Dynare 7.2 `matlab/optimization/cmaes.m` (Hansen, GPL-2.0-or-later), with `options_.cmaes` (TolFun/TolX
  1e-7, `H0 = 0.2 (ub - lb)`, 0.01 for infinite bounds, mode 9 returns BESTEVER; exit flags 1/2/-1; `funcCount =
  out.evals + 1`), `EvalParallel=no`, `StopOnWarnings=yes`, boundary handling, stagnation and final `xmean` evaluation, and
  `mod` as Octave's float `mod`.
* `pydyn/lapack_ref.py`: reference LAPACK 3.12 `dsyev('V','U')` (`dsytd2`, `dorgtr`, `dsteqr`, `dlaev2`, `dlartg`, `dlasr`),
  because Octave's `eig` of a symmetric matrix is that routine and CMA-ES samples through the eigenvector matrix, so the
  eigenvector signs matter. Bitwise equal to Octave on 300 random symmetric matrices; scipy's OpenBLAS-backed `eigh` differed
  on 2 of 300.
* `pydyn/refblas.py`: `gemv`, `gemm`, `norm` and `sum` in the summation order of the reference BLAS that Octave 8.4 links
  here, without fused multiply-adds. Used by `cmaes.py` only.

## Deliberate deviations

* `osr` `opt_algo=1` and `mode_compute=1` use scipy SLSQP, which warns "not a port". Octave runs `fmincon` of the optim package
  (sqp/active set, or `lm_feasible` when `analytic_derivation` replaces the options); porting it is a separate sub-project.
* Nothing is written or displayed by CMA-ES (Dynare's `cmaes` writes `variablescmaes.mat`, outcmaes files only when asked, and
  those options are refused).

## Evidence for what still does not match

* CMA-ES: with reference-BLAS ordered sums and the reference-LAPACK eigensolver pydyn follows Octave's CMA-ES path for
  `optimizers/fs2000_9`: 202 iterations, 1819 evaluations on both sides, parameters agree to 3e-7 in every iteration (that is the
  size of the likelihood noise). Before the ordering work the run diverged at iteration 29 (189 iterations vs 202). The final
  verdict stays `partial` because the posterior mode differs by 7.6e-8 relative (the likelihood differs at the ulp level, since
  the first-order solution differs at ulp level), amplified by the stopping tests; the tolerance of the comparison for that file
  is 4e-6, and the end-point-dependent rows are "within the allowance" but marked skipped.
* Forward-difference optimisers (`fminunc`, `csminwel`) amplify ulp-level objective differences by about 1e8: pydyn's OSR loss
  differs from Octave's by 7 to 22 ulps (the QZ factorisation differs at ulp level), so end points cannot match to 1e-8 unless
  the objective is bit-identical. The csminwel OSR files show identical diffs at commit 43eda69 (before PRs #23/#24), so they
  were not regressed by those PRs; the files that depended on a stand-in were refused before.
* `osr_obj_corr_algo_3` leaves a residual of 3.3e-8 absolute for this reason.  Verification of this and of `optimizers/fs2000_9` and `fs2000_2` (replay of Octave's values bit exact, objective ulp statistics, noise sensitivity): `docs/OPTIMISERS_VERIFICATION.md`.

## Not done

`mode_compute=1` and `osr opt_algo=1` fmincon (including `lm_feasible` for `analytic_derivation`: `osr_example`,
`osr_objective_correctness_anal_deriv`), `simpsa` (10), `solvopt` (101), 6, 11-13, 102.
`exist('fminunc','file')` and friends in the MATLAB interpreter would unlock `optimizers/fs2000_1/_3/_7`; it is a shared-file
change (`pydyn/matlab.py`) that was not made.
