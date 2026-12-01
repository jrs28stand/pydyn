# Optimisers: what is ported, what is not (pydyn vs Dynare 7.2 under Octave 8.4)

## Inventory

| Dynare value | Dynare routine | pydyn before | pydyn after |
|---|---|---|---|
| `mode_compute=1` | `fmincon` (optim package) | scipy SLSQP stand-in (warns) | `pydyn/fmincon.py`, port of optim 1.6.2 `fmincon` as Octave runs it (see below); `analytic_derivation` (the analytic score of the likelihood) is refused |
| 2 | `simulated_annealing.m` (Dynare) | refused | `pydyn/simulated_annealing.py` (already used by the PAC code), now wired, SAOPT options, Octave `rand` stream |
| 3 | Octave `fminunc` | scipy BFGS stand-in | `pydyn/fminunc.py`, port of Octave 8.4 `fminunc.m` (double-dogleg trust region, `cholupdate`, forward differences) |
| 4 | `csminwel1.m` | ported | unchanged |
| 5 | `newrat.m` | ported | unchanged |
| 6 | `mode_compute=6` Monte-Carlo based | refused | refused |
| 7 | Octave `fminsearch` | ported | unchanged |
| 8 | Dynare `simplex_optimization_routine.m` | scipy Nelder-Mead stand-in | `pydyn/simplex.py` (existing port), wired with Dynare's `n0`/function count bookkeeping |
| 9 | `cmaes.m` v3.56 | scipy differential evolution stand-in | `pydyn/cmaes.py`, draws `randn(N,1)` per offspring from `Results.rng` (the Octave-compatible normal stream), exactly as `cmaes.m` |
| 10 | `simpsa.m` | refused | `pydyn/simpsa.py`, port of Dynare's `simpsa.m`/`simpsaset`/`simpsaget`, uniforms from the Octave stream in Octave's order and shape |
| 11, 12, 13 | `lsqnonlin`, `cmaes` variants, `fminsearch` least-squares forms | refused | refused |
| 101 | `solvopt.m`, `apprgrdn.m` | refused | `pydyn/solvopt.py` (unconstrained, as Dynare calls it); with `analytic_derivation` refused |
| 102 | `simulated annealing` + fminsearch | refused | refused |
| `osr` `opt_algo=1` | `fmincon` | scipy SLSQP stand-in | `pydyn/fmincon.py` (active-set `sqp`, or `lm_feasible` with the analytic gradient) |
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
* `pydyn/fmincon.py`: optim 1.6.2 `fmincon.m` and its private helpers (`__octave_sqp_wrapper__`, `__lm_feasible__`, `__dfdp__`,
  `__constraints_interface__`, `__process_constraints__`, `__jacobian_constants__`, `cpiv_bard.m`, `gjp.m`), Octave 8.4 core
  `sqp.m` and `qp.m`, and the compiled `__qp__` (reconstructed from its algorithm: null-space active-set method, `glpk` for an
  infeasible start). Dynare's own call builds one object whose options pick the backend: its default options
  (`Algorithm='active-set'`, `TolFun` 1e-8, `TolX` 1e-6, `MaxFunEvals` 100000, `Display` iter) select `octave_sqp`; with
  `analytic_derivation` Dynare replaces the options by `optimset('GradObj','on','TolX',1e-7)`, which selects the default backend
  `lm_feasible` (`TolFun` 1e-6, `MaxIter` 20). Finite differences are central, `diffp` 0.001, `TypicalX` 1e-4, with the real
  bounds, and the `octave_sqp` path costs one extra objective evaluation per gradient call. Bounds are the only constraints
  Dynare and `osr` pass; other constraint arguments are not implemented, and options outside {Algorithm, Display, FinDiffRelStep,
  FinDiffType, MaxIter, TolFun, TolX, TypicalX, GradObj, MaxFunEvals} are refused.
* `pydyn/simpsa.py`: Dynare 7.2 `matlab/optimization/simpsa.m`, `simpsaset.m`, `simpsaget.m` with the `optim` mapping of
  `dynare_minimize_objective.m` (`MaxIter`, `TolFun`, `TolX`, `EndTemperature`, `MaxFunEvals`, `verbosity`; other keys draw
  Dynare's warning). It draws `rand(1)` and `rand(NDIM+1,1)` exactly where `simpsa.m` does, from `OctaveRandom`.
* `pydyn/solvopt.py`: Dynare 7.2 `solvopt.m` and `apprgrdn.m` (Kuntsevich and Kappel's SolvOpt, GPL), with `options_.solveopt`;
  `funcCount = n_f_evals + n_grad_evals`, exit flag `> 0` reported as 1.
* `pydyn/lapack_ref.py`: reference LAPACK 3.12 `dsyev('V','U')` (`dsytd2`, `dorgtr`, `dsteqr`, `dlaev2`, `dlartg`, `dlasr`),
  because Octave's `eig` of a symmetric matrix is that routine and CMA-ES samples through the eigenvector matrix, so the
  eigenvector signs matter. Bitwise equal to Octave on 300 random symmetric matrices; scipy's OpenBLAS-backed `eigh` differed
  on 2 of 300.
* `pydyn/refblas.py`: `gemv`, `gemm`, `norm` and `sum` in the summation order of the reference BLAS that Octave 8.4 links
  here, without fused multiply-adds. Used by `cmaes.py`, `fmincon.py` and `simpsa.py`.
  `lapack_ref.py` also holds the reference `dpotrf2`/`dpotri`, `dgelq2`/`dorgl2` and `dgebd2`/`dlarfg` pieces that fix the bits
  of `chol`, `chol2inv` and the null space (`dgesvd` row space) used by the QP solver; `exp`/`log` are glibc's (`math`), not numpy's.

## Deliberate deviations

* `fmincon` has a scipy path only behind an explicit option: none; the SLSQP stand-in is gone. `mode_compute='scipy'` (pydyn's own
  routine, not a Dynare algorithm) is the only scipy path of the estimation.
* `simpsa` corrects Dynare's stale last-vertex cost after a multiple contraction; `replicate_dynare_bugs=True` reproduces it
  (README, "Dynare bugs pydyn corrects").
* Estimation `analytic_derivation` is not implemented (pydyn has no analytic score of the likelihood): `mode_compute=1` and `101`
  refuse it with a message, the other modes keep ignoring it with a warning as before.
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

## Evidence for fmincon, simpsa, solvopt

* `fmincon`, `octave_sqp` backend, test function with box constraints: pydyn and Octave agree to the last bit in every iterate
  (22 iterations, 46 evaluations, `cvg` 2); `lm_feasible` with and without an analytic gradient the same (`cvg` 0, 20 iterations,
  25 evaluations). The pieces were compared one by one against Octave: `qp` output on random problems, the `glpk` start (a box
  gives `min(max(0, lb), ub)`, checked on 300 random boxes), the `dgesvd` null space (400 matrices), `chol`/`chol2inv`.
* `osr_example`: the third `osr` call (`opt_algo=1`) agrees with Octave to about 1e-14 in the parameters.
* `optimizers/fs2000_1`, first estimation (`mode_compute=1`): 27 iterations on both sides, mode agreeing to 3e-9 relative; the
  remainder is the ulp-level noise of the likelihood (about 1e-12) and, in `lm_feasible`, Octave's use of `dgeev` on a matrix that
  is symmetric only up to rounding.
* `simpsa`: with `replicate_dynare_bugs=True` and `OctaveRandom(0)` against `rand('state',0)` on a four-parameter test function the
  trace of 842 evaluations, the end point and the exit flag (1) are bitwise those of Dynare's `simpsa.m` under Octave 8.4.
* `solvopt`: 829 evaluations (numerical gradient) and the barrier-function runs with numerical and analytic gradients are bitwise
  those of Octave.
* `optimizers/fs2000_10` and `fs2000_101` do not match for a reason in the reference run: the reference objective is not a function
  of the parameters alone. In the traced reference run (the same `simpsa.m` with a log line in `CALCULATE_COST`) the 7th evaluation,
  `x = (0.035449, 0.008862, 0.356, 0.129, 0.51127472136860852, 0.01)`, returns 143179.74 inside the run (and again on every
  re-evaluation in that process), while the same point evaluated alone by Dynare/Octave gives -1120.1250353 (the value pydyn
  returns). In the `solvopt` run the two evaluations at `del = 0.01 -/+ 2e-10` return 44932.6 and 157281.9 against -987.54 alone.
  The Octave run also prints `matrix singular to machine precision, rcond = 7e-19` from `dyn_first_order_solver` (the
  `ghu = -A_\fu` solve) at such points. pydyn's evaluations at the same points agree with Octave's stand-alone values; the
  traces visit the same points: with `replicate_dynare_bugs` the points of the first 632 `simpsa` evaluations are identical to the
  last bit (the objective differs by 1e-11 at ordinary points, by up to 1e-2 where a standard deviation is 1e7, and by the
  values above at the singular ones); the first different point follows evaluation 629, where Octave returns 19862.29 and pydyn
  -1080.39 for `psi = 0.9369`. Octave's end point (log density 1207.17, 4003 iterations) is worse than pydyn's (1210.66, 4003
  iterations without the bug; 1208.22 and 3349 iterations with it). In the `solvopt` run (`mode_compute=101`, nine parameters)
  pydyn ends with exit flag -11 after 1728 evaluations at a mode that agrees with Octave's to 7e-6 relative (Octave: normal
  termination, 88 iterations, 341 evaluations). No port of the optimiser can follow the reference's objective there.

## Not done

`mode_compute` 6, 11-13 and 102; `osr` with `opt_algo=101`; the analytic score of the likelihood (estimation
`analytic_derivation`), which would unlock `optimizers/fs2000_1`/`_3`/`_101` second estimations and the `analytic_derivatives` files.
`exist('fminunc','file')` and friends answer 2 through `LiveInterp.reference_mfiles` (`pydyn/results.py`, `pydyn/matlab.py`).
