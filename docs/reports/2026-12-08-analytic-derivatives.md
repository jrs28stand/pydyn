# Octave-exact analytic derivatives (order 1) and the analytic-gradient files

8 December 2026, copy `/home/claude/agent_inv` (follow-up to `2026-12-08-quantiles-dsgevar-dennis.md`, approved by Jacob 17:43).

## What was ported

`pydyn/analytic_derivation_octave.py` (new), used in Octave mode (`PYDYN_OCTAVE_EXACT=1`) whenever the model qualifies
(order 1, `analytic_derivation_mode` 0, lags and leads present, no `varexo_det`, the preprocessor wrote the parameter
derivatives); otherwise the existing routines (`params_derivs.py`, `analytic_derivation.py`: the same derivatives up to
rounding) are used, as on the default path.  Statement for statement, with Octave's operators:

* **`get_perturbation_params_derivs.m`** (order 1, mode 0, no `d2flag`): `rp_static` and `g1p` are the preprocessor's own
  expressions (`static_params_derivs.json`, `params_derivs.json`, compiled like the model's other generated functions and
  evaluated on scalars; Dynare 7.2 writes these files with a missing comma after each temporary-term list and with empty
  elements where a group has none: both repaired); `dys = -g1_static\rp_static` with Octave's sparse solver (UMFPACK / banded /
  triangular, `reflapack.sparse_mldivide`); the second part of `dg1` as Octave's full-times-sparse product (`g2` in the legacy
  layout of `legacy_dynamic_g2`, sums over the non-zeros of `dyy0` in row order); `A`, `B`, `zx`, `dRHSx`; **`sylvester3`**
  (real Schur form of `ghx`, **Octave 8's `qz`**: `dggbal` 'P', `qr` of B, `dgghrd`, `dhgeqz`, `dggbak`, Q returned
  transposed) and the fixed-point refinement **`sylvester3a`**; `inv(A)`, `dghu`, `dOm`, `dSigma_e` (with
  `M_.Correlation_matrix` as `set_all_parameters` stores it).
* **`compute_analytic_derivation_info`** (dsge_likelihood.m): `DT`, `DOm`, `DYss` on `restrict_var_list`, the zero slices of
  the measurement-error parameters, `DH`, `DP` (Octave's `lyapunov_symm` of `DT*Pstar*T' + T*Pstar*DT' + DOm`, with the
  `Pstar` of the same likelihood evaluation, kept from `_minus_loglik`: `lyapunov_fp` has state between calls).
* **`kalman_filter.m` + `computeDLIK.m`/`computeDKalman`** and `kalman_filter_ss.m` (Dynare halves the score of the
  time-varying part before adding the halved score of the steady-state part: reproduced); **`univariate_kalman_filter.m` +
  `univariate_computeDLIK.m` + `univariate_computeDstate.m`** and `_ss` (diagonal `H`, `H = 0`, and the augmented state of
  correlated measurement errors).  The products are the reference BLAS's (`dgemm`/`dgemv`/`ddot` accumulate every element
  sequentially over the inner index from zero, no FMA), computed for all parameters at once with numpy (`_sq`, checked
  identical to `reflapack.mtimes` on 900 random products): 5-10 times faster than one ctypes call per product.
* **`priordens`**: `lpdfig1`'s `x.^3` is `x.*x.*x` in Octave when two or more inverse-gamma-1 priors make it a vector
  (`elem_xpow`), the C library's `pow` for a scalar (checked in Octave 8.4: 25 563 of 100 000 cubes differ).
* **OSR**: `osr/objective.m` with `analytic_derivation` takes another branch than without: loss `weights(:)'*vx(:)` with
  `vx = Var_y + E_y*E_y'` from `pruned_SS.pruned_state_space_system(..., 1)` (order 1: `Var_y`, `dVar_y` with the entries
  below 1e-12 zeroed, `dE_y`) and gradient `sum(weights(:).*dE_yy(:,jp))`.  Ported (`optimal_policy._osr_analytic_octave`);
  every objective evaluation of an `osr(analytic_derivation)` uses it, as Dynare.

Unit tests: `tests/test_analytic_derivation.py::test_score_is_octaves_bit_for_bit_in_octave_mode` (the 35 points of
`tests/data/ad/octave_reference.npz`: fs2000 with and without measurement errors, correlated errors, multivariate and
univariate filters, `lik_init=2`, calibrated covariances; objective and gradient identical to the last bit),
`tests/test_analytic_derivation_octave.py` (OSR loss and gradient at five points of Octave's path, fixture logged in
`osr/objective.m`; the JSON repair; cmaes's first draw; `ispd`).

## Method and what the call-by-call comparison found

Octave runs with `dsge_likelihood.m` patched to log `xparam1`, `fval` and `DLIK` of every analytic evaluation
(`osr/objective.m`: `x`, `loss`, `df`; `cmaes.m`: every fitness evaluation; `csminwel1.m`: every line search; `rand`/`randn`
shadowed to log every draw), pydyn with `Estimation.objective`/`objective_score` (and `_OSRProblem`) wrapped; the sequences
aligned by parameter vector and compared to the last bit.

| file | calls compared | first divergence after the port | cause, fix |
|---|---|---|---|
| optimizers/fs2000_3 | 331 | none (Octave's 332nd call is the `analytic_Hessian='full'` evaluation at the mode) | - |
| optimal_policy/OSR/osr_objective_correctness_anal_deriv | 608 | call 1: pydyn fell back to the general routines | the OSR model's params-derivs JSON has empty elements (`[], ,`): repaired |
| analytic_derivatives/fs2000_analytic_derivation_diag_H | 600 | estimation 2 started at the initial values | **`mode_file` with `mode_compute` > 0 was ignored** (pydyn read it only for `mode_compute=0`); Dynare's `check_mode_file` sets the optimiser's start: fixed (also the partial match of a file for another parameter list) |
| same | | estimation 11 (`mode_compute=9`) refused | pydyn refused a finite objective above 1e12 at the initial values (a prior density near 0: 2.4e23); Dynare goes on: fixed |
| same | | estimation 14, first csminwel cliff | `cmaes.m` draws `definput.xstart = rand(10,1)` before anything else; pydyn's port did not, so the uniform stream (csminwel's `Hcliff`) was 10 numbers behind: fixed |
| same | | rows `dr.*` (1.44 abs) | with `frequentist_smoother=false` no classical smoother runs, so Dynare's `oo_.dr` is still the one from before `estimation` (the calibration); pydyn stored the rules at the mode: fixed |
| analytic_derivatives/fs2000_analytic_derivation | 267 | cmaes evaluation 1667 (`corr e_a, e_m` at its bound -1) | `ispd` used numpy's Cholesky: at a correlation of exactly -1 the covariance matrix is singular and whether `chol` succeeds depends on the last bit; Octave's `dpotrf` (upper) fails (info 43, objective Inf), numpy's succeeded: `ispd` now uses Octave's chol in Octave mode |

After these, every analytic evaluation of the five files agrees with Octave to the last bit (objective, gradient, parameter
vector), except Octave's evaluations with `analytic_Hessian='full'` (one per estimation, at the mode), which pydyn does not
make: it differentiates the analytic score numerically instead (Jacob's decision: the second-derivative filters are not
ported).

## Targets

| file | baseline | now | remaining rows |
|---|---|---|---|
| optimizers/fs2000_3 | wrong (36 match, 87 wrong) | **match** (123) | - |
| optimizers/fs2000_101 | partial (61 match, 62 skipped) | **match** (123) | - |
| optimal_policy/OSR/osr_objective_correctness_anal_deriv | wrong (14 match, 20 wrong) | **match** (34) | - |
| analytic_derivatives/fs2000_analytic_derivation | wrong (15 match, 39 wrong) | wrong (50 match, **4 wrong**) | `posterior.optimization.Variance`, three `posterior_std_at_mode` rows |
| analytic_derivatives/fs2000_analytic_derivation_diag_H | wrong (23 match, 18 wrong, 9 skipped) | wrong (41 match, **9 wrong**) | `Variance`, `mle_std_at_mode`/`posterior_std_at_mode` rows |

**The remaining rows: proven cause.** They are all functions of the Hessian at the mode, and the modes are identical to the
last bit.  Dynare computes that Hessian with `analytic_Hessian='full'` (`dynare_estimation_1.m` line 269: second derivatives
of the solution, `computeD2Kalman`), the only evaluations of the call logs pydyn has no counterpart for (Octave calls 120 and 124
of fs2000_analytic_derivation, seven calls of _diag_H, one after each estimation with a computed mode); pydyn takes central differences of the analytic
score there (`Estimation.analytic_hessian`).  Closing them needs the second-derivative port, which Jacob decided against.

## Regression check

Full acceptance sweep of the copy with all of the above (21:13-23:00, resumed without `--force` after the 22:21 restart;
compared into its own folder).  Against the first sweep of this copy (items 1-3 only, `agent_inv_runs/full`): exactly five
files changed, all improved (fs2000_3 and fs2000_101 to match, the OSR file to match, fs2000_analytic_derivation from timeout
to 50 matching rows, _diag_H from 23 to 41 matching rows); no other file changed verdict or matching-row count, the files
with `mode_file`, `mode_compute=9` and estimated correlations included.

Against `/home/claude/sweep_wb/_verdicts.json` (read only; rewritten at 22:44 from a newer main line): 623 match vs 617; the
ten changed files are the eight targets of items 1-4 (better) and `optimal_policy/Ramsey/Ramsey_Example_estimation` (match ->
partial), `optimal_policy/Ramsey/ramsey_ex_aux` (match -> wrong).  Those two are not affected by this work: they had the same
verdicts and rows in this copy's first sweep (19:00, before any of the analytic-derivative changes) and were partial/wrong in
the baseline of that time; the new baseline's main line fixed them after this copy was taken (base 204bce0).

## Unit tests

Full suite once at the end, default path (`PYDYN_CKERNEL=1 PYDYN_REQUIRE_KORDER=1`, no `PYDYN_OCTAVE_EXACT`): 4502 passed,
8 skipped, 2 failed, both tests that pinned the old behaviour, updated: `test_estimation.py::test_mode_compute_choices`
asserted that CMA-ES leaves the uniform stream alone (it now draws cmaes.m's `rand(10,1)`: exactly 10 numbers, asserted), and
`test_initial_states.py::test_models_without_the_option_are_bit_identical_to_before_the_port` compares an Octave-mode slice
chain with a baseline made before item 1 (Octave's prior quantiles move the `prior_trunc` bounds in the last bits; with the
old bounds the gate is bit-identical: the test now uses them, the quantiles are tested in `test_octave_specfun.py`).  Both pass.


## Commits (`git log b3245cb~2..`)

1. 9acbe3c Octave-exact analytic derivatives (get_perturbation_params_derivs order 1, sylvester3/qz, derivative Kalman
   filters, priordens cube, OSR analytic objective) + test (committed as WIP during the server restarts).
2. 38411ea Batched reference-BLAS products in the derivative filters (same bits, 5-10x faster) (WIP title).
3. 36f805d Params-derivs JSON: empty elements.
4. b61216f cmaes: `rand(10,1)` of `definput.xstart`.
5. fd881aa Estimation: `mode_file` start point with `mode_compute` > 0; `oo_.dr` kept with `frequentist_smoother=false`.
6. 5c55d0f Estimation: `ispd` with Octave's chol; finite objective above 1e12 not refused.
7. d75b515 Tests.
8. a5c235f Estimation: partial `mode_file` match (check_mode_file.m) with `mode_compute` > 0.
9. c24b5a8 / later: this report; the two tests updated for the intended changes.
