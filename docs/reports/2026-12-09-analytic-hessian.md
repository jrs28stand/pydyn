# Dynare's analytic Hessian (`analytic_Hessian='full'`)

9 December 2026, copy `/home/claude/agent_hess` (git-archive of origin/main ef1a2a63, base commit 59b39db). Jacob's decision of
9 Dec 07:44: port Dynare's second-derivative filters, so that `analytic_derivation` gives Dynare's fully analytic Hessian at the mode
instead of differences of the analytic score.

## Where Dynare uses it

`dynare_estimation_1.m` (lines 267-277): after the optimiser, when `cova_compute` is set and `analytic_derivation` is on (and the
objective is `dsge_likelihood`), `hh` is the fifth output of `dsge_likelihood` called with `analytic_Hessian='full'`; `Variance`,
`posterior_std_at_mode`/`mle_std_at_mode`, the Laplace approximation and the mode file's `hh` come from it.  pydyn's
`Estimation.add_hessian` now does the same (`pydyn.analytic_hessian.full_hessian`), on the default path and in Octave mode.  The score
differences (`Estimation.analytic_hessian`) remain only where the port does not apply, with a warning: `analytic_derivation_mode = -2`
(Dynare there differentiates numerically with `hessian_sparse`, not ported) or a model without the preprocessor's second parameter
derivatives.

## What was ported (`pydyn/analytic_hessian.py`, new)

Statement for statement from Dynare 7.2, with Octave's operations in Octave mode (the dispatchers of
`pydyn/analytic_derivation_octave.py`, which now also run the same code with numpy/scipy on the default path):

* `get_perturbation_params_derivs.m` with `d2flag` (order 1, mode 0): the static second derivatives (`build_two_dim_hessian`), the
  preprocessor's `g1p`/`rpp` of the static model and `g1pp`/`g2p` of the dynamic model (`params_derivs.json`,
  `static_params_derivs.json`, compiled like the first-order ones), `d2ys` (including the `gam` term), `d2g1` (parts 1 to 5: `g3`
  unfolded as `unfold_g3`, Octave's sparse products as ordered sums), `d2Sigma_e`, the `d2GAM0..3` selections, the `QQ` batches of
  `floor(sqrt(np(np+1)/2))` pages solved by `sylvester3`/`sylvester3a` (the batching matters: `sylvester3a` reruns a whole batch),
  `d2KalmanA`, `d2Om` and `d2Yss`;
* `compute_analytic_derivation_info` with `full_Hess`: `D2T`, `D2Om` restricted to `restrict_var_list`, the column remap for
  measurement-error parameters, `D2Yss`, `D2H` (cross terms of measurement-error standard deviations and correlations) and `D2P`
  (`lyapunov_symm` of the nine-term right-hand side);
* `computeD2Kalman`, the full-Hessian part of `computeDLIK` (`getHesst_ij`, `D2a`) and `kalman_filter_ss.m`; `kalman_filter.m`'s
  `Hess + tril(Hess,-1)'`, `-Hess/2`;
* `univariate_computeDLIK.m` (both `Zflag` branches, notsteady and steady), `univariate_computeDstate.m` with `D2a`/`D2P`,
  `univariate_kalman_filter(_ss).m`, and dsge_likelihood.m's set-up for the univariate filters (diagonal `H`: `D2H_uni`; correlated
  errors: the augmented `D2T`, `D2Yss`, `D2Om`, `D2P`);
* `priordens.m`'s `d2lprior` (`lpdfgbeta`, `lpdfgam`, `lpdfnorm`, `lpdfig1`, `lpdfig2`, `lpdfgweibull`), with Octave's `.^` of a
  vector (`x.*x`, `x.*x.*x`; checked in Octave 8.4: for vectors `.^2` and `.^3` are products, `.^4` and above `pow`; for a scalar
  `^2` is `pow`, which differs from `x*x` in 79 of 100 000 cases).  The same rule fixed `Prior.dlogpdf` for two or more
  inverse-gamma-2 priors (`lpdfig2`'s `x.^2`).

## Dynare bugs on this path

The registry's analytic-derivation ids (README, "`analytic_derivation` (estimation)") concern the derivative inputs and filters, so
each applies to the Hessian too and is handled there the same way (corrected by default, reproduced under
`replicate_dynare_bugs`): `ad-presample-score` (the steady-state filters also add the presample Hessian), `ad-initial-covariance`
(`D2P = D2Om` when `lik_init=2` with `Harvey_scale_factor=0`), `ad-measurement-error-score` (cross second derivatives of calibrated
measurement-error covariances), `ad-calibrated-shock-covariance` (`D2Om` of shock standard deviations without the calibrated
covariances), `ad-univariate-correlation` (the augmented state).  No new id: the README now says the corrections apply to the score
and the full Hessian alike, and the "documented deviation" (score differences instead of the second-derivative filters) is gone from
README, `docs/ANALYTIC_DERIVATION_NOTES.md` and `docs/CAPABILITIES_EVIDENCE.md`.  The corrected Hessian is the derivative of the
corrected score: checked against differences of the score (`ad_me_cal` multivariate and univariate, `ad_me_fixed` with
`Harvey_scale_factor=0`: 3e-11 to 2e-8 relative).

## Results

* Unit level (`tests/test_analytic_derivation.py::test_full_hessian_matches_dynares`): the seven models of `tests/data/ad`
  (fs2000; measurement errors diagonal, correlated, calibrated; multivariate, univariate and augmented-state filters; `lik_init=2`)
  give Octave's `hh` **bit for bit** in Octave mode (the fixture's `*_H`, and an instrumented Octave run dumping every stage:
  `d2ys`, `d2g1`, `d2KalmanA`, `d2Om`, `analytic_deriv_info{8..12}`, `Hess`); on the default path 1.7e-11 to 7.5e-10 relative.
  The first full comparison was already bit-equal, so the stage dumps were not needed for tracing.
* Acceptance: `analytic_derivatives/fs2000_analytic_derivation` wrong (50 match, 4 wrong) -> **match** (54);
  `analytic_derivatives/fs2000_analytic_derivation_diag_H` wrong (41 match, 9 wrong) -> **match** (50).

## Regression check

* Full unit suite (default path: `PYDYN_CKERNEL=1 PYDYN_REQUIRE_KORDER=1`, no `PYDYN_OCTAVE_EXACT`): **4615 passed**, 8 skipped,
  0 failed (15 min 50 s).
* Acceptance rerun (`accept_pydyn.py --jobs 1 --force --only analytic_derivatives/ optimizers/ estimation/ optimal_policy/OSR/`,
  95 tests, compared into the run's own folder) against `/home/claude/sweep_wb/_verdicts.json` (read only): 60 match, 33 excluded
  (out of scope, as in the baseline). Exactly two files changed verdict or matching-row count, the two targets (wrong -> match);
  **nothing worse**. With them the sweep totals become 627 match / 0 partial / 0 refused / 1 wrong (`dennis_1_estim`), as now stated
  in `docs/CAPABILITIES_EVIDENCE.md`; both files are removed from `tools/accept_known.json`.

## Commits (on base 59b39db)

1. 4191854 analytic_derivation_octave: operations dispatched (Octave's in Octave mode, numpy/scipy otherwise), for the analytic Hessian on the default path
2. b545e45 analytic_derivation_octave: fix the Lyapunov dispatcher
3. c278bbf WIP: analytic Hessian (analytic_Hessian='full'): second-order params derivs, compute_analytic_derivation_info full_Hess, computeD2Kalman and the full-Hessian filters, priordens second derivatives
4. 48f2166 Estimation: the Hessian at the mode with analytic_derivation is Dynare's analytic one (analytic_Hessian='full'); score differences only where the port does not cover the model
5. b3cbab2 Tests: Dynare's full analytic Hessian (Octave mode bit for bit, default path to rounding), corrected Hessian = derivative of the corrected score
6. cad5a3b Docs: the full analytic Hessian replaces the documented deviation (README, ANALYTIC_DERIVATION_NOTES, CAPABILITIES_EVIDENCE); the two analytic_derivatives files leave accept_known.json
7. 2fbdbc8 Analytic Hessian: Weibull prior (lpdfgweibull second derivative); test of the prior second derivatives
8. 9ed2df8 priors.dlogpdf: lpdfig2's x.^2 of a vector is x.*x in Octave mode
9. this report
