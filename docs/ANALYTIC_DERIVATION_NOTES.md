# Estimation `analytic_derivation` (order 1)

## Ported
* `pydyn/analytic_derivation.py` (GPL, after Dynare 7.2 `dsge_likelihood.m`, `compute_analytic_derivation_info`,
  `kalman_filter.m` with `computeDLIK`, `kalman_filter_ss`, `univariate_computeDLIK`/`Dstate` and the augmented-state
  correlated-measurement-error variant, `analytic_derivation_mode`): `score(est, theta, want_opg)` returns the gradient of
  minus the log posterior and, for `newrat`, the OPG Hessian. Parameter derivatives of T, R, ys, Q, H and the initial covariance
  come from `pydyn/params_derivs.py` (order 1) and the Lyapunov derivative (`lik_init=1`).
* `Prior.dlogpdf` (`pydyn/priors.py`): derivatives of `lpdfgbeta`, `lpdfgam`, `lpdfnorm`, `lpdfig1`, `lpdfig2`, `lpdfgweibull`.
* `Estimation.objective_score` (value, code, penalty, gradient, Hessian) with Dynare's failure placeholders; `csminwel(analytic=...)`
  (gradient at the first evaluation, one counted extra evaluation per gradient, as Dynare); `newrat_analytic` (`pydyn/newrat.py`,
  `newrat.m` analytic branch with the OPG Hessian); `mode_compute` 1 (`fmincon` GradObj), 3 (`fminunc` GradObj on),
  4, 5, 101 (`solvopt` with the gradient).
* Restrictions are Dynare's, refused with Dynare's messages (`check_options`/`check_data`): `loglinear`, `endogenous_prior`,
  pruned skewed filter, diffuse filter, `fast_kalman_filter`, `heteroskedastic_filter`, `conditional_likelihood`, DSGE-VAR, `lik_init`
  other than 1 and 2, order above 1, missing data.

## Accuracy against Octave (Dynare 7.2, instrumented `dsge_likelihood`)
* Score: 3e-11 of max|g| over 30 points of an `fs2000` csminwel path with correlated ME (objective to 3e-15 relative); similar for the
  multivariate, univariate (`kalman_algo=2`) and augmented correlated-ME variants (tests/test_analytic_derivation.py, reference
  `tests/data/ad/octave_reference.npz`).
* OPG Hessian: to rounding. Full Hessian (`analytic_Hessian='full'`, what Dynare computes at the mode with `analytic_derivation`):
  `pydyn/analytic_hessian.py`, a port of the second-order parts of `get_perturbation_params_derivs.m` (`d2flag`: `d2ys`, `d2g1`, the
  `sylvester3` solves of `d2KalmanA`, `d2Om`, `d2Yss`), of `compute_analytic_derivation_info` (`D2T`, `D2Om`, `D2Yss`, `D2H`, `D2P`), of
  `computeD2Kalman`/`computeDLIK` (`getHesst_ij`) and `kalman_filter_ss.m`, of the univariate filters with their second derivatives and the
  augmented-state set-up, and of the second derivatives of `priordens.m`. In Octave mode it is Octave's bit for bit (7 models of
  `tests/data/ad`); on the default path it agrees to 1e-9 relative. Where pydyn corrects Dynare's derivative inputs (README) the corrected
  Hessian is the derivative of the corrected score (checked against differences of the score). Where the port does not apply
  (`analytic_derivation_mode = -2`, a Weibull prior, no second parameter derivatives from the preprocessor) the Hessian at the mode is the
  Richardson difference of the analytic score, with a warning.

## Optimiser behaviour
* Replays of Octave's traces: `csminwel` (4), `solvopt` (101), `fminunc` (3), `fmincon` (1) and the first `newrat` iteration
  follow the same points until rounding noise of the objective (about 10 ulp, not bitwise equal to Octave's) moves a line-search decision;
  then the end point differs by the optimiser tolerance. Weakly identified ML problems with a boundary (stderr near 0 gives +Inf) diverge early:
  `analytic_derivatives/fs2000_analytic_derivation` (first divergence at evaluation 35, the better end point is pydyn's).
* When the Hessian at the mode is not positive definite and `analytic_derivation` is set, Dynare takes the complex inverse
  (`inv_hessian_complex`); pydyn does the same (`Variance` tainted, real `std` values).
* `fs2000_analytic_derivation_newrat` times out in Dynare itself; `optimizers/fs2000_5` (newrat Hessian=2) and
  `fs2000_4_with_optim` (InitialInverseHessian format) are refused for unrelated reasons.

## Dynare bugs corrected (reproduced with `replicate_dynare_bugs=True`)
See README "Dynare bugs pydyn corrects". Not reachable from pydyn and not ported: the multivariate `Zflag` `DF = Z*DP*Z'` (occbin/skewed paths).
The Weibull derivative returns NaN in a corner of Dynare; pydyn returns the limit.
