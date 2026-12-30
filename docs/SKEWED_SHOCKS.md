# Skewed shocks and the pruned skewed Kalman filter

A port of what Dynare 7.2 does with skew normal shocks: `pydyn/skew_normal.py` (the closed skew normal distribution, `matlab/distributions`),
`pydyn/skewed_kalman.py` and `pydyn/_ckernels/csn.c` (filter and smoother, `matlab/kalman`), `pydyn/results_skew.py` (commands).

## Use

```
shocks;
var e; stderr 0.5;
skew e = -0.6;                       // skewness coefficient, between -0.9953 and 0.9953
end;
stoch_simul(order=1, periods=1000);  // draws from the skew normal distribution
estimated_params;
stderr e, 0.5, 0, 5;
skew e, -0.6;                        // initial value, bounds and priors as for the other parameters
end;
estimation(datafile=mydata, kalman_algo=5, smoother);
```

- `M_.Skew_e` holds the coefficients (`i, j, k, value`), `M_.csn` the parameters of the distribution. `set_shock_skew_value`,
  `get_shock_skew_by_name` and `res.model.set_shock_skew("e", -0.6)` change and read them. The shocks have mean zero and the variance of
  `M_.Sigma_e`.
- Skewed shocks must be uncorrelated and without co-skewness. Co-skewness (`skew e, u, v = 1;`) can be declared, but simulations and
  estimation stop, as in Dynare.
- Estimation needs `kalman_algo=5`. Maximum likelihood, all optimisers and samplers, Laplace approximation, posterior moments and IRFs,
  `mode_check`, the smoother, `shock_decomposition` and `calib_smoother` work. Estimated coefficients are in
  `oo_.<...>.shocks_skew`, and in the tables and figures.
- Options: `skewed_kalman_prune_tol` (default 0.01: skewness dimensions whose correlations are smaller are dropped),
  `skewed_kalman_mvnlogcdf`, `skewed_kalman_rank_deficiency_transform`, `lik_init` 1, 2, 4, 5, `presample`, `prefilter`,
  `kalman_tol`, `rescale_prediction_error_covariance`.
- In MATLAB lines: `csn_update_specification`, `csn_mean`, `csn_variance`, `csn_quantile`, `csn_prune_distribution`,
  `csn_statespace_linear_transform`, `rand_multivariate_csn`, `gaussian_log_mvncdf_mendell_elston`.

## Missing observations

Dynare has no skewed filter for them: its likelihood ignores the skewness and its smoother returns NaN. pydyn's filter and smoother handle both, and
**warn once in each run that the result differs from Dynare's on purpose** (`skew-missing-data`).

- The state is closed skew normal, and so is any subset of the observed variables. A period uses the rows of `Z` and `H` of the variables observed
  in it; a period without observations is a prediction only and adds nothing to the likelihood. Nothing is approximated beyond what the
  filter does with complete data: the pruning and the approximation of Mendell and Elston.
- The smoother's backward pass does not use the observations, so only the forward pass changes. Smoothed variables and shocks exist for every
  period; the smoothed measurement error of a missing observation is NaN, as in the ordinary smoother.
- It works in estimation (maximum likelihood and MCMC), `calib_smoother`, `shock_decomposition`, with `skewed_kalman_rank_deficiency_transform`,
  with a series missing throughout, and with periods missing altogether, the first and the last too.
- Checks (`tests/test_skewed_shocks.py`): a one-state model by integration over a grid (likelihood, states, shocks and initial state within
  1e-6 with exact distribution functions; within 0.03 with the approximation, as with complete data); the likelihood and smoother of complete data
  integrated over the missing value (1e-7); with normal shocks the ordinary filter and smoother (1e-10).
- Complete data give the same bits as before, and take the same time. With missing data the filter prunes less, because it learns less: with
  a fifth of 93 observations missing one likelihood takes 8 ms instead of 4 to 5.

## The initial covariance matrix

`lik_init=1`: the stationary covariance in period 0, then a prediction. For `lik_init=2`, `4` and `5` Dynare's matrix belongs to the
prediction for period 1, but its skewed filter predicts once more (`skew-lik-init-double-prediction`). pydyn:

- `lik_init=4`: starts in period 0 from the covariance of the updated state in the steady state of the filter, whose prediction is Dynare's
  matrix. The shocks of period 1 keep their skewness. The initial state (`Init_State`) differs from the ordinary smoother's, which takes
  the matrix of period 1 for period 0 as well.
- `lik_init=2` with `Harvey_scale_factor=0`: starts from the known state; the shocks of period 1 keep their skewness.
- `lik_init=2` otherwise, and `lik_init=5` with unit roots: the state in period 1 is normal with that matrix, without a prediction, and the
  shocks of period 1 count as normal.
- `lik_init=5` without a unit root is `lik_init=1`.

Accuracy with the large variances of `lik_init=2` (default mode): the update uses the Cholesky factor of the covariance matrix of the prediction errors, and the smoothed shocks of period 1
come from the backward recursion. Ireland's model with normal shocks against a calculation in 60 digits: log likelihood within 2e-8 (before 30 December 2026 1.4e-4), smoothed shocks
within 2e-8 (4e-6), like the ordinary filter and smoother; with `Harvey_scale_factor=10000` 1.4e-5 (0.46). `skewed_kalman_mvnlogcdf=mvncdf`, the rank deficiency transform and the
Octave mode keep Dynare's formulas.

## Accuracy and speed

Octave mode is bit-identical with Dynare under Octave 8.4 on Dynare's five test files, but for the posterior density, the chains'
covariance matrix and the harmonic mean (1e-14 relative, computed by code shared with every estimation). The default mode agrees to
about 1e-12 in the likelihood.

One likelihood of Ireland (2004) with 40 observations and the default pruning takes 249 ms in Octave and about 2.5 ms in pydyn.
Dynare's test files, Octave and pydyn (default mode), in seconds: `ireland2004_ml` 814 and 27, `ireland2004_bayes` 366 and 7,
`ireland2004_stoch_simul` 170 and 2. `skewed_kalman_rank_deficiency_transform` is slower (about 45 ms for 93 observations): that step is
not compiled.

The default mode does not use Dynare's formulas as they stand (30 December 2026). Dynare inverts the covariance matrix of all endogenous
variables with `pinv` in every period; with more variables than states and shocks that matrix is singular and the rounding errors grow
over the sample. pydyn works with the joint covariance matrix of the variables and the skewness dimensions, from which the inverse
drops out: the same likelihood, the same approximation of the distribution functions, the same pruning rule. For the model of Smets
and Wouters (40 variables, 230 quarters, three skewed shocks) one likelihood with Dynare's formulas is off by 0.04 log points and moves by
0.03 when the parameters move by one unit in the last place; pydyn's moves by 3e-11, and agreed within 1e-8 per period with a calculation in 60 digits over the 40 quarters compared.
Every period costs a pass through the earlier periods with matrices of the size of the states, instead of a matrix with a row for every
skewness dimension that has not been pruned (700 to 1,600 here): 1.4 -> 0.11 s per likelihood with three skewed shocks, 37 -> 0.17 s
with seven. The smoother gains in the same way (three skewed shocks, 80 quarters: 10 -> 0.34 s; 230 quarters: 4 s).
With 60 quarters the old smoother's states moved by 3e-3 under a change of one unit in the last place, now by 5e-10.
This is the bug [`skew-filter-singular-inverse`](DYNARE_BUGS.md#dynare-bug-skew-filter-singular-inverse): `replicate_dynare_bugs=True` keeps Dynare's formulas.
Octave mode uses them where the matrix is not singular.

## What is refused

- By Dynare and pydyn, with `kalman_algo=5`: `smoother_redux`, `smoothed_state_uncertainty`, `forecast`, `filter_covariance`,
  `filter_decomposition`, `filtered_vars`, `filter_step_ahead`, `heteroskedastic_filter`, `analytic_derivation`, `fast_kalman_filter`,
  the diffuse filter in estimation, `sensitivity`.
- Skewed shocks with another `kalman_algo` in `estimation`, `calib_smoother`, `identification`, `sensitivity`.
- `identification` and `method_of_moments` with an estimated skewness: Dynare stops with a nonconformant-arguments error.
- OccBin with `kalman_algo=5`: Dynare runs the piecewise Kalman filter for normal shocks.

pydyn warns, and gives Dynare's numbers, where Dynare takes no account of the skewness: particle filters (`order>1`), `dsge_var`,
`conditional_likelihood`, `calib_smoother(diffuse_filter)`, `method_of_moments`, theoretical moments at
order 2 and 3, the decision rules at order 3, impulse responses above order 1, `extended_path`.

## Dynare bugs

Corrected by default, with a warning once in each run; `replicate_dynare_bugs=True` gives Dynare's results. The README has a section on each: `skew-missing-data`,
`skew-filter-initial-state`, `skew-lik-init-double-prediction`, `skew-smoother-rounding`, `skew-calib-smoother-stale`,
`skew-overwrite-keeps-skewness`, `skew-mvncdf-columns`, `skew-mvncdf-scaling`.

Not bugs:

- Theoretical moments at orders 2 and 3 and the decision rules at order 3 assume a zero third moment (`E[e^3]`): a missing feature. pydyn gives
  Dynare's numbers and warns.
- `options_.debug=true` stops Dynare's filter (`Gamma_t_t` undefined). pydyn runs.
