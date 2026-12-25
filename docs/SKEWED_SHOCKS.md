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

## Accuracy and speed

Octave mode is bit-identical with Dynare under Octave 8.4 on Dynare's five test files, but for the posterior density, the chains'
covariance matrix and the harmonic mean (1e-14 relative, computed by code shared with every estimation). The default mode agrees to
about 1e-12 in the likelihood.

One likelihood of Ireland (2004) with 40 observations and the default pruning takes 249 ms in Octave and about 2.5 ms in pydyn.
Dynare's test files, Octave and pydyn (default mode), in seconds: `ireland2004_ml` 814 and 27, `ireland2004_bayes` 366 and 7,
`ireland2004_stoch_simul` 170 and 2. `skewed_kalman_rank_deficiency_transform` is slower (about 45 ms for 93 observations): that step is
not compiled.

## What is refused

- By Dynare and pydyn, with `kalman_algo=5`: `smoother_redux`, `smoothed_state_uncertainty`, `forecast`, `filter_covariance`,
  `filter_decomposition`, `filtered_vars`, `filter_step_ahead`, `heteroskedastic_filter`, `analytic_derivation`, `fast_kalman_filter`,
  the diffuse filter in estimation, `sensitivity`.
- Skewed shocks with another `kalman_algo` in `estimation`, `calib_smoother`, `identification`, `sensitivity`.
- `identification` and `method_of_moments` with an estimated skewness: Dynare stops with a nonconformant-arguments error.
- OccBin with `kalman_algo=5`: Dynare runs the piecewise Kalman filter for normal shocks.

pydyn warns, and gives Dynare's numbers, where Dynare takes no account of the skewness: particle filters (`order>1`), `dsge_var`,
`conditional_likelihood`, missing observations, `calib_smoother(diffuse_filter)`, `method_of_moments`, theoretical moments at
order 2 and 3, the decision rules at order 3, impulse responses above order 1, `extended_path`.

## Places where Dynare 7.2 looks wrong

No ruling has been given on these, so **both modes do as Dynare**. The first six have a corrected version: a key taken out of `AS_DYNARE`
in `pydyn/skewed_kalman.py` or `pydyn/skew_normal.py` gives it to the default mode.

| Key | Dynare 7.2 |
|---|---|
| `smoother_rounding` | The smoother's `pinv` has a tolerance at rounding level and inverts singular values that are rounding errors; pruning looks at correlations with variables whose variance is zero but for rounding (observed variables). Smoothed shocks are off by up to 0.02 in 10 of 93 periods of the Ireland model. The corrected version (tolerance 1e-10) gives the same values in both arithmetics |
| `calib_smoother_csn_not_updated` | `calib_smoother` does not compute `M_.csn`: it stops without an earlier estimation or simulation, or uses the distribution of an earlier calibration |
| `filter_initial_state_positions` | The likelihood puts `filter_initial_state` at the positions of the restricted state vector, but this filter uses the full one |
| `missing_data_gaussian` | With a missing observation the likelihood is the Gaussian one, without a word; the smoother returns NaN. Corrected: an error |
| `mvncdf_filter_columns` | With `skewed_kalman_mvnlogcdf='mvncdf'` the filter passes columns, which Octave's package takes for univariate points: every draw with two skewness dimensions is rejected |
| `mvncdf_trace_scaling` | A bug of Octave's package statistics 1.6.3: `mvncdf` divides by the trace instead of the products of standard deviations, so probabilities with three and more dimensions are wrong |
| no key | `lik_init=2` and `4`: the initial covariance matrix is a prediction for period 1, but this filter predicts once more. Without any skewness `kalman_algo=5` and `1` then give different likelihoods |
| no key | `shocks(overwrite)` keeps `M_.Skew_e` |
| no key | Theoretical moments at order 2 and 3 and the rules at order 3 assume a zero third moment (`E[e^3]`) |
| no key | `options_.debug=true` stops in the filter (`Gamma_t_t` undefined). pydyn runs |
