# Nonlinear filters (estimation at order 2 and above)

`estimation(order=2, filter_algorithm=...)`: what each filter does in pydyn, which one to use, missing observations, mixed
frequencies, and the evidence. Code: `pydyn/nonlinear_filters_corrected.py` (the default filters), `pydyn/nonlinear_filters.py`
(`sis`, and Dynare 7.2's versions, run with `replicate_dynare_bugs`). Tests: `tests/test_nonlinear_missing.py` (references in
`tests/nlf_reference.py`, which shares no code with the filters), `tests/test_nonlinear_estimation.py` (Dynare 7.2 reproduced).

"Measured" below means computed in this work on 22 December 2026, on random models with the stated dimensions; it is not a
statement about every model.

## Which filter to use

| Situation | Use | Why |
|---|---|---|
| Mild curvature, many evaluations (mode finding, first look) | `nlkf` | about 0.02 s per likelihood; no random numbers. With many states and shocks see [the warning below](#nlkf-large-models) |
| Any curvature, moderate cost | `gf` with `distribution_approximation=montecarlo` | within 1.1 log points of the reference in every case measured (differences between parameter vectors: 1.6) |
| Final results, strong curvature, checks of the two above | `sis` or `apf`, 20,000 particles or more | consistent: the error vanishes with the number of particles |
| Small measurement errors (10% of the standard deviation or less) | `apf`, or `cpf` with `cpf_weights=murrayjonesparslow` | `sis` needs very many particles |
| Long runs of empty periods (several months or more) | `sis`, `apf` | the Gaussian filters lose variance, see below |
| `gf` or `gmf` with their default sigma points | only if the model is almost linear | the filtered covariance collapses, see below |

Errors in log points against the reference particle filter (100,000 particles, 4 runs; its standard error is 0.1 to 0.5). Models with 2, 5 and
4 states, 2, 3 and 2 shocks, 2, 3 and 2 observables; 60 periods; measurement errors 30% of the standard deviation. "Curvature": size of the
quadratic terms relative to the linear ones for movements of one standard deviation. First number: largest absolute error of the
log likelihood over the three models. Second: largest absolute error in the DIFFERENCE between a base parameter vector and three others
(shocks +12%, persistence x0.96, curvature x1.4), which is what estimation uses. The simulation filters' figures are averages of 3 runs and contain
their Monte Carlo noise. "Gaps": 25% of the values missing at random, 13 empty periods (12 in a row), one series starting late.

| Filter | 0.03 complete | 0.03 gaps | 0.1 complete | 0.1 gaps | 0.3 complete | 0.3 gaps |
|---|---|---|---|---|---|---|
| Kalman filter on the linear part | 0.3 / 0.2 | 0.8 / 0.5 | 7.2 / 1.1 | 1.6 / 2.2 | 89 / 9.9 | 46 / 6.3 |
| `nlkf` (unscented) | 0.3 / 0.2 | 0.5 / 0.2 | 1.0 / 0.9 | 0.9 / 0.7 | 8.5 / 8.7 | 3.2 / 4.4 |
| `gf`, `distribution_approximation=montecarlo`, 20,000 draws | 0.2 / 0.2 | 0.2 / 0.1 | 0.3 / 0.2 | 0.6 / 0.3 | 0.2 / 1.6 | 1.0 / 0.7 |
| `gf`, default sigma points | 0.5 / 0.6 | 0.2 / 0.3 | 4.1 / 3.7 | 2.7 / 1.6 | 74 / NaN | 25 / 7.7 |
| `sis`, 20,000 | 0.1 / 0.5 | 0.3 / 0.4 | 0.6 / 0.8 | 0.3 / 0.9 | 1.5 / 1.5 | 0.4 / 0.6 |
| `apf`, 20,000 | 0.6 / 0.6 | 0.1 / 0.3 | 0.2 / 0.3 | 0.2 / 0.3 | 1.7 / 2.1 | 0.4 / 0.6 |
| `cpf`, `amisanotristani` (default), 2,000 | 1.4 / 1.6 | 0.4 / 0.8 | 1.8 / 1.6 | 1.4 / 0.6 | 5.2 / 1.8 | 1.4 / 0.9 |
| `cpf`, `murrayjonesparslow`, 2,000 | 1.1 / 1.6 | 0.6 / 0.9 | 0.7 / 1.7 | 0.6 / 1.3 | 1.8 / 1.8 | 0.8 / 1.1 |
| Dynare 7.2 `gf` | 152 / 43 | refused | 144 / 20.0 | refused | 112 / 19.5 | refused |
| Dynare 7.2 `nlkf` | 33 / 2.7 | refused | 33 / 5.4 | refused | 69 / 12.6 | refused |

Cost, seconds per likelihood, 120 periods, one core, 5 states and 3 shocks / 20 states and 7 shocks: `nlkf` 0.02 / 0.03; `gf` with sigma
points 0.05 / 0.08, with 5,000 draws 0.26 / 1.6; `gmf` 0.20 / 0.39; `sis` with 5,000 particles 0.21 / 1.9; `apf` 0.43 / 3.5; `cpf` with
1,000 particles 0.41 / 5.6.

## Known limits

**`gf` and `gmf` with sigma points (their default) collapse.** The filters importance-sample with 2(n+q)+1 nodes. In a linear model all the
weights are equal and the result is exact. In a curved one the weight can fall on one node, the filtered covariance goes to zero, and
the next likelihoods are far off. pydyn emits `SigmaPointCollapseWarning` when one node has more than 95% of the weight in some period, but
the likelihood can be poor without it. The default was not changed, because it is Dynare's; the recommendation is
`distribution_approximation=montecarlo`. The draft merge request !2672 has the same algorithm and the same numbers: its own code, run in Octave on
four curved models, gives errors of -0.4, -9.6, -38.7 and -74.6 for `gf` where `nlkf` gives -0.7, -5.3, -6.4 and -8.6.

**`nlkf` uses a normal density.** It ignores the skewness of the observables, so its error in one sample is proportional to the curvature, with
either sign. Over 12 data sets with 3 states and curvature 0.05 the mean error was -0.44 (standard error 0.24) complete and -0.21 (0.12) with gaps; the Monte Carlo
`gf` had -0.03 (0.08) and -0.02 (0.03).

<a id="nlkf-large-models"></a>
**The default `nlkf` can be far off in large models.** One user's model with 10 observed series gave a log likelihood of -985.1 with the
default sigma points and -916.4 with exact second moments, at order 2. `unscented_kappa = 3 - (states + shocks)` gave -918.2.

The reason is the unscented rule with Dynare's defaults (`alpha` 1, `beta` 2, `kappa` 1). Take `n` = states + shocks and a unit normal `x`.
The rule's variance of `x(i)^2` is `n + 2`; the true value is 2. Its variance of `x(i)*x(j)` is 0; the true value is 1. So squared terms are
overstated more the larger the model, and cross terms are lost. How much this matters depends on which of the two dominates.
The random models in the table above have many cross terms, which hides the problem.

**What to use: `unscented_kappa = 3 - n`.** The points are then `sqrt(3)` standard deviations from the centre however large the model is. The
variance of a square is 4 instead of `n + 2` (2 with `unscented_beta = 0`). A shock or state that does not matter then leaves the likelihood
unchanged. With the default it does change it. In one test model the default gave -110.28 alone, -111.01 with 4 irrelevant shocks added and -115.95
with 16; `3 - n` gave -110.28 each time.

`3 - n` is **not exact** when the added states matter, only closer. Cross terms stay lost. The central weight is negative when `n > 3`, so the
filtered covariance need not be positive definite (the likelihood is then rejected).

```
options_.particle.unscented.kappa = -27;    // in the .mod file, before estimation: 30 states and shocks
```

```python
NonlinearEstimation(model, filter_algorithm="nlkf", unscented_kappa=-27)
NonlinearEstimation(model, filter_algorithm="nlkf", particle_filter_options="'unscented_kappa',-27")
```

Dynare's `particle_filter_options` refuses a negative value. The same points and weights can be written with values that Dynare allows, so the
result also carries over to Dynare:

`unscented_alpha = sqrt(3/(n+1))`, `unscented_beta = 1 + 3/(n+1)`, `unscented_kappa = 1`.

What pydyn does:

- The default stays Dynare's (`unscented_kappa = 1`). With `nlkf`, unscented points, `alpha` and `kappa` at 1 and `n >= 6`, a warning
  (`NlkfSpreadAdvice`) names the value `3 - n` and the equivalent above. `n` counts the state variables and all shocks, also shocks without a variance.
- A negative `unscented_kappa` is accepted. It must be greater than `-n` for `nlkf`. The other filters also draw points over the states or the shocks
  alone, so it must be greater than minus the smaller of the two.
- With `replicate_dynare_bugs=True` there is no warning and `particle_filter_options` refuses a negative value, as Dynare does.
  `options_.particle.unscented.kappa` is not checked by Dynare and is accepted.

To check a large model, compare with `sis`, `apf` or `gf` with `distribution_approximation=montecarlo`.

**Sigma points get the variance of quadratic terms wrong (a property of the rules, not a Dynare bug).** With 2n+1 or 2n nodes the mean of a
quadratic function of a normal vector is exact, but its variance is not. Share of the true variance of the quadratic part captured in one step
(average over the variables and 20 random models; range over models):

| States + shocks | unscented (default) | cubature |
|---|---|---|
| 2 + 2 | 0.92 [0.54, 1.40] | 0.42 [0.18, 0.82] |
| 4 + 2 | 1.02 [0.48, 1.37] | 0.63 [0.27, 0.91] |
| 6 + 3 | 1.01 [0.62, 1.36] | 0.72 [0.43, 1.07] |
| 10 + 4 | 1.06 [0.84, 1.41] | 0.84 [0.61, 1.10] |
| 20 + 7 | 1.07 [0.96, 1.31] | 0.95 [0.85, 1.16] |

Effect on `nlkf`'s log likelihood (80 periods), exact closed-form moments / unscented / cubature:

| States, shocks, observables | curvature 0.1 | curvature 0.3 |
|---|---|---|
| 2, 2, 2 | 0.05 / 0.05 / -0.27 | -3.5 / -3.6 / -5.4 |
| 4, 2, 2 | -2.9 / -3.0 / -2.9 | -8.9 / -13.4 / -10.4 |
| 6, 3, 3 | -0.6 / -0.4 / -0.5 | -4.1 / -7.2 / -5.9 |
| 8, 4, 3 | -2.3 / -2.3 / -2.1 | not run |

At mild curvature the rules' variance error does not matter next to the normal approximation itself; at strong curvature it added 3 to 4.5 log points
to an error of 4 to 9. Changing between the two
rules does not solve the problem.

**The conditional and auxiliary filters look one period ahead.** With small measurement errors and a model whose shocks cannot be recovered
from current observables (the matrix A - BKC, K the regression of the shocks on the observables, has an eigenvalue above 1), the particles of `cpf` can diverge
when they are too few. In a linear model with 5 states, 2 shocks, 3 observables, 10% errors and an eigenvalue of 1.9, 2,000 particles gave an absurd likelihood;
100,000 were within 1.5 of the exact value. `sis` was wrong by thousands of points with 10,000 particles and by 4 or less with 400,000. Check any result with more particles.

**`cpf` weights.** `amisanotristani` (Dynare's default) is exact only in a linear model; `murrayjonesparslow` is unbiased at any order, but its weights
are not bounded: at curvature 1 one run in three diverged. `proposal_approximation=montecarlo` uses N/10 draws per particle; with few draws
(10 to 20) the weights have very heavy tails (one weight of 1,070 in 60,000 runs), so use at least some hundreds, or the sigma points.

**`resampling_method=smooth`** keeps the mean and covariance of the particles but breaks nonlinear dependence between states: at curvature 0.3 with
100,000 particles its error was +1.4 (standard error 0.3) where `kitagawa` had 0.0; the error does not vanish with the number of particles.

**Not available:** pruning with `cpf`, `gf`, `gmf`, `nlkf`; pruning above order 3; a smoother; new random numbers at each evaluation for
particle marginal Metropolis-Hastings (as in Dynare, every evaluation uses the same ones; `particle_seed` changes them).

## Many persistent states: which filters start blind

`sis`, `apf`, `cpf` and the `online` sampler draw their first particles from the unconditional distribution of the states, without looking at the
data. With roots near one that distribution is very wide, and with many observed series hardly any particle is near the first data. The likelihood is
then too low, and more particles help little. This is Dynare's method, so pydyn does the same.

Test model: 21 states with roots 0.985 and 0.99, 12 series, 60 periods, linear, exact value from the Kalman filter. Mean error of the log likelihood over
three seeds, in brackets the part from the first period:

| Filter | Measurement error 1% of the variance | 25% |
|---|---|---|
| `sis`, 2,000 / 20,000 particles | -4,122 (-593) / -2,397 (-534) | -94 (-10) / -31 (-7) |
| `apf`, 2,000 / 20,000 | -3,228 (-375) / -1,430 (-222) | -60 (-8) / -14 (-4) |
| `cpf`, 500 / 2,000 | -55 (-54) / -31 (-31) | -38 (-11) / -14 (-7) |
| `gf`, `nlkf` | 0.0 | 0.0 |
| `enkf` (400 members) | 0.1 | 0.1 |

`sis` and `apf` are wrong in every period here, not only at the start: they draw the shocks without the data too. `online` was not measured; it starts in the same way.

What you can do:

- Use `gf`, `nlkf` or pydyn's `enkf`. They start from the mean and variance of the states, not from single draws. They are approximations if the model is strongly nonlinear.
- With `cpf` and small measurement errors, leave the first period out of the likelihood with `presample = 1`: the other 59 periods were off by 0.2 in total. With large
  measurement errors the effect lasts longer (2.4 points were left after four periods).
- For a model with an occasionally binding constraint, use `obc_filter = 'particle'` (docs/OBC_PARTICLE.md), which has a start of its own.
- Compare the likelihood with 1,000 and 10,000 particles. If it rises by several points, do not trust its level.

## Missing observations (new in pydyn)

NaN in the data file is accepted by `sis`, `apf`, `cpf`, `gf`, `gmf` and `nlkf` at every order, with pruning where it exists (`sis`, `apf`). Dynare
refuses missing observations at order > 1 ("particle filtering does not support missing observations"), and pydyn does too with
`replicate_dynare_bugs`. A run gets one note (`MissingObservationsNote`), which is information, not a fault.

- In each period only the observed rows of the data, of the predicted observables and of H are used. `H[i, i]` is factorised for each pattern of missing
  values, once: with correlated measurement errors the factor of the submatrix is not the submatrix of the factor.
- In a period without observations the distribution of the state moves on with shocks; no weighting, no resampling, and the log likelihood gets exactly 0.
- `apf`: the first-stage density has the dimension and the covariance of the observed rows; there is no first stage in an empty period.
  `cpf`: the proposal uses the observed rows; in an empty period the shocks come from their own distribution.
- `gf` and `gmf` with Monte Carlo draws carry the draws through a run of empty periods instead of fitting a normal distribution in each.
- Without missing values the results are those of the same code without the feature (`sis`, which existed before, is bit-identical).

**Long gaps.** With quadratic effects that accumulate in a persistent state, a normal distribution refitted every period loses variance. Worst case measured:
`s1 = 0.95 s1(-1) + e1`, `s2 = 0.9 s2(-1) + 0.1 s1(-1)^2 + 0.3 e2`; share of the true variance of `s2` after 1, 4, 8 and 12 empty periods:

| | 1 | 4 | 8 | 12 |
|---|---|---|---|---|
| `sis`, `apf` (20,000 particles) | 1.00 | 1.01 | 1.01 | 0.99 |
| `nlkf`, unscented | 1.00 | 1.38 | 0.89 | 0.64 |
| `nlkf`, cubature | 1.00 | 0.90 | 0.48 | 0.33 |
| normal refit with exact moments | 1.00 | 0.74 | 0.35 | 0.23 |

In models without that mechanism the loss was small (0.89 to 1.13 of the true variance at curvature 0.3). `gf` with Monte Carlo draws is protected in
empty periods, not in periods where only an uninformative series is observed.

<a id="options-of-the-linear-case"></a>
## Trends, changing shock variances, the endogenous prior and the initial state (extensions of pydyn)

Dynare has these three options and the `filter_initial_state` block for the Kalman filter only. At order 2 and above Dynare 7.2 stops with `observation_trends` ("particle filtering does not
support trends") and with `heteroskedastic_filter` ("heteroskedastic shocks are only supported with the Kalman filter/smoother"). It ignores
`endogenous_prior` and `filter_initial_state` without a message. (All four were run under Octave.) pydyn honours them with `sis`, `apf`, `cpf`, `gf`, `gmf`, `nlkf`, the ensemble filter `enkf`
and the online sampler. The online sampler honours them at order 1 too, where Dynare ignores all four.

A run says so once, with a `NonlinearExtensionWarning`. With `replicate_dynare_bugs=True` pydyn does as Dynare: it stops with Dynare's message for the
first two, and it ignores the others, with a warning (for the block: Dynare bug [`initial-state-block-ignored`](DYNARE_BUGS.md#dynare-bug-initial-state-block-ignored)). Code: `pydyn/nonlinear_options.py`. Tests: `tests/test_nonlinear_options.py`,
`tests/test_nonlinear_initial_state.py`.

### `observation_trends`

The linear trend is taken out of the data before the filter runs. This is what the Kalman filter does. When a slope depends on an estimated parameter, it is done again
for every parameter vector. Periods count from `first_obs`, as in the linear case. The `prefilter` option stays refused: Dynare stops with it.

### `filter_initial_state`

The block gives the mean of the states before the sample, `E_0(x_0)` in the manual's words. It is not a known state: as with the Kalman filter
(`lik_init = 1` or `2`), the covariance matrix around the mean stays what it is without the block, here that of `nonlinear_filter_initialization` (with `enkf` the unconditional one).

- States that the block does not name keep the mean they have without it. The value of the block is the mean of the whole state, so no constant of second order
  is added to it. With pruning it belongs to the first-order part; the second-order part of a named state starts around 0.
- The online sampler takes the value at the initial parameters for all particles, as it does with the steady state and the variance.
- On a linear model `nlkf` and `gf` give the Kalman filter's likelihood to 1e-11. For every filter, a run on data moved by the path of the initial state equals
  the run without the block.
- `smoother`, `filtered_vars`, `filter_step_ahead` and `forecast` are refused together with the block, as with the three options (the nonlinear filters have none of them).

`lik_init` and `diffuse_filter` have no effect on the likelihood at order 2 and above, in Dynare and in pydyn; pydyn says so. Use `nonlinear_filter_initialization`.
`conditional_likelihood` starts from the state of the block (Dynare: from the steady state, without a message). `dsge_var` has no initial state and refuses the block.

### `heteroskedastic_filter`

Each period has its own covariance matrix of the shocks, from the `heteroskedastic_shocks` block.

- `scales` multiplies the standard deviation of a shock. `values` replaces it. With correlated shocks the correlations are kept. A value of 0 switches a shock off.
- The same shock cannot have a scale and a value in the same period. pydyn stops, as Dynare does.
- Measurement errors keep one covariance matrix. The block accepts structural shocks only, in Dynare too.
- The first period counts, as in pydyn's Kalman filter. Dynare's ignores a changed variance in the very first period: its first prediction uses the
  normal variances ([`heteroskedastic-first-period`](DYNARE_BUGS.md#dynare-bug-heteroskedastic-first-period)).
- The state before the first period always has the distribution that belongs to the normal variances.
- IRFs, theoretical moments and the endogenous prior use the normal variances, as in the linear case.

**What do the agents know?** At order 1 this question has no effect, because the decision rules do not depend on the variances. At order 2 and above they do: people save more when
shocks are larger. The setting `heteroskedastic_expectations` has two values.

| Value | Meaning |
|---|---|
| `normal` (default) | The shocks are larger or smaller, but the agents do not know it. They go on with the decision rules of the normal variances. |
| `permanent` | In every period the agents know the variances of that period and expect them to last for good. The decision rules are solved again for each different set of variances. The steady state is the same; the correction for risk is new. |

With `permanent` the agents are surprised each time the variances change. They never expect a return to normal. Neither value describes agents who know that the change is temporary: that would need the variances to be
part of the model.

```
heteroskedastic_shocks; var e; periods 21:40; scales 3; end;
options_.particle.heteroskedastic_expectations = 'permanent';     // before estimation; leave it out for 'normal'
estimation(order=2, filter_algorithm=apf, heteroskedastic_filter, ...);
```

```python
NonlinearEstimation(model, filter_algorithm="apf", heteroskedastic_filter=True, heteroskedastic_expectations="permanent")
```

<a id="endogenous-prior"></a>
### `endogenous_prior`

This section holds for the Kalman filter (order 1) and for the nonlinear filters. Code: `pydyn/endogenous_prior.py`, `pydyn/pruned_moments.py`. Tests: `tests/test_endogenous_prior.py`,
`tests/test_endogenous_prior_settings.py`.

The prior of Christiano, Trabandt and Walentin (2011) compares the variances of the observed series with those of the model. The difference is weighed with the sampling uncertainty of the
variances, which is estimated from the data (Newey-West, two lags). The variances are not forced to match: parameters whose variances are far from the data get a penalty.

| Setting | Values | Meaning |
|---|---|---|
| `endogenous_prior_observations` | `all` (default), `after_last_gap` | Which observations count when some are missing. |
| `endogenous_prior_finite_sample` | `false` (default), `true` | Compare with the variance to expect in a sample of this length, not with the variance of the model. |
| `endogenous_prior_lags` | `2` (default), a number, `andrews` | Lags of the Newey-West estimate. `andrews` chooses the number by the rule of Andrews (1991) for Bartlett weights. |
| `endogenous_prior_variances` | `solution` (default), `first_order` | Nonlinear filters only: the variances at the order of the solution (orders 2 and 3), or those of the linear solution (any order). |

```
options_.endogenous_prior_finite_sample = true;     // before estimation
options_.endogenous_prior_lags = 'andrews';
options_.particle.endogenous_prior_variances = 'first_order';
estimation(..., endogenous_prior);
```

```python
Estimation(model, endogenous_prior=True, endogenous_prior_finite_sample=True, endogenous_prior_lags=12)
```

Dynare has none of these settings. With `replicate_dynare_bugs=True` any other value than Dynare's is refused.

**Missing observations.** Dynare uses only the periods after the last missing observation. If 2020 is missing, everything before 2021 is lost. It stops if fewer than about ten periods are left.
pydyn uses every observation:

- The variance of a series is taken over the periods in which it is observed. Each series needs at least 10 observations.
- The sampling uncertainty takes only pairs of periods that are both observed.
- A note says once per run how many observations are used and how many Dynare would use.
- With complete data the numbers are Dynare's.
- `after_last_gap` goes back to Dynare's way. It is the default in Octave mode and with `replicate_dynare_bugs`. pydyn then says so if more than a quarter of the sample is lost, and names the series.
- Lags are periods of the model. A quarterly series in a monthly model has no neighbours within two periods, so its autocorrelation is not seen. Choose more lags; the note names such series.

**Finite samples.** The variance of a sample is taken around the mean of the sample. For a persistent series it is far below the variance of the model: an AR(1) with coefficient 0.99 and 120 periods
has 31 percent of it on average. The prior then pulls towards less persistence although nothing is wrong. With `endogenous_prior_finite_sample` the target is the expected variance of a sample with exactly
the observed periods. It is computed from the autocovariances of the model, not simulated. pydyn recommends the setting once per run when the ratio is below 0.7 for a series.

- Random walks are allowed with this setting: the expected variance of a sample is finite although the variance of the model is not. Use `diffuse_filter`, or `nonlinear_filter_initialization=3`, for the filter.
- Refused is what has no value: a second unit root, a seasonal unit root, and (orders 2 and 3) a random walk that has a drift from the higher-order terms or that enters these terms.
- The setting corrects the target. It does not correct the uncertainty of the prior, which stays too small for very persistent series: a normal distribution with a few lags of autocorrelation.
  More lags help.

Penalty at the **true** parameters, an AR(1) with 120 periods, 4000 samples: median, and in brackets the value that one sample in ten exceeds. The right values for a correct normal distribution are 0.2 and 1.4.

| Coefficient | Sample variance / variance | Dynare | finite sample | finite sample, 12 lags | finite sample, `andrews` |
|---|---|---|---|---|---|
| 0.5 | 0.98 | 0.3 (2) | 0.3 (2) | 0.3 (2) | 0.3 (2) |
| 0.9 | 0.85 | 1.6 (19) | 1.0 (9) | 0.5 (7) | 0.5 (7) |
| 0.95 | 0.73 | 5.7 (59) | 1.9 (20) | 0.8 (12) | 0.8 (12) |
| 0.99 | 0.31 | 183 (1328) | 5.3 (68) | 1.9 (34) | 1.6 (34) |

The same with 103 quarters of which the four of 2020 are missing (19 quarters are left after them):

| Coefficient | after the gap (Dynare) | all observations | no gap |
|---|---|---|---|
| 0.5 | 0.8 (10) | 0.3 (3) | 0.3 (3) |
| 0.8 | 4.0 (62) | 0.7 (7) | 0.7 (7) |
| 0.9 | 19 (221) | 1.8 (22) | 1.8 (22) |

**The rest.**

- Several series: the covariance matrix of the sample variances can fail to be positive definite, because Dynare divides the lag terms by the number of periods minus the lag. pydyn then divides all terms by
  the number of periods, which always gives a valid matrix, and says so. If that matrix is singular (a constant series, two identical series), pydyn stops. With `replicate_dynare_bugs` Dynare's matrix is
  used, and a negative determinant stops the run with Dynare's message.
- Above order 3 there is no formula for the variances. pydyn then refuses `solution`.
- The variances are those of the pruned model, also when the filter itself does not prune. With OccBin constraints they are those of the linear model without the constraint.
- Without the finite-sample setting, models with a unit root are refused, as in Dynare.
- `analytic_derivation` is refused, as in Dynare. With `dsge_var` and with OccBin's inversion filter Dynare ignores the prior; pydyn adds it and says so.
- Trends (`observation_trends`) are removed first. Measurement errors count as part of the model's variance. With `heteroskedastic_filter` the normal variances of the shocks are used.
- Cost per evaluation: order 2 about 0.5 ms with 9 states and 3 shocks, order 3 about 7 ms (18 ms with 12 states and 5 shocks).
  The finite-sample setting adds about 0.1 ms at order 1, and about 8 ms at order 3 in a small model with 120 periods.
- Online sampler: the first cloud of parameters comes from the declared prior and is weighted by the endogenous one.

### Forecasts and smoothing

The nonlinear filters have no smoother and no forecast. When one of the three options or the `filter_initial_state` block is there and `smoother`, `filtered_vars`, `filter_step_ahead` or `forecast` is asked for, the run stops
before the mode search. The ensemble filter has a smoother, which honours the options: `NonlinearEstimation(..., filter_algorithm="enkf").smoother(theta)`. Its variables are without the
trend; the trend is in `.trend`.

### Checks

- Linear models with a different covariance matrix in each period, one of them singular, with and without gaps: `nlkf`, `gf` and `gmf` with one component equal the exact Kalman filter to 1e-8. The likelihoods of `sis`, `apf` and `cpf` are
  unbiased within Monte Carlo error.
- A growth model with a spell of three times larger shocks and a trend, 60 periods. With the curvature set to zero, exact value 271.320: `nlkf`, `gf`, `gmf` 271.320; `cpf` 271.33 (standard deviation of a run 0.04), `sis` 271.34 (0.16), `apf` 271.24 (0.18).
  At order 2, an independent particle filter 272.01 (0.08): `sis` 271.88 (0.09), `apf` 271.85 (0.10), `cpf` 271.84 (0.05), `gf` with draws 271.96 (0.04), `nlkf` 271.70, `gf` and `gmf` with sigma points 272.85.
- `permanent` with changed variances in the whole sample equals the estimation of the model with these variances (orders 2, 3, 4; same initial distribution imposed).
- The endogenous prior at order 2 equals the linear one in a linear model. In a curved model the variances agree with a long pruned simulation.
- Expected sample variances at orders 1, 2 and 3, three series with different gaps, with and without a random walk: within 1.4 standard errors of the mean of 240,000 simulated samples (order 1 without unit root: 20,000).
- Octave mode: `endogenous_prior.m` bit for bit in 40 random cases, `dsge_likelihood.m` with the option bit for bit in 16 (complete data, gaps, measurement errors).
- Cost: with two sets of variances the time per likelihood does not change measurably with `normal`; `permanent` adds one solution of the model per different set. Without the options nothing changes, bit for bit.

## Temporal aggregates (mixed frequencies)

**Dropping rows is not enough for a quarterly average of a monthly variable.** NaN says "this variable was not observed this month". A published
quarterly figure is not the value of the third month; putting it there is a misspecified model. Add the aggregate to the model:

```
yq = (y + y(-1) + y(-2))/3;      // in every month: the average of the last three months
```

Declare `yq` in `varobs`, with its value in the third month of each quarter and NaN in the other two. Complete example at order 2:
`examples/mixed_frequency_order2.mod` with `examples/mixed_frequency_data.csv`. The test compares it with a particle filter on the model without `yq` that
carries the last two outputs and averages them itself: 63.22 (standard error 0.05) against 63.18 (0.05); `gf` with draws -0.05, `nlkf` -1.0, default `gf` +1.3.

- A sum or average of levels is linear in the model's variables, so the accumulator adds no approximation at any order. An average of logs, or
  a growth rate of averages, is another definition: write the one the statistical office uses. In a model in logs, `exp` in the accumulator's equation is
  approximated at the order of the solution.
- A stock observed at the end of the quarter needs no accumulator: NaN rows are right.
- A growth rate of quarterly averages needs five lags: `(y+y(-1)+y(-2))/(y(-3)+y(-4)+y(-5))`.
- Each lag is a state variable. The initial covariance of the states can become singular, which Dynare 7.2 rejects and pydyn accepts.

## Verdicts on the draft merge request !2672 of Dynare

https://git.dynare.org/Dynare/dynare/-/merge_requests/2672 (S. Adjemian, head 290f0fc0, a draft: it may change). Every defect below was checked here.

| Item | Applied to pydyn? | What pydyn does | Registry id |
|---|---|---|---|
| `nlkf` predictive density | yes | corrected as in the merge request; H may be singular | `nlkf-predictive-density` |
| `gf` timing | yes | corrected as in the merge request, in square-root form | `gf-measurement-timing`, `gf-weight-floor` (known before) |
| `gmf` timing, component covariances, random resampling, shocks with covariance 2Q | yes | corrected as in the merge request | `gmf-measurement-timing`, `gmf-component-covariances`, `gmf-shock-mixture-variance` |
| `cpf` proposal with fewer shocks than states; exact weights | yes | corrected as in the merge request | `cpf-proposal-state-space`, `cpf-murrayjonesparslow-timing` |
| smooth resampling | yes | corrected; principal components of the correlations, so that units do not matter | `particle-smooth-resampling` |
| `apf` first stage | partly corrected before (`z^2`) | dimension, scale and logarithms added | `particle-apf-student-weights` |
| finiteness check, `nonlinear_filter_initialization=2` | yes | corrected | `particle-initialization-2-finite-check` |
| singular initial covariance (in the code, not in the description) | yes | accepted | `nonlinear-singular-initial-covariance` |
| linear model with `order` > 1 | no: pydyn's solution has the zero terms | equal to the Kalman filter at orders 2 and 3 (test) | |
| `apf`, order 3, pruning: undefined variable | corrected before | | `particle-auxiliary-pruning` |
| order > 3: shocks not passed | corrected before | | `particle-iterate-law-of-motion` |
| initial particles with pruning | yes, differently | see below | `particle-pruned-initial-state` |
| memory leaks and speed of MEX files, online filter, `seed`, tempered filter, auxiliary `cpf` | not defects of these filters, or features Dynare 7.2 does not have | | |

Where pydyn differs from the merge request:

1. **`gf`/`gmf` with sigma points** collapse there as here (above). pydyn warns and recommends draws.
2. **Pruned initial state.** The merge request draws the particles from the ergodic moments of the pruned system (a Lyapunov equation of dimension 3n+2n²+n³ at order 3).
   pydyn only makes the components add up to the initial state. On a 3-state model at order 2 a start from the ergodic distribution (300 periods of
   simulation) changed the log likelihood by -0.03 (curvature 0.1) and -0.15 (0.3), within the noise. Dynare 7.2's start at order 3 (three times the deviation) moved it by 34
   points in the example.
3. **Numerics.** Reduced-rank factors in the merge request use an absolute tolerance that depends on the units of the states; pydyn works on correlations, and updates covariances by QR,
   so no digits are lost with 1% measurement errors.

## Evidence

Exact Kalman likelihood, linear models, 6 combinations of dimensions (up to 5 states; fewer shocks than states, more observables than shocks, correlated measurement errors),
3 data sets each, 120 periods, measurement errors 1%, 10% and 50%, six missing patterns (none, random, empty periods, one series every fourth period, a late start, all together):

- `nlkf` and `gf` (unscented, cubature), `gmf` with one component: largest error 9e-12. `gmf` with its 5 default components: 1.7e-3 (the initial mixture is not normal).
- `gf` with 1,000 draws: up to 1.2.
- `sis`, `apf`, `cpf`: the likelihood estimator is unbiased: mean of exp(error) over 4,000 runs equal to 1 within 1.5 standard errors in every case run with sigma-point proposals, with and without gaps (`sis`, `apf`, `cpf`, systematic and generic resampling). `cpf` with
  `proposal_approximation=montecarlo` gave 0.983 (3.8 standard errors low) in one batch of 1,500 runs; three batches of 5,000 gave 0.996, 60,000 shorter runs 1.007 (0.018): heavy-tailed weights,
  whose sample mean and standard error are unreliable, not a bias we could find. On the model with 2 states and 10% errors, 100 periods: error and
  standard deviation of a run -12.0 (4.9) with 1,000 and -0.7 (1.2) with 10,000 particles (`sis`); -10.4 (5.0) and -0.3 (1.0) (`apf`); 0.01 (0.28) with 200 and
  0.00 (0.03) with 2,000 (`cpf`).

Errors of the log likelihood before the corrections, linear model of 2 states with 10% measurement errors, 120 periods (exact value -343.5): `nlkf` -997, `gmf` -375, `gf` -361 without Dynare's weight floor (`gf-weight-floor`, already corrected here) and -253 with it, as in Dynare 7.2. `cpf` on a model with 3 states and 1 shock: -Inf with
unscented points, an error with cubature. `sis` with smooth resampling: -248 with 100,000 particles.

Order 3 (the example with larger shocks, 45 periods, gaps), against an independent third-order particle filter (standard error 0.1 to 0.2): `sis` 0.17, `apf` 0.01, `cpf` 0.16, `gf` with draws 0.00,
`nlkf` -0.8, default `gf` +6.9; pruned: `sis` -0.17, `apf` -0.33.

**Not established:** accuracy on an estimated medium-size DSGE model (the models here are random or small); missing data above order 3 (same code, not tested against a reference); posterior distributions; series missing
for a reason related to the state (all the filters assume the gaps are not informative).

## State / next step

Done: corrections, missing data, tests, registry, README, this page (828 tests pass with `-k "nonlinear or particle or filter or bug or option"`, 2 skipped). Not run: the full suite and the acceptance sweep (its runs use `replicate_dynare_bugs`).

**Defaults: decided by the owner on 22 December 2026.** pydyn keeps Dynare's defaults, which are the same in Dynare 7.2 and in the draft merge request !2672:
`distribution_approximation=unscented` for `gf` and `gmf` (with pydyn's warning; `montecarlo` is recommended for curved models), `cpf_weights=amisanotristani`, and
sigma points, not closed-form moments, in `nlkf`. Look at them again if Dynare changes its own when !2672 is finalised.
