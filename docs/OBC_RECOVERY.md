# Filters for models with a bound: tests on simulated data

Two studies, both on data simulated by pydyn itself, so the truth is known.

1. Should `obc_enkf_density='importance'` be the ensemble filter's default near a bound?
2. Does maximum likelihood with each filter find the parameters, and what goes wrong when the bound or the second-order
   terms are ignored?

Drivers and result files: `soak/recovery/`.

## Study 1: should `obc_enkf_density='importance'` be the default?

**Answer: no. Settled (23 December): `gaussian` stays the default**; the decision and its reasons are recorded in
`docs/OBC_ENKF.md`. `importance` helps in most cells with a binding bound, but not in all, and it costs 3 to 8
times as much.

### Design

Both densities against an arbiter, on data simulated by the model, at the truth and six parameter vectors near it
(nk_occ: single parameters moved; NKM and bf: all estimated parameters times `exp(0.04 N(0,1))`). Measurement error (ME)
1% or 5% of each series' variance, the filters told the right value. Three datasets per cell. 400 members.

| Model | Arbiter | Datasets |
|---|---|---|
| nk_occ, orders 1 and 2 | exact likelihood on a grid | bound binds 23-33% of 150 periods |
| NKM (`lcp`), orders 1 and 2 | particle filter, 4,000 particles, seeds 71 and 72 | chosen by binding share: "rare" 3-5%, "frequent" 17-30% of 120 periods |
| bf, orders 1 and 2 | particle filter, 4,000 particles (2,000 in the later cells) | 7-20% of 100 periods |

"Level" is the error of the log likelihood at the truth. "Differences" are log likelihood minus that at the truth for the
six other vectors; rms (and largest) error of these. Seed sd is of the level over 2 to 5 filter seeds. The arbiter's own
noise in a difference is about 0.03 to 0.15. Seconds are processor time per likelihood, measured with two or three
processes on two cores. ESS is the effective sample size of the importance weights as a share of the members (median
period / worst period); the Gaussian density has no weights.

### Results (means over 3 datasets; G = gaussian, I = importance)

| Model, order, binding, ME | Level G | Level I | rms (max) G | rms (max) I | s G / I | ESS I |
|---|---|---|---|---|---|---|
| nk o1, 23-33%, 1% | -53 | -3.3 | 2.19 (5.5) | 0.73 (2.3) | 0.3 / 1.5 | 0.80 / 0.25 |
| nk o1, 23-33%, 5% | -36 | -3.7 | 1.76 (6.0) | 0.54 (1.7) | 0.3 / 1.7 | 0.79 / 0.23 |
| nk o2, 23-33%, 1% | -53 | -3.4 | 2.17 (5.2) | 0.72 (2.3) | 0.4 / 1.8 | 0.80 / 0.26 |
| nk o2, 23-33%, 5% | -36 | -3.7 | 1.73 (5.9) | 0.54 (1.6) | 0.4 / 1.8 | 0.80 / 0.24 |
| NKM o1, rare, 1% | 0.01 | -0.21 | 0.56 (1.2) | 0.15 (0.8) | 0.2 / 1.6 | 0.66 / 0.02 |
| NKM o1, rare, 5% | 0.19 | 0.02 | 0.36 (0.8) | 0.11 (0.3) | 0.3 / 1.9 | 0.62 / 0.05 |
| NKM o1, frequent, 1% | -4.7 | -0.9 | 1.91 (4.8) | 0.79 (3.6) | 0.4 / 3.5 | 0.61 / 0.03 |
| NKM o1, frequent, 5% | -4.3 | -0.6 | 1.69 (3.3) | 0.27 (0.7) | 0.5 / 3.5 | 0.61 / 0.05 |
| NKM o2, rare, 1% | -0.5 | -0.4 | 0.57 (1.2) | 0.14 (0.7) | 0.5 / 2.5 | 0.66 / 0.02 |
| NKM o2, rare, 5% | -0.1 | -0.1 | 0.37 (0.7) | 0.12 (0.4) | 0.4 / 2.5 | 0.62 / 0.05 |
| NKM o2, frequent, 1% | -15 | -1.7 | 3.09 (8.0) | 1.15 (2.6) | 0.8 / 5.2 | 0.60 / 0.11 |
| NKM o2, frequent, 5% | -12 | -1.8 | 3.26 (9.7) | 0.99 (3.0) | 0.7 / 5.6 | 0.62 / 0.11 |
| bf o1, 7-20%, 1% | -17 | -4.3 | 9.4 (28) | 5.1 (16) | 3 / 23 | 0.70 / 0.04 |
| bf o1, 7-20%, 5% | -5.6 | -1.5 | 2.5 (7) | 2.1 (6) | 3 / 17 | 0.70 / 0.12 |
| bf o2, 7-20%, 1% | -17 | -4.4 | 9.3 (28) | 5.2 (16) | 3 / 19 | 0.70 / 0.04 |
| bf o2, 7-20%, 5% | -5.6 | -1.5 | 2.5 (7) | 2.1 (6) | 3 / 18 | 0.70 / 0.11 |

`regime` formulation (NKM order 2, frequent, one dataset): level -2.9 / -1.3, rms 2.4 / 0.7, 1.2 / 15.5 s.

**Members** (NKM order 2, frequent, dataset 1):

| Members | Level G / I | rms G / I | Seed sd of level G / I | s G / I |
|---|---|---|---|---|
| 200 | -3.3 / -1.5 | 2.31 / 0.72 | 0.49 / 1.00 | 0.4 / 2.9 |
| 400 | -2.8 / -1.2 | 2.42 / 0.72 | 0.23 / 0.32 | 0.7 / 4.9 |
| 1,000 | -2.9 / -1.2 | 2.35 / 0.72 | 0.25 / 0.07 | 1.3 / 10.8 |

More members do not remove the error: it is bias.

**Bound never binds, and linear models** (400 members):

| Case | Level G / I | rms G / I | Seed sd of level G / I |
|---|---|---|---|
| Linear model (`enkf.LinearTransition`), Kalman filter exact | 0.00 / within 0.11 | 0.00 / 0.04-0.05 | 0.00 / 0.32 |
| NKM order 1, never binding, Kalman exact | within 0.04 / within 0.17 | 0.01 / 0.04 | 0.02 / 0.26 |
| NKM order 2, never binding | -0.03 / -0.18 | 0.05 / 0.05 | 0.02 / 0.32 |
| nk_occ, `sig` 0.001 (binds 0-2%) | -0.8 / -0.03 | 1.7 (6.8) / 0.06 | 0.06 / 0.25 |

**Zero measurement error on a series.** `importance` stops with `needs measurement error on every observed series`;
`gaussian` returns a value. A default of `importance` would therefore have to fall back to `gaussian` in that case (and an
estimated ME standard deviation going to zero would change the method under the optimiser), or refuse a run that works now.

**Failures.** Only one kind: at one of the six other vectors in two NKM order 2 frequent datasets, both densities reject
the point (more than 5% of members without a solution; the integer programme reached its time limit).

### Reasons for the answer

- On nk_occ and NKM `importance` is at least as good in differences in all 36 cells, often three times better, and much
  better in level wherever the bound binds often.
- **bf is the exception**: on one of its three datasets (20% binding) `importance` is about twice as bad in differences as
  `gaussian` (8.2 against 3.8 with 1% ME, 3.5 against 2.0 with 5%), with arbiter seeds agreeing. The Gaussian error there
  is large but nearly the same at every vector, so it cancels; the `importance` error is not (see below).
- It is 3 to 8 times slower everywhere, adds noise where the bound never binds (and breaks exactness on linear models), and
  is refused without measurement error.
- It remains wrong by 1 to 5 log points where the bound matters: the ensemble's update is still linear. For accuracy use
  `obc_filter='particle'`.

A default must hold on every model, and this one does not. `importance` stays a documented option.

### Why `importance` is worse on that bf data set

bf, order 1, ME 1%, dataset 1 (the bound binds in 20 of 100 periods). Three parameter vectors: the truth (0) and the two
where the difference is worst (2 and 5). The fourth column, "long search", replaces the one draw per member of `importance`
at every period by the average of 12 independent searches of 8 steps, a quarter of the draws from the shock law, over the
same members (`bf_check.py`). It separates the sampler's error from the error of the ensemble it samples from.

| Vector | Particle (4,000) | `gaussian` | `importance` | long search |
|---|---|---|---|---|
| 0 | 548.18 | 524.41 | 542.70 | 542.75 |
| 2 | 508.57 | 490.07 | 490.02 | 489.52 |
| 5 | 497.13 | 479.16 | 477.28 | 476.76 |

- **The sampler is not the cause** (measured): the long search agrees with `importance` within 0.54.
- **The error is in the ensemble itself** (what is left once the sampler is excluded). `importance` is short by 5.5, 18.6 and
  19.9 at the three vectors. More members do not help (400 to 1,600: -5.5 to -6.0 at vector 0, -19.9 to -21.3 at vector 5).
- **`gaussian` looks better in differences through cancellation** (measured): short by 23.8, 18.5 and 18.0. In the 10 periods
  that fit worst it is too **high** by 8.3 and 10.9 at vectors 2 and 5 (too low by 12.1 at vector 0), which offsets a
  shortfall of 27 to 29 in the other 90 periods.
- Much of the `importance` error is in periods where the bound does not bind, shortly after a spell (the largest in
  periods 8 and 39; also 7, 51, 83, 18). The ensemble's notional policy rate (not observed while the bound binds) differs
  from the particle filter's during spells and at the exit, for instance -0.0380 against -0.0406 in period 4 at vector 5,
  and 0.0056 against 0.0004 in period 7.
- **Explanation (inferred, not proven):** the linear (Gaussian) update of the members puts the latent notional rate in the
  wrong place during a spell, so the forecasts after the exit start from the wrong state. It does not account for every
  period: 51, 83 and 18 are not right after a spell.

## Study 2: parameter recovery

**Answer.** With the bound in the model, every filter tried finds the parameters about equally well on these data.
Ignoring the bound does not: when it binds often, the Kalman filter's estimates are badly wrong and in half the data sets
do not even exist inside wide limits. Ignoring the uncertainty about the regime, or the second-order terms, made no
difference that 10 data sets can see.

### Design

- NKM (`reference/occest_nkm.mod`), order 2 with the bound, news method, `lcp`. Data simulated from that very model,
  120 periods of output growth, the policy rate and inflation. Two designs, differing only in the standard deviation of the
  risk-premium shock (`sigs` 0.0041 and 0.0091): the bound binds in about 5% ("low") and 25-30% ("high") of periods.
- Measurement error 1% of each series' variance; every method is told the true value.
- Estimated: `phipi` (policy response to inflation), `rhos` and `sigs` (persistence and size of the risk-premium shock,
  which drives the bound), `sigi` (policy shock). The other five stay at the truth, so this says nothing about them.
  Identification was checked first (`identify.py`): at 120 periods the standard errors are about 6%, 2%, 9% and 7%, the
  largest correlation 0.7, and profiles on 600 periods peak within about one standard error of the truth.
  (`h` and `phiy` were left out: `h` is correlated 0.93 with `sigs`, `phiy` is weak. `varphip` was not tried.)
- Maximum likelihood, no prior, wide limits. One optimiser for all methods (`optim.py`: a trust region on a fitted
  quadratic, then a design of points whose quadratic fit gives estimate and Hessian; about 90 likelihoods). One start,
  away from the truth. 95% intervals from the inverse Hessian.

| | Method | Order | Data sets per design |
|---|---|---|---|
| a | Kalman filter, bound ignored | 1 | 20 |
| b | piecewise Kalman filter | 1 | 20 |
| c | particle filter, 1,000 particles | 1 | 10 |
| d | particle filter, 1,000 particles (the correct model) | 2 | 10 |
| e | ensemble filter, 400 members, `gaussian` | 2 | 20 |
| f | ensemble filter, 400 members, `importance` | 2 | 20 |

The particle filters are the slow ones, so they have fewer data sets, not fewer particles. Data set k has the same random
numbers in both designs, so **the two designs are not independent evidence**.

### Results

Error as a percentage of the true value: mean (its Monte Carlo standard error), root mean square, and how many 95%
intervals cover the truth.

**Low design, the 10 common data sets** (binding 0-16% of periods, mean 6%; two data sets with none):

| | phipi | rhos | sigs | sigi |
|---|---|---|---|---|
| a | -4.5 (2.5), 8.7, 8/10 | -0.7 (0.5), 1.8, 10/10 | 2.0 (2.7), 8.4, 10/10 | -1.4 (2.5), 7.7, 9/10 |
| b | -0.6 (1.4), 4.3, 10/10 | -0.1 (0.5), 1.6, 10/10 | 1.1 (2.8), 8.3, 10/10 | -3.1 (2.7), 8.6, 8/10 |
| c | -0.6 (1.5), 4.4, 10/10 | -0.0 (0.5), 1.6, 10/10 | 0.9 (2.9), 8.9, 10/10 | -3.0 (2.7), 8.6, 8/10 |
| d | -0.6 (1.5), 4.5, 10/10 | -0.1 (0.6), 1.8, 10/10 | 1.0 (3.2), 9.7, 9/10 | -3.2 (2.6), 8.5, 8/10 |
| e | -1.3 (1.6), 5.0, 10/10 | -0.3 (0.6), 1.7, 10/10 | 1.0 (3.1), 9.4, 9/10 | -3.0 (2.6), 8.5, 8/10 |
| f | -0.6 (1.5), 4.6, 10/10 | -0.1 (0.6), 1.8, 10/10 | 1.0 (3.1), 9.4, 9/10 | -3.1 (2.6), 8.5, 8/10 |

**High design, the 10 common data sets** (binding 10-54%, mean 30%):

| | phipi | rhos | sigs | sigi |
|---|---|---|---|---|
| a | -34 (4.8), 37, 1/5 | -6.9 (1.0), 7.5, 2/5 | 36 (6.3), 41, 1/5 | 170 (40), 208, 1/5 |
| b | 0.8 (1.0), 3.0, 10/10 | 0.1 (0.2), 0.7, 10/10 | 2.0 (1.9), 6.1, 10/10 | -3.1 (3.2), 10.2, 9/10 |
| c | 1.1 (1.0), 3.1, 10/10 | 0.1 (0.3), 0.8, 10/10 | 2.5 (1.9), 6.2, 10/10 | -3.6 (3.1), 10.1, 9/10 |
| d | 1.2 (1.0), 3.1, 10/10 | 0.0 (0.4), 1.2, 10/10 | 1.2 (2.7), 8.2, 9/10 | -3.8 (3.1), 10.2, 9/10 |
| e | 0.4 (0.8), 2.5, 10/10 | -0.7 (0.4), 1.5, 9/10 | 2.1 (2.1), 6.8, 10/10 | -3.5 (3.2), 10.2, 9/10 |
| f | 0.4 (0.8), 2.5, 10/10 | -0.2 (0.3), 1.0, 10/10 | 1.4 (2.4), 7.3, 10/10 | -4.2 (3.1), 10.2, 9/10 |

**All 20 data sets** (methods without the particle filter):

| | phipi | rhos | sigs | sigi |
|---|---|---|---|---|
| a, low | -4.0 (1.6), 8.2, 17/20 | -0.7 (0.4), 1.9, 19/20 | 2.1 (2.5), 11.1, 17/20 | -0.6 (1.8), 7.9, 19/20 |
| b, low | -0.1 (1.3), 5.9, 20/20 | 0.0 (0.3), 1.5, 20/20 | 0.9 (2.3), 10.2, 19/20 | -2.0 (1.8), 7.9, 18/20 |
| e, low | -0.5 (1.4), 6.0, 20/20 | -0.2 (0.4), 1.6, 20/20 | 1.0 (2.6), 11.6, 17/20 | -2.1 (1.7), 7.8, 18/20 |
| f, low | -0.2 (1.4), 6.0, 20/20 | -0.0 (0.4), 1.6, 20/20 | 0.7 (2.5), 10.9, 17/20 | -2.0 (1.7), 7.8, 18/20 |
| a, high | -36 (3.2), 39, 2/9 | -7.2 (0.7), 7.9, 3/9 | 36 (5.5), 43, 3/9 | 167 (25), 199, 2/9 |
| b, high | 1.4 (1.1), 4.9, 19/20 | 0.3 (0.3), 1.2, 18/20 | 1.5 (2.1), 9.3, 18/20 | -2.3 (2.0), 9.2, 19/20 |
| e, high | 1.3 (1.1), 4.9, 19/20 | -0.3 (0.3), 1.2, 18/20 | 0.8 (2.0), 8.7, 18/20 | -2.5 (2.0), 9.2, 19/20 |
| f, high | 1.0 (1.1), 5.0, 19/20 | 0.0 (0.2), 1.0, 19/20 | -0.1 (2.0), 8.6, 19/20 | -2.9 (1.9), 8.9, 19/20 |

**Method a's fits at the limit.** In 11 of the 20 high data sets (5 of the first 10) the bound-ignoring likelihood keeps
rising to the lower limit of `phipi` (1.1). These are not crashes: it is what that likelihood says. They count in the
errors above (at the limit) but have no interval, hence "2/9". Leaving them out flatters the method, and it is still
badly off (9 data sets): `phipi` -26% (5.1), `rhos` -4.8% (1.1), `sigs` 18% (4.8), `sigi` 71% (19).

### What each shortcut costs (same data sets, differences of estimates in % of the truth, mean and standard error)

| Comparison | Isolates | Design, n | phipi | rhos | sigs | sigi |
|---|---|---|---|---|---|---|
| b - a | modelling the bound | low, 20 | 3.9 (1.1) | 0.7 (0.2) | -1.2 (0.5) | -1.4 (0.4) |
| b - a | | high, 20 | 38 (3.4) | 7.5 (0.7) | -34 (4.6) | -169 (24) |
| c - b | uncertainty about the regime | high, 10 | 0.3 (0.2) | 0.0 (0.1) | 0.5 (0.3) | -0.5 (0.4) |
| d - c | second-order terms | high, 10 | 0.1 (0.2) | -0.1 (0.3) | -1.3 (1.3) | -0.2 (0.1) |
| e - d | ensemble filter's approximation | high, 10 | -0.8 (0.3) | -0.7 (0.1) | 0.9 (1.2) | 0.4 (0.4) |
| f - d | the same with `importance` | high, 10 | -0.8 (0.3) | -0.2 (0.1) | 0.2 (0.7) | -0.4 (0.2) |

In the low design c - b, d - c, e - d and f - d are all within 0.7% and within about one standard error of zero.

- The ensemble filter's large level errors (study 1: up to -15 log points in this model) hardly move the estimates: `e`
  differs from the correct method by about half a standard error in `rhos` and `phipi` at most.
- The second-order terms of this calibration are small. **This says nothing about models with more curvature.**

### Missing data

Inflation every period, output growth and the policy rate only every fourth period, and periods 61 to 66 empty. Methods d
and f, datasets 1 to 5 of both designs (mean binding 6% and 31%). Bias (its Monte Carlo s.e.), rmse, coverage:

| | phipi | rhos | sigs | sigi |
|---|---|---|---|---|
| d, low | -0.5 (2.5), 5.0, 5/5 | -3.3 (1.4), 4.3, 4/5 | 20 (9.5), 28, 3/5 | -2.8 (3.8), 8.0, 4/5 |
| f, low | -0.8 (2.7), 5.4, 5/5 | -2.9 (1.1), 3.6, 5/5 | 16 (7.6), 22, 4/5 | -2.8 (3.7), 8.0, 4/5 |
| d, high | 1.1 (2.0), 4.1, 5/5 | -1.7 (0.8), 2.3, 4/5 | 10 (6.3), 16, 4/5 | -5.1 (5.4), 12, 4/5 |
| f, high | -0.3 (2.0), 3.9, 5/5 | -2.4 (0.8), 2.8, 4/5 | 12 (6.3), 18, 4/5 | -4.9 (5.1), 11, 4/5 |

- Both filters work with gaps and all 20 fits converged.
- The reported standard errors grow by about 1.7 to 2 times for `rhos` and `sigs`, 1.2 for `phipi`, hardly for `sigi`.
- Against the complete data of the same datasets, `sigs` is estimated higher (d: +17 (8.7) low, +8.5 (2.2) high) and `rhos`
  a little lower (1 to 2%). With 5 datasets, which also share their random numbers across designs, this **does not
  establish a bias**.
- `f` and `d` differ by at most 1.4% in `phipi` and `rhos` on average, and by 2 to 5% (s.e. 0.5 to 4) in `sigs`.

### Checks

- **Optimiser:** no estimate has a likelihood more than 0.5 below that at the truth.
- **Start:** 24 fits (every method, datasets 1 and 2 of both designs) were repeated from the truth. The estimates move by at
  most 0.58 standard errors (median below 0.1 for every method) and the log likelihood by at most 0.32.
- **Filter seed:** methods c and d, datasets 1 to 3 of both designs, with another particle seed: at most 0.26 standard errors
  (median below 0.03), log likelihood within 0.63.
- **Guide:** in all 70 particle fits, over every point the optimiser tried, the weight without a guide was 0. The refits
  after the search was corrected differ from the earlier ones by at most 0.06 standard errors.

### A short Bayesian run

Metropolis-Hastings with method d's likelihood on one data set (high design, dataset 1): flat prior on the four parameters
within the optimiser's limits, 300 particles with a new seed at every proposal (so the chain targets the exact posterior),
proposal from the maximum likelihood fit's covariance, 4,000 draws of which the first 500 are dropped (`mcmc.py`,
`mcmc_summary.py`). Acceptance 26.5%, about 2.8 s per draw.

| | Truth | Maximum likelihood | Posterior mean (sd) | 95% interval | Effective draws |
|---|---|---|---|---|---|
| phipi | 2.009 | 1.975 | 1.971 (0.078) | 1.813 to 2.131 | 240 |
| rhos | 0.8275 | 0.8223 | 0.8228 (0.0099) | 0.803 to 0.841 | 180 |
| sigs | 0.00906 | 0.00878 | 0.00875 (0.00070) | 0.0075 to 0.0103 | 250 |
| sigi | 0.00234 | 0.00249 | 0.00252 (0.00019) | 0.0022 to 0.0029 | 280 |

All four intervals contain the truth and the posterior means are close to the maximum likelihood estimates. The posterior standard
deviations (3.9%, 1.2%, 7.7% and 8.2% of the truth) match the maximum likelihood standard errors (4.2%, 1.2%, 8.3% and 7.7%). The chain is
short: 180 to 280 effective draws give a rough mean and sd, not precise tails. One data set cannot test coverage.

### What this means for users

- **Put the bound in the model** if it binds more than occasionally. A Kalman filter that ignores it was badly biased with
  25-30% binding, and already slightly off (`phipi` -4%, `rhos` -0.7%) with about 5%.
- **The piecewise Kalman filter is a good choice for estimating parameters like these** on a model like this one: it
  recovered them as well as the particle filter at a small fraction of the cost (seconds per fit: a 2, b 20-30, e 50,
  f 230-340, c 300-500, d 400-700, on a loaded two-core machine, about 90 likelihoods each).
- This is about estimates from likelihood **differences**. The level of the likelihood (model comparison) is another
  matter: the ensemble filter was off by up to 15 log points on NKM (study 1).
- To report final results under the bound, or with more curvature than here, use `obc_filter='particle'` and check
  `unguided`.

### Limits: what is not established

- One model (NKM) and one calibration with little second-order curvature. The equivalence of b, c, d, e and f need not carry
  over. `bf` shows the ensemble filter can do worse elsewhere (study 1).
- Four parameters, with the other five held at the truth. `h`, `phiy` and `varphip` were not estimated.
- Only the `lcp` formulation.
- The particle filters have 10 datasets per design, not 20; coverage out of 10 or 20 cannot tell 90% from 95%.
- The data satisfy the model exactly, with a known, small measurement error (1%).
- The computing budget of about 12 hours was exceeded: the fits took about 17 processor hours (14 for those
  reported, 2.5 for fits replaced after the guide fix) and the Bayesian run about 3 more; study 1 took about 9.

## Finding: the particle filter's guide can give up silently

Found while building study 1: in the cell NKM, order 1, frequent binding, dataset 0, measurement error 1%, parameter
vector 4 (all nine parameters within 6% of the truth), four reference runs of 4,000 particles gave 1533.19, 1530.05,
1538.45 and 1537.63. At the other six vectors the seeds agree within 0.5.

**Cause (measured).** One period carries the spread (19, deep in a binding spell, output growth -6.5%). There the effective
sample size is 1 or 2 particles out of 4,000, because **no particle has a guide**: the search of `obc_pf._sides` starts
from the shocks that would explain the data *if the bound did not exist*, about 17 standard deviations on one direction,
and the news solver has no solution at that point (0 of 1,000 particles; at half that distance 976 of 1,000 solve). A
start without a solution is dropped for both sides of the bound, the proposal falls back to the shock distribution, and
the data lie 8 to 39 measurement-error standard deviations from the typical draw. So the filter turns into a bootstrap
filter in that period. It is not a tie between regimes, a missed mode or too little measurement error, and nothing is
reported: hardly any draw fails.

The estimate stays unbiased in the likelihood, but its variance is useless: the log likelihood is several points low on
average.

**The default and the usual remedies** (same parameter vector; `guide_theta4.py`):

| Setting | Particles x seeds | Mean | sd | Range | Smallest effective share |
|---|---|---|---|---|---|
| default | 1,000 x 10 | 1531.51 | 3.16 | 8.88 | 0.001 |
| default | 4,000 x 4 | 1532.08 | 2.77 | 6.69 | 0.0003 |
| `blind` 0.3 | 1,000 x 5 | 1531.33 | 4.03 | 9.55 | 0.001 |
| `defensive` 0.5 | 1,000 x 5 | 1530.95 | 2.76 | 6.95 | 0.001 |
| `iterations` 40 | 1,000 x 5 | 1531.29 | 2.77 | 6.53 | 0.001 |
| `dof` 3, `scale` 2 | 1,000 x 5 | 1532.26 | 4.64 | 10.35 | 0.001 |
| **start pulled back** | 1,000 x 10 | 1536.48 | 0.37 | 1.24 | 0.78 |
| **start pulled back** | 4,000 x 3 | 1536.42 | 0.15 | 0.28 | 0.80 |

**Fixed in pydyn** (commit 2a5e637, merged into this branch on 23 December): for the particles whose starting point has
no solution the search tries 0.5, 0.25 and 0 times `z0`; `ParticleResult.unguided` reports the weight of the particles
without a guide and the filter warns above one half; and (commit 6263814) the search under `lcp` no longer calls the
integer programme, which gave the same values 6 to 16 times faster where it was slow. The figures in the table above and
the scan below were measured **before** that change. JDyn had the same fault and has the same fix (commit f32646b).

**Where else it happens** (`guide_scan.py`: 200 particles at every parameter vector of the NKM and bf cells): only at
vector 4 of the NKM cells with frequent binding, in all three datasets and at both orders, in 1 to 8 periods. Not in the
rare-binding cells and not in bf. Reference seeds more than 1 apart, so far: vector 4 of NKM frequent dataset 0, order 1
(range 8.4), order 2 (7.4) and with the `regime` formulation (2.1).

**What was redone.** The reference runs at the affected parameter vectors were discarded and recomputed with the
corrected filter, so study 1's tables use good references only. As a safeguard a parameter vector whose reference seeds
still differ by more than 1 log point is not scored (the tables give the number left out). All particle-filter fits of
study 2 made before the change (methods c and d) were discarded and run again; each fit now records the largest weight
without a guide over every point the optimiser tried.

## How to rerun

The drivers and result files are on the branch `wip/obc2-recovery` only (`soak/recovery/`).

```
export PYTHONPATH=<repository>:<repository>/soak/recovery OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
soak/recovery/queue.sh            # everything; start one copy per free core; every driver skips what is already done
python soak/recovery/report.py    # tables and CSV files
python soak/recovery/bf_check.py  # the bf question of study 1
python soak/recovery/mcmc.py high 1 4000   # the Bayesian run (in queue.sh too)
```

`RECOVERY_SCRATCH` is where model files are preprocessed, `DYNARE_SRC` holds `bf.mod`. Raw results are JSON lines beside
the drivers (not tracked); `report.py` writes `study1.csv`, `study1_cells.csv` and `fits.csv`.

## State / next step

Finished (24 December 2026). All runs of both studies and the bf question are done; `queue.sh` has nothing left.

Not done, if the work is taken further: a model with more second-order curvature, the parameters left out here, a longer
chain, and checking whether the Julia port's particle filter has the same start problem.

Timings: most fits ran two at a time on a two-core machine, so seconds per fit and per likelihood may be somewhat higher
than on an idle core.

**Speed after the study.** The filters were compiled later on 24 December 2026. One fit repeated on the same machine (design high, data set 1)
gives the same estimates to five digits with the same number of evaluations:

| Method | Before, s per fit | After |
|---|---|---|
| b piecewise Kalman filter | 29 | 0.4 |
| d particle filter, order 2 | 677 (the study's own run) | 114 |
| e ensemble filter, order 2 | 42 (the study's own run) | 28 |

Everything above this paragraph, timings included, is as measured in the study.
