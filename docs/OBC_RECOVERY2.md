# Do the likelihood filters recover known parameters?  Three models with an occasionally binding bound

**Finished 29 December 2026.**  Re-checked with pydyn main 4b9a701 (PR #108): 438 stored likelihoods agree to 3e-6 or better (all but nkbase b to 2e-9), 2,352 impulse responses are identical, and the same estimates have no solution.

## In short
1. **The two second-order filters (ensemble and particle) recover impulse responses best** on the nonlinear New Keynesian model, and agree
   with each other.  The particle filter costs 25 times as much there.
2. **Ignoring the bound, or treating it as piecewise linear, can give parameters at which the nonlinear model has no solution:** on 10 and 8
   of 20 datasets of that model.  It never happens with the second-order filters.
3. **Tell the filter about measurement error, or let it be estimated.**  Told much too little, every filter is far off, and the particle
   filter's responses suffer more than the ensemble filter's.
4. **The ensemble filter gives no likelihood at all on 4 of 20 (nkbase) and 2 of 8 (sw) datasets**, not even at the true parameters.
   The particle filter always gives one.
5. **On the linear model (sw) the piecewise and the ensemble filter are equally good**, and both beat ignoring the bound slightly.

## Question
Data are simulated from a model with a bound that binds some of the time.  Parameters are then estimated by maximum
likelihood with filters that treat the bound in different ways.  How close are the estimates to the values used to
simulate, how honest are the reported intervals, and how much do the impulse responses differ?

## Set-up
| model | what binds | share of periods | parameters estimated |
|---|---|---|---|
| borrow (small) | borrowing limit (binds in the steady state) | 56% | 7 |
| nkbase (nonlinear New Keynesian) | lower bound on the policy rate | 21% | 15 (sigma_mu held at the truth) |
| sw (Smets-Wouters, linear) | lower bound on the policy rate | 14% | 23 (csigl held at the truth) |

Each dataset has 150 quarters, simulated from the second-order solution with the bound, plus measurement error whose
variance is 0, 1 or 5% of each series' variance.  Parameters are held at the truth where the data barely pin them down
(standard error near or above the value itself).

| method | filter |
|---|---|
| a | Kalman filter that ignores the bound |
| b | piecewise-linear Kalman filter; best of three starting points, one of which is the truth |
| c, d | particle filter at order 1, order 2 (1,000 particles; on nkbase the average likelihood of two such filters), with the corrected start and draws of pydyn 53557ef |
| e | ensemble Kalman filter at order 2 (400 members) |

c and d start from the estimate of e and then search without derivatives.  Because b and d can use starting points that
a user would not have (the truth), the tables say how often this changed the answer.

## 1. Parameters (1% measurement error, told correctly)
Median over parameters of the relative root mean squared error, and coverage of the 95% intervals (mean over parameters):

| model (datasets where all methods have an estimate) | a | b | c | d | e |
|---|---|---|---|---|---|
| borrow (20) | 8.3% / 0.81 | 13.1% / 0.69 | 12.4% / 0.66 | 7.3% / 0.97 | 10.7% / 0.94 |
| nkbase (16) | 17.1% / 0.67 | 7.1% / 0.82 | - | 7.6% / 0.84 | 7.5% / 0.86 |
| sw (6) | 16.5% / 0.83 | 11.7% / 0.91 | - | - | 12.0% / 0.89 |

**Method a has an advantage on borrow:** without the limit the data do not identify GAMMAC, so it was held at the truth for a and estimated
for the others.

Differences in the mean absolute error over parameters, in points, with Monte Carlo standard errors (negative: the first is closer):

| | a - e | a - d | b - e | b - d | e - d |
|---|---|---|---|---|---|
| borrow | 0.3 (0.9) | 2.2 (0.7) | 2.7 (1.3) | 4.5 (1.0) | 1.8 (0.5) |
| nkbase | 22.8 (8.2) | 23.0 (8.2) | 31.6 (12.3) | 31.8 (12.3) | 0.1 (0.4) |
| sw | 2.4 (0.8) | - | 0.0 (0.5) | - | - |

On nkbase a few parameters make the difference.  Median of estimate over truth, minus 1 (16 datasets):

| nkbase | a | b | e | d |
|---|---|---|---|---|
| standard deviation of the demand shock | -34% | +126% | -1% | -9% |
| standard deviation of the shock phi | +3% (worst 755%) | +74% | +11% | +5% |
| gammma | +3% (typical error 49%) | +51% | +14% | +11% |
| Taylor rule coefficient on inflation | -19% | +5% | -2% | -1% |
| kappa (worst case) | 18 times the truth | 32 times | 39% off | 42% off |

## 2. Impulse responses, every shock
Each shock at its own estimated size; error of the whole path relative to the true response; median over shocks and variables, then mean over
the datasets where all methods in the row give a response.  "Other regime": after three shocks that take the model to the bound (nkbase,
sw) or make the limit slack (borrow).

| | datasets | a | b | c | d | e |
|---|---|---|---|---|---|---|
| borrow, normal | 20 | 19% | 34% | 28% | 15% | 19% |
| borrow, limit slack | 20 | 25% | 57% | 47% | 33% | 34% |
| nkbase, normal | 8 | 32% | 24% | - | 12% | 12% |
| nkbase, at the bound | 7 | 46% | 53% | - | 19% | 19% |
| sw, normal | 6 | 24% | 20% | - | - | 20% |
| sw, at the bound | 5 | 42% | 33% | - | - | 29% |

- nkbase: d and e are closer than a and b on every one of these datasets, for every shock.  At the bound the worst are the responses to the
  technology and investment shocks (b: 70 to 81%; e: 18 to 44%).  Those to the monetary policy shock differ least between b and e
  there (18 and 9%): **a comparison of the policy rate shock alone would have missed most of the difference.**
- sw: at the bound a and b miss the responses to the technology and government shocks (62 to 84%; e: 27 to 32%); few datasets.
- `irf_summary.py` prints all of it by shock.

## 3. Estimates at which the model has no solution
nkbase, second-order model with the bound, from its mean state without any shock (at the bound in brackets), of 20 estimates: a 10 (12),
b 8 (10), d 0, e 0 of 16.  A horizon of 200 quarters instead of 40 does not help (checked on datasets 1 to 10).  Those datasets are not in the
table of section 2, which therefore flatters a and b.  `data/irf_failed.jsonl` lists them.

## 4. Measurement error
Median error of the estimates in %, over the datasets where the method has an estimate in every case.  "5, told 1": the data have measurement
error of 5% of each series' variance, the filter is told 1%.  For e, "none" means 0.1%.

| | none, told none | 1, told 1 | 1, estimated | 1, told none | 5, told 5 | 5, estimated | 5, told 1 | 5, told none |
|---|---|---|---|---|---|---|---|---|
| borrow a (20) | 5.7 | 6.1 | 12.8 | 12.0 | 13.2 | 16.3 | 26.0 | 32.0 |
| borrow b (12) | 7.3 | 6.9 | 7.9 | 14.5 | 8.8 | 8.9 | 26.5 | 39.6 |
| borrow e (20) | 5.4 | 5.5 | 6.2 | 7.5 | 7.7 | 8.1 | 20.5 | 25.9 |
| nkbase a (5) | 7.7 | 8.8 | 6.4 | 7.7 | 10.4 | 6.5 | 10.7 | 7.7 |
| nkbase e (5) | 4.1 | 4.9 | 4.4 | 7.4 | 5.8 | 5.0 | 12.0 | 11.6 |
| sw a (8) | 7.0 | 9.8 | 9.9 | 12.0 | 10.0 | 13.5 | 16.8 | 27.3 |
| sw b (8) | 6.6 | 7.7 | 8.7 | 10.4 | 7.4 | 11.3 | 15.5 | 24.2 |
| sw e (5) | 6.7 | 8.1 | 8.8 | 9.8 | 8.4 | 10.7 | 16.5 | 23.0 |

- The nkbase row of a rests on the few datasets where it has a likelihood when told none (5 of 16) and should not be read as robustness.
- **Told none, methods often have no likelihood:** a on nkbase on 10 or 11 of 16 datasets; b on 7 of 20 on borrow and on nkbase on 4, 12 and
  16 of 16 (true error 0, 1, 5%).
- **Told 1% when it is 5%, the particle filter's responses are worse than the ensemble filter's** (borrow, normal: d 62%, e 43%, b 75%,
  a 27%), although its parameters are closer (rmse 18 against 24%).  The intervals of all methods are far too narrow (coverage 0.27 to 0.50).

## 5. Where the filters fail
- **Ensemble filter:** no likelihood at the default start nor on the way back to the truth on 4 of 20 datasets (nkbase) and 2 of 8 (sw) in
  the main case, 11 of 16 on nkbase when told almost none of a 5% error.
- **Piecewise filter:** the regime search goes in circles on every borrow dataset (158 of 3,000 quarters at the estimates, 185 at the
  truth), on 16 of 20 nkbase estimates (54 quarters) and 6 of 8 sw estimates (10 quarters).  Dynare then goes on with a state that fits no regime
  (`pkf-cycle-two-states`), so the borrow results of b partly reflect that.  Its likelihood also has jumps, and a gradient search stalls; the
  simplex search from three starts was needed.
- **Particle filter:** no collapse in the main run with the corrected filter.  A first safeguard against collapses compared with the ensemble filter and
  wrongly rejected correct likelihoods on two borrow datasets at order 1; the ensemble filter was 87 log points too high there.

## 6. Cost and levels
- **Processor time of one estimation (median):** borrow a 1 s, b 4 s, e 25 s, d 8 min; nkbase a 11 s, b 20 s, e 3 min, d 72 min; sw a 13 s,
  b 40 s, e 14 min.
- **Likelihood levels cannot be compared between filters.**  At the truth and order 2 the ensemble filter is 18 to 44 log points below the
  particle filter on borrow (11 datasets) and 5 to 16 below on nkbase (5).

## 7. Posterior sampling (borrow, datasets 1 to 3, flat priors)
| | b, piecewise | e, ensemble | d, particle |
|---|---|---|---|
| Draws after tuning | 40,000 | 10,000, first fifth dropped | 10,000, first fifth dropped, new random numbers at each draw |
| Acceptance, by dataset | 0.30, 0.14, 0.28 | 0.23, 0.25, 0.23 | 0.21, 0.20, 0.19 |
| Effective draws, smallest over parameters | 589, 163, 419 | 230, 306, 195 | 145, 238, 228 |
| 95% intervals that hold the truth, of 7 | 4, 5, 3 | 6, 7, 5 | 6, 7, 7 |

- **The piecewise filter is too sure of itself:** 12 of 21 intervals hold the truth (e: 18, d: 20).  On dataset 3 its posterior sits in another
  mode, with the persistence of the limit shock near zero (true value 0.7) and that shock's standard deviation 52% too large.
- **The ensemble filter's intervals are about twice as wide as the particle filter's for two parameters** (GAMMAC and RHO), and similar for most
  others: honest, but it learns less from the same data there.
- **Tune the proposal on the filter that is used.**  With the curvature of the ensemble fit, b accepted only 2 to 7% of draws and its chains
  were not usable; tuned on its own draws (`bchain.py`) it samples well.
- Three datasets of one model: a check of section 1, not evidence of its own.

## 8. Can the piecewise filter's intervals be repaired?
The piecewise filter's likelihood is misspecified here, so the usual standard errors are not valid even in large samples.  Two standard
remedies, both tried on the main case (`sandwich.py`, `boot.py`, `boot_summary.py`; transformed parameters):

- **Robust ("sandwich") standard errors** (Huber 1967, White 1982): curvature and variance of the scores estimated separately,
  H^-1 G H^-1.  Mueller (Econometrica 2013) gives the Bayesian version: a normal posterior at the mode with this covariance.  The
  likelihood of b has jumps, so H and the scores come from a quadratic fitted to a few hundred points around the estimate.
- **Simulation:** 50 data sets from the nonlinear model at the estimate, each estimated again with the piecewise filter; gives a bias
  correction and standard errors (indirect inference).

Coverage of the 95% intervals (width relative to the spread of the estimates across datasets in brackets):

| b, 20 datasets (sw: 8) | borrow | nkbase | sw |
|---|---|---|---|
| Outer product, as in section 1 | 0.72 (0.8) | 0.82 (0.7) | 0.92 (1.0) |
| Sandwich, floor 0.05 | 0.94 (2.1) | 0.84 (0.95) | 0.93 (1.0) |
| Sandwich, floor 0.2 | 0.85 (1.2) | 0.76 (0.6) | - |
| Simulation, bias corrected | 0.71 (0.8) | - | - |
| If the true spread were known | 0.86 | 0.91 | 0.93 |
| ... and the true bias as well | 0.97 | 0.96 | 0.95 |

(Section 1 has 0.69 for borrow: natural units there, transformed ones here.)

- **The shortfall has two sources:** intervals that are too narrow, and estimates that are off-centre.  Only the first can be repaired by a wider
  interval in a principled way.
- **The sandwich is not robust here.**  At 11 of 20 estimates on borrow and 7 of 20 on nkbase the likelihood has no proper maximum in some direction
  (H not positive definite), and the result depends on the smallest curvature allowed there ("floor", relative to the outer product).  With 0.05
  the borrow intervals are twice as wide as they should be, which hides the bias.
- **The simulated correction does not help the intervals.**  It finds the direction of the bias but only 15 to 50% of the larger ones; the mean error
  of the estimates falls by 8%.  Its spread is too small: each search starts from the estimate, so it misses the jumps to other local maxima.
- On sw nothing needs repairing.

**A second, more careful trial (30 December) finds hardly any gain from the sandwich** (`robust_std.py`, `robust_check.py`): the cloud of points finds its
own size, positive parameters are in logs and shares in logits, six points per coefficient.  Natural units; relative width in brackets, against a
measure of spread that outliers do not affect:

| b | borrow | nkbase (17 datasets) | sw |
|---|---|---|---|
| As in section 1 | 0.69 (0.8) | 0.83 (0.9) | 0.92 (1.2) |
| Sandwich, floor 0.02 / 0.1 | 0.77 (1.4) / 0.73 (1.2) | 0.86 (1.7) / 0.81 (1.3) | 0.92 (1.2) / 0.91 (1.2) |
| Sandwich, noisy curvature shrunk, floor 0.02 / 0.1 | 0.66 (0.8) / 0.63 (0.7) | 0.84 (1.4) / 0.78 (1.1) | 0.91 (1.1) / 0.90 (1.1) |

The 0.85 to 0.94 of the first trial came from intervals that were too wide in the badly determined directions, not from better standard errors.  The spread of
the estimates across datasets comes to a good part from jumps between separate local maxima, which no local curvature can show.  **We therefore do not
recommend adding robust standard errors for this filter.**

## 9. Missing data and the particle filter's look-ahead
At the truth, order 2, 1,000 particles; about half of the series missing in quarters 1 to 40 (late) or 61 to 100 (gap).  Standard deviation of the log
likelihood across seeds without / with `obc_pf_look_ahead` (`look_ahead.py`):

| | seeds | late | gap |
|---|---|---|---|
| borrow 1, 2 | 30 | 0.31 / 0.31, 0.29 / 0.28 | 0.34 / 0.33, 0.35 / 0.41 |
| nkbase 1, 3 | 20 | **61.7 / 1.9**, 0.79 / 0.45 | 1.03 / 0.77, 0.49 / 0.64 |
| sw 1 | 8 | 1.02 / 0.93 | 0.68 / 1.24 |

Usually it changes nothing; on nkbase 1 it prevents the filter from losing the state (worst seed 252 log points too low without it, 3 with it).  The means agree in
all other cases.  Keep it on, as it is by default.  The ensemble filter gave a likelihood in all these cases (6 seeds each).

## Read with care
- The data come from the second-order solution, which d and e assume; a, b and c use a first-order one.  Part of their disadvantage on borrow
  and nkbase is that, not the treatment of the bound.  sw is linear, and there the methods are close.
- d starts from the estimate of e.  From independent starts (borrow, datasets 1 to 5) it comes within 0.8 log points and about one standard error.
  On nkbase two checks from the truth differ by -2.3 and +1.3 log points, and single parameters by up to 5 standard errors.
- No particle filter on sw (cost).

## Already measured (before the full run)
- **What the data can pin down.**  All 7 parameters on borrow; 15 of 16 on nkbase; 23 of 24 on sw.  The sizes of the
  measurement errors cannot be estimated for several series.
- **The ensemble filter can fail at the true parameters** (no likelihood): nkbase 4 of 12 datasets with 1% error, sw 1 of
  6, borrow none.
- **The particle filter can collapse without warning** on nkbase (6 of 120 seeds at 1,000 particles, none of 30 at 4,000).
  Averaging four filters' likelihoods removed it in the tests made.  These figures are from before the correction of the
  filter; after it, none of 80 seeds collapsed.
- **One particle filter is too noisy to maximise** on nkbase: the estimate fitted the random draws (23.7 log points above
  the truth on those draws, about 10 when scored again with four filters).

## Not established
- How far results from these three models carry to others.

Details, commands and faults found: `soak/recovery2/PLAN.md`.
