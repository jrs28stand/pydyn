# Do the likelihood filters recover known parameters?  Three models with an occasionally binding bound

**Interim, 26 December 2026.  The main case (1% measurement error, told correctly) is complete for ten datasets; the measurement error
cases for five.  The run goes on to twenty datasets (eight for sw).**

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

## Results so far (main case, datasets 1 to 10)

**Parameters.**  Median over parameters of the relative root mean squared error, in %:

| model (datasets) | a | b | c | d | e |
|---|---|---|---|---|---|
| borrow (11) | 8.7 | 14.1 | 12.0 | 8.2 | 12.4 |
| nkbase (10) | 16.1 | 7.6 | - | 7.6 | 7.9 |
| sw (6; e has no likelihood at the start in the other two) | 16.5 | 11.7 | - | - | 12.0 |

The median hides what goes wrong on nkbase.  Median error (estimate over truth, minus 1) of the parameters with the largest errors:

| nkbase | a | b | e | d |
|---|---|---|---|---|
| standard deviation of the demand shock | -34% | +126% | -8% | -9% |
| standard deviation of the shock phi | 0% (up to 391%) | +84% | +13% | +9% |
| gammma | -31% | +49% | +17% | +13% |
| Taylor rule coefficient on inflation | -20% | +4% | -5% | -4% |

**Impulse responses, every shock of its own estimated size.**  Whole-path error relative to the true response, median over shocks and
variables, mean over the datasets in which all methods give one, in %.  "At the bound": after three shocks that take the model there
(borrow: into the slack regime).

| | a | b | c | d | e |
|---|---|---|---|---|---|
| borrow, normal (10 datasets) | 20 | 37 | 33 | 17 | 16 |
| borrow, slack (10) | 28 | 64 | 55 | 38 | 34 |
| nkbase, normal (5) | none for most | 23 | - | 14 | 16 |
| nkbase, at the bound (5) | none for most | 43 | - | 20 | 22 |
| sw, normal (6) | 24 | 20 | - | - | 20 |
| sw, at the bound (5) | 42 | 33 | - | - | 29 |

**Estimates at which the model has no solution.**  On nkbase the second-order model with the bound has no solution even without a shock,
starting from its mean state, at 6 of the 10 estimates of method a and at 5 of the 10 of method b (a horizon of 200 quarters instead of 40
does not help).  At the estimates of d and e it always has one.  Those datasets are missing from the table above, which therefore
flatters a and b.  `data/irf_failed.jsonl` lists them.

**Measurement error** (five datasets): told too little, the error of the estimates at least doubles in most cases on borrow and sw;
estimating its size costs little.  Told none, a and b have no usable likelihood on nkbase.

**Levels of the likelihood cannot be compared between filters.**  At the true parameters and order 2 the ensemble filter is 18 to 44 log
points below the particle filter on borrow and 5 to 16 below on nkbase.

Note that the data come from the second-order solution, which is what d and e assume; a, b and c use a first-order one.  Part of their
disadvantage on borrow and nkbase is that, not the treatment of the bound.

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
- **On borrow the ensemble likelihood is 37 to 44 points below the particle filter's** at the same parameters.

## Not established
- The final ranking of the methods: the run is not finished (737 of 1,921 jobs, about 40% of the computing time).
- How far results from these three models carry to others.

Details, commands and faults found: `soak/recovery2/PLAN.md`.
