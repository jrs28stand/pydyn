# Do the likelihood filters recover known parameters?  Three models with an occasionally binding bound

**Draft.  The full run is in progress (started 24 December 2026); no comparison of methods is reported yet.**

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
| c, d | particle filter at order 1, order 2 (1,000 particles; on nkbase and sw, the average likelihood of four such filters) |
| e | ensemble Kalman filter at order 2 (400 members) |

c and d start from the estimate of e and then search without derivatives.  Because b and d can use starting points that
a user would not have (the truth), the tables say how often this changed the answer.

## Results
To come from `soak/recovery2/data/report2.txt`: accuracy and interval coverage, paired differences between methods,
measurement error cases, starting points, impulse responses in normal times and at the bound, and posterior sampling.

## Already measured (before the full run)
- **What the data can pin down.**  All 7 parameters on borrow; 15 of 16 on nkbase; 23 of 24 on sw.  The sizes of the
  measurement errors cannot be estimated for several series.
- **The ensemble filter can fail at the true parameters** (no likelihood): nkbase 4 of 12 datasets with 1% error, sw 1 of
  6, borrow none.
- **The particle filter can collapse without warning** on nkbase (6 of 120 seeds at 1,000 particles, none of 30 at 4,000).
  Averaging four filters' likelihoods removed it in the tests made.
- **One particle filter is too noisy to maximise** on nkbase: the estimate fitted the random draws (23.7 log points above
  the truth on those draws, about 10 when scored again with four filters).
- **On borrow the ensemble likelihood is 37 to 44 points below the particle filter's** at the same parameters.

## Not established
- Anything about the ranking of the methods, until the full run is in.
- How far results from these three models carry to others.

Details, commands and faults found: `soak/recovery2/PLAN.md`.
