# The online particle sampler (`posterior_sampling_method='online'`)

This is the filter of Liu and West (2001), ported from Dynare 7.2's
`matlab/estimation/online/online_auxiliary_filter.m` (`pydyn/online.py`).

**Read the results with care.** The port is complete so that nothing of Dynare is missing. It is not a sampler we
recommend.

## What it is

One cloud of particles carries states and parameters together. It goes through the sample once, one observation at a
time. At each date it picks the particles that predict the observation well, moves their parameters a little, and weighs
them again. The cloud left at the end of the sample is reported as the posterior.

## Why the results need care

- **One pass.** The data are never revisited. There is no chain to run longer and no convergence test.
- **The particles die out.** Each resampling copies good particles and drops the others. With many parameters or many
  periods few distinct ancestors are left. The reported spread can then be far too small.
- **The parameter step is an approximation.** Liu and West shrink the cloud towards its mean and add a normal
  disturbance. This keeps two moments, not the shape of the distribution. The result does not converge to the exact
  posterior as the sample grows.
- **The disturbance can freeze.** When the effective sample size falls below a threshold, its covariance stops changing
  for the rest of the sample.
- **Nothing measures the error.** There is no acceptance rate, no marginal data density and no posterior mode.
- **It is sensitive to the last digit.** Resampling turns a difference of 1e-16 into a different set of particles. Two
  seeds, two machines or two solvers can give visibly different posteriors.

Before using a result, run it with more particles and see whether the answer moves. Compare with a Metropolis-Hastings or
SMC run when the model allows it. Dynare's own test uses 100 particles, which checks that the code runs and nothing more.

## Use

```
estimation(..., posterior_sampling_method='online', posterior_sampler_options=('particles', 5000));
```

| Option | Default | Meaning |
|---|---|---|
| `particles` | 5000 | particles |
| `liu_west_delta` | 0.99 | discount factor; closer to 1 moves the parameters less |
| `liu_west_max_resampling_tries` | 5000 | draws allowed to find a parameter vector at which the model solves |
| `second_resampling` | false | resample again after weighing |

Also honoured: `order`, the `particle_filter_options` for pruning, `nonlinear_filter_initialization` (1, 2 and 3),
`resampling_threshold`, `prior_trunc`, `prefilter` at order 1, and the three extensions of `docs/NONLINEAR_FILTERS.md`.
`filter_algorithm` is ignored, as in Dynare: the sampler has its own filter. There is no mode search and `mh_replic` is 0;
a `mode_file` gives the starting values. The classical smoother and forecast run at the posterior mean. The files are
`<dname>/online/parameters_particles-<t>.mat` and `parameters_particles_final.mat`; with figures on, the trajectories of
the parameters are plotted.

From Python: `Estimation(model, data=...).sample()` with the sampler chosen returns a `pydyn.online.OnlineResult`
(`particles`, the trajectories of the mean, median, standard deviation and 95% limits, and `frozen_at`).

## Stops

| Case | Why |
|---|---|
| `bayesian_irf`, `moments_varendo` and the other analyses of posterior draws | Dynare has no branch for this sampler and stops ("'pdraws' undefined") |
| Missing observations | Dynare's filter does not handle them |
| `prefilter` at order 2 and above | Dynare stops too |
| Pruning above order 3 | Dynare stops too |

## Closeness to Dynare

Octave mode uses Octave's random numbers. With uniform priors every draw is Dynare's (`tests/test_online.py`,
`tests/data/online`; Octave 8.4).

- **Orders 1 and 2 (with or without pruning):** the particles have Dynare's bits.
- **Order 3, small test model:** the particles agree to 1.2e-14 relative.
- **Order 3, Dynare's test `particle/dsge_base_Liu_West`:** stock Dynare does not repeat itself on this file. Its k-order library adds the
  jobs of its thread pool in the order of their memory addresses, also with one thread (`docs/HIGHER_ORDER.md`, "Rounding"). The last
  digits of the decision rules then change from run to run, and resampling amplifies them: two identical Octave runs gave `tau` 33.5 and
  80.7 as posterior mean (25 December 2026). With the jobs in the order they were made (`tools/fixed_order_korder_mex.sh`), two Octave runs
  are the same and pydyn's particles equal them bit for bit in all 50 periods. That run is the test's reference.

## Dynare bugs corrected

Sections of [DYNARE_BUGS.md](DYNARE_BUGS.md); `replicate_dynare_bugs=True` gives Dynare's results.

| Bug | What Dynare 7.2 does |
|---|---|
| [`online-student-weights`](DYNARE_BUGS.md#dynare-bug-online-student-weights) | The first-stage Student weights square the quadratic form a second time |
| [`online-pruning-states-stuck`](DYNARE_BUGS.md#dynare-bug-online-pruning-states-stuck) | At order 2 with pruning the pruned states are never moved forward |
| [`online-percentile-index`](DYNARE_BUGS.md#dynare-bug-online-percentile-index) | With `second_resampling` the run stops unless `particles` is a multiple of 40 |
| [`online-subplot-grid`](DYNARE_BUGS.md#dynare-bug-online-subplot-grid) | The figure stops the run for 3, 7, 8, 13, ... parameters |
| [`online-resampling-threshold`](DYNARE_BUGS.md#dynare-bug-online-resampling-threshold) | The kernel's variance is frozen |

## When the particles collapse

pydyn recomputes the variance of the Liu and West kernel from the particles in every period, as Liu and West do (Dynare freezes it:
[`online-resampling-threshold`](DYNARE_BUGS.md#dynare-bug-online-resampling-threshold)); the option
`options_.particle.resampling.threshold` therefore matters only with `replicate_dynare_bugs=True`. The price is that nothing keeps the
cloud open. With very informative data (small measurement errors, many periods, sharply identified parameters) a few particles can take
all the weight in one period; the variance of the cloud then goes to zero and does not come back. pydyn looks at the cloud after every
period, the last one included:

* **The run stops** ("the particles have collapsed") when the standard deviation of a parameter over the particles is not above one
  millionth of its value in the cloud drawn from the prior, before the first observation counts. Without this check a run could end with
  standard deviations of 1e-10. `replicate_dynare_bugs=True` leaves the check out, as Dynare has none.
* **A warning** (`pydyn.online.OnlineSpreadAdvice`, once per run) says that the reported spread is unreliable when the effective number of
  particles, `1/sum(w^2)`, is not above the number of parameters in some period: the kernel's covariance then rests on fewer points than
  it has dimensions. The run goes on, and its standard deviations and intervals are usually far too small, although far above the
  threshold for stopping. This is advice about the method, not a bug of Dynare, so it is given with `replicate_dynare_bugs=True` too.

A run without either message is not proved right. Other signs: a standard deviation that drops suddenly in the trajectory figure, and
results that change from one seed to another by more than their standard deviations. `second_resampling` and few particles make it much more likely: on a test model of 30
periods, 101 to 500 particles with `second_resampling` collapse in period 3, 2000 do not. More particles help. On such data use another sampler: random-walk Metropolis-Hastings
(the default), the slice sampler, TaRB or `hssmc` for a linear model; for a model at order 2 or above, `mh` with a particle filter. The
online sampler is of use where one pass through a long sample is all that can be afforded, with measurement errors that are not small.

The run also stops when the last allowed resampling try succeeds. pydyn does the same.
