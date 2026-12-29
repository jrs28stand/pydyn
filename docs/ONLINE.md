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

## When the proposal covariance stops moving

The kernel's covariance is recomputed from the particles each period until the effective number of particles falls below
`resampling threshold x number of PERIODS`; then it is frozen. A count of particles would be the natural comparison, but **pydyn keeps
Dynare's rule**: freezing is the harmful step, and comparing with the number of particles does it in the first period or two, with the
covariance still near the prior's. In the independent filter used for `online-student-weights` (exact posterior known) that rule gave
posterior standard deviations twice too large, with 5000 as with 50000 particles; Liu and West (2001), who never freeze it, gave ratios
of 1.04 and 0.99. The same harm can happen under Dynare's rule when the particles are few relative to the periods: a threshold of zero
(never freeze) is not reachable from a .mod file, `pydyn.online.online_filter(..., threshold=0)` does it from Python.

The run also stops when the last allowed resampling try succeeds. pydyn does the same.
