# Particle filter for models with a bound (first and second order)

## What it is

A particle filter for models with **one** occasionally binding constraint, solved with the news method at order 1 or 2.
It estimates the likelihood without bias: apart from the model solution itself, the only error is simulation noise, which more particles reduce. The ensemble
filter (`docs/OBC_ENKF.md`) is faster but biased near a bound, however many members it has.

Code: `pydyn/obc_pf.py`. Tests: `tests/test_obc_pf.py`.

Dynare's own OccBin particle filter is another algorithm with another answer: `docs/OCCBIN_PPF.md` compares the two.

## How to use it

```python
e = OccbinEstimation(model, data=..., obc_filter="particle", obc_method="news", obc_order=2, obc_pf_particles=1000)
e.log_likelihood(theta); e.sample(...)
r = e.run_filter(theta)      # r.filtered, r.ess, r.binding_share, r.failed_periods
```

```
options_.occbin.obc_filter = 'particle';
options_.occbin.obc_method = 'news';
options_.occbin.obc_order = 2;
options_.occbin.obc_pf_particles = 1000;
```

| Option (`obc_pf_`) | Default | Meaning |
|---|---|---|
| `particles` | 1000 | See the accuracy tables. |
| `filters` | 1 | Number of independent filters whose likelihoods are averaged; each has `particles` particles. See "A filter that loses the state". |
| `seed` | 0 | The same random draws are used at every parameter vector. |
| `defensive` | 0.05 | Share of shocks drawn from their own distribution. |
| `blind` | 0.05 | Share of particles kept without looking at the period's data. |
| `dof`, `scale` | 8, 1.1 | Tails and width of the proposal. |
| `iterations` | 10 | Largest number of Gauss-Newton steps per side of the bound. |
| `burnin` | 0 | Constrained periods simulated before the sample. |
| `guided_start` | on | The starting particles are chosen with the first data in view. See "Start of the sample". |
| `look_ahead` | on | The next value of a series that begins late or has a gap guides the particles. See "Series that begin late or have gaps". Needs `guided_start`. |
| `initial_scale` | 1 | Standard deviations of the starting distribution, relative to the unconditional one (0 to 1). A smaller value changes the model's assumption about the start, and so the likelihood. Use it when many starting points have no solution, and keep one value throughout an estimation. |
| `max_failures` | 0.05 | Largest share of draws without a solution in one period before the point is rejected. |

Missing data are `NaN`: only observed rows are used, and an empty period adds nothing to the likelihood.

**Refused, with an error:** more than one constraint, no measurement error on an observed series, cubature, order 3,
OccBin's own solver, `obc_linearisation`, estimated initial states, `lik_init` other than 1, and the smoother (use
`obc_filter='enkf'`). In a `.mod` run `estimation` does not stop for this: the mode search and the chains run, and a
warning says that the smoothed and filtered variables and shocks are not computed. A `forecast` option is refused before
the mode search, as with every filter for an OccBin model.
`conditional_likelihood` and `dsge_var` are refused too (also by the ensemble filter): Dynare 7.2 computes them for the
linear model, without the constraint. Settings that the filter does not read (OccBin's filter options, Dynare's
`particle.*` options, the Kalman filter's tolerances, `obc_horizon_max`, simulation options) are named in a warning.

**Check your own model:** run two or three seeds and look at `r.ess`. If the smallest value is a few per cent of the
particles, use more.

## A filter that loses the state

**What can go wrong.** In a model with as many shocks as observables and little measurement error, the data almost fix a
particle's shocks once its state is given. If the few particles with a good state are lost by chance, every later shock is
inferred from a wrong state and, at second order, the error can grow without limit. On a medium-scale nonlinear New Keynesian
model (34 variables, 5 shocks, 5 observables, 1% measurement error, 150 periods) 6 of 120 seeds ended a few hundred to millions
of log points too low, all starting in a spell at the bound. The effective sample size stays healthy.

**The warning.** `r.shock_size` is the filtered mean of z'z / k for the k standardised shocks of each period: 1 on average if
all is well. pydyn warns if its mean over any 10 periods passes 3. Largest values measured: 1.6 in 72 healthy runs (two
medium and large models, three data sets each), 2.6 at badly fitting parameters far from the truth; 3.3 to 3,000 in 6 collapsed runs (a seventh
stopped with likelihood zero). It cannot tell a lost state from parameters that fit terribly, and it misses mild cases: one run 30
points too low had 1.4.

**The remedy.** `obc_pf_filters = 4` runs four filters with different seeds and averages their likelihoods (not their logs). The
mean is unbiased like each filter, and a collapsed filter counts as nothing. Same model, same cost:

| | Seeds | Collapsed | Spread of the log likelihood (sd) |
|---|---|---|---|
| 1 filter of 1,000 particles | 120 | 6 | 3.6 without the collapsed runs |
| 1 filter of 4,000 | 30 | 0 | 2.2 |
| 4 filters of 1,000 | 30 | 0 | 1.6 |

A filter that ends without a likelihood (too many draws without a solution) counts as zero in the mean; the point is rejected
only if all of them do. `r.filters` holds the log likelihood of each filter: if one is far below the others, use more. The default
stays one filter because averaging multiplies the cost, and smaller models did not need it.

## Start of the sample (changed on 25 December 2026)

**Repeat earlier estimates of models with many persistent states.** Their likelihood was far too low in the first period, and
`r.ess` did not show it. Small models are not affected: on NKM (7 states) the likelihood is the same within its noise.

**What was wrong.** The starting particles came from the unconditional distribution and ignored the data. With roots near one it
is many times wider than one period's shocks, so hardly any particle was near the first data. Test model: 21 states with
roots 0.985 and 0.99, 12 series, 60 periods, no bound in reach, exact value from the Kalman filter:

| Particles | Before: mean error | Now: mean error / sd / largest |
|---|---|---|
| 250 | -62 | -0.4 / 1.1 / 2.0 |
| 500 | -49 | -0.1 / 0.7 / 1.4 |
| 1,000 | -43 | -0.1 / 0.6 / 1.4 |
| 2,000 | -38 | -0.1 / 0.4 / 1.0 |

**What the filter does now.** It draws the starting particles from their distribution given the first data. That distribution is
computed from linear models: one without the bound, and one for each length of a spell at the bound that starts in the first period. Each
gets a share according to how well it explains the data. A share `defensive` still comes from the unconditional
distribution. Weights correct for all this, so the likelihood estimate stays unbiased. It works at orders 1 and 2, and also if the
first periods have no data.

**Why the spells matter.** With the model without the bound alone, samples that start at the bound became much worse: on `nk` with 50
particles the standard deviation was 3.3, against 0.5 with the old start. With the spells it is 0.1.

**Checks.** Mean likelihood ratio to the exact value: within 2.2 standard errors of 1 in 24 linear set-ups with 10 to 50 particles, and
1.000 to 1.003 (se 0.003) on `nk` samples that start at the bound. Extra time: about 0.04 s per likelihood on NKM.

**What it does not cover.** With `burnin` the old start is used. If the model
often has no unique solution at the bound, single draws can dominate a period. Series that begin later: next section.

**A second change: the side of the bound has random numbers of its own.** Particles and sides were chosen by one evenly spaced
sweep. If all particles have exactly the same weight, all take the same side, and in 5% of such periods all draws ignore the data. In a
constructed case (all particles start at one point) this happened in 6.5% of 400 runs and cost 2 log points. We did not see it in ordinary runs.

`guided_start = false` gives the old start. In Python, `regime_particle_filter(..., guided_start=False, one_sweep=True)` gives the old results exactly.

## Series that begin late or have gaps (26 December 2026)

**What was wrong.** The start used the first period with data only. A series that begins later and says much about a persistent state found
particles that nothing had guided. The likelihood was then far too low in the period in which the series begins. A series that is missing for
many periods and returns has the same problem.

**What the filter does now.** While a series is missing, its next value already guides the particles. For each period the filter computes the
density of that next value given the state variables, called psi. It is used in three places:

- the start: the starting particles are drawn given the first data and the first values of the late series;
- each period: the search for the shocks treats the later value as one more observation, with a large error;
- the weights: they are multiplied by psi of the new state and divided by psi of the old one. When the value has arrived, psi is 1.

The factors cancel over the sample, so the likelihood estimate stays unbiased, however poor psi is. This is a *twisted particle filter*. The general
method and the proof are in Guarniero, Johansen and Lee (2017); see also Heng, Bishop, Deligiannidis and Doucet (2020), and Lin, Chen and Liu (2013) on looking ahead
in general. They learn psi from repeated runs. pydyn takes it from the model's linear solution without the bound.

**Three protections.** At the bound the linear solution is wrong. Each of these was needed or costs nothing:

- psi takes account of what the other series show until the value arrives. Without this the filter blamed the wrong state: in 2 of 8 small data sets the noise was
  4 to 6 times larger than without the look-ahead.
- After a period without any data, psi covers only the series that were already missing before it or are still missing in the next period with data. With all series in psi, samples at the bound
  became much worse (`nk`: standard deviation 1.9 instead of 0.5).
- 5% of psi does not depend on the state. No particle is ruled out by the linear forecast. (30% gave the same noise.)

**Results.** Test model of the previous section: 21 states, 12 series, 60 periods, no bound in reach. Error against the exact value, mean / standard deviation:

| | 500 particles: before | 500: now | 2,000: before | 2,000: now |
|---|---|---|---|---|
| 4 series begin in period 21 | -2.4 / 2.3 | -0.6 / 0.8 | -0.3 / 1.0 | 0.1 / 0.3 |
| 8 series begin in period 21 | -27.6 / 18.6 | -0.3 / 0.7 | -15.1 / 5.1 | -0.1 / 0.5 |
| 8 series missing in periods 21-40 | -6.3 / 3.1 | -0.5 / 0.6 | -3.8 / 1.8 | 0.1 / 0.3 |
| All series from the start (nothing changes) | -0.4 / 0.8 | -0.4 / 0.8 | | |

12 seeds with 500 particles, 6 with 2,000. No single period's term is off by more than 0.3 (root mean square, 500 particles); before, up to 32.

The same model with the bound in reach (order 1, 500 particles, 40 periods, 8 series begin in period 21, 8 seeds; no exact value). Standard deviation without / with the look-ahead:
8.2 / 0.4 if the sample starts at the bound, 9.8 / 1.4 if the series begin during a spell at the bound. The mean rises by 12 and 15 log points.

**Small models gain little.** On `nk` and NKM (orders 1 and 2, late series, gaps, a series observed every third period, series that begin during a spell at the bound) the noise is the
same within its uncertainty. In samples of 10 periods that start at the bound, with a gap that runs into two periods without data, it was 5 to 11% larger with the look-ahead (standard deviation 0.23
instead of 0.21, 20 particles).

**Terms by period.** Inside such a stretch the particles know later data. The density of a single period and the filtered means must not. They come from a second run without psi through the
stretch, from the same particles. The period in which the last missing value arrives gets the rest, so the sum is the better estimate. `presample` and
`r.lik` therefore keep their meaning. `r.ess`, `r.shock_size`, `r.unguided` and `r.failed_periods` describe the run that gives the likelihood.
In an estimation only the sum is needed, and the second run is left out unless `presample` ends inside a stretch. `e.last_result` then holds `NaN` for the periods of a stretch: use `e.run_filter(theta)`.

**Time.** In an estimation 0 to 9% more: NKM with 1,000 particles 0.86 s before and now if output begins in period 21, 0.80 and 0.83 s if inflation is seen every third
period (order 2: 1.20 and 1.23, 1.12 and 1.22). `run_filter` adds the second run: 1.02 and 1.37 s (order 2: 1.44 and 1.96).

**When nothing changes.** Without a late series or a gap the results are the same bit for bit. This also holds if all series miss the same periods, or if a series ends early.
`obc_pf_look_ahead = false` gives the earlier numbers in every case.

**Checks.** Mean likelihood ratio to the exact value with 20 particles and 2,000 seeds: 30 linear cases (orders 1 and 2; late, gap, empty first periods, often missing; correlated measurement errors;
`initial_scale` 0.4; a burn-in) and 8 `nk` cases that start at the bound (exact value on a grid). The deviations from 1 are 0.8 standard errors in root mean square and 2.7 at most;
that case gave 0.992 (se 0.012) with 6,000 new seeds. The 8 cases with a gap that runs into periods without data gave 1.000 to 1.005 (se 0.006). Compiled and numpy code agree to 1e-7. The bootstrap filter of the package `particles` (N. Chopin), which shares no code
with pydyn, agrees on `nk` at the bound and on a linear model (`tests/test_obc_ahead.py`; skipped if the package is not installed).

**What it does not cover.** The ensemble filter and the guided reference filter (`enkf.particle_filter`) do not look ahead. With `burnin` the start still ignores the data; psi only weights it. The filter takes one constraint, as before.

**Tried and left out: looking ahead at all later data.** The same method can use every later observation in every period. Standard deviation of the log likelihood:

| | Without | All later data, weights only | All later data, weights and search |
|---|---|---|---|
| 21 states, no bound, 500 particles | 0.83 | 0.55 | 0.27 |
| `nk`, order 1, two data sets, 200 | 0.21, 0.25 | 0.22, 0.27 | 0.20, 0.24 |
| NKM, order 1, 300 | 0.42 | 0.38 | 1.10 |
| NKM, order 2, 300 | 0.48 | 0.39 | 1.32 |
| NKM, 13 periods in which the bound starts to bind, 200 | 0.13 | 0.15 | 1.04 |
| NKM, inflation missing in periods 41-70, 300 | 0.47 | 1.37 | - |

It helps a lot in a linear model. Where the bound starts to bind the linear forecast of the coming periods is wrong and the filter becomes much worse. Looking one or four periods ahead brought nothing
(0.53 and 0.42 on NKM). These figures used an earlier form of psi for the missing values. The medium-scale model of "A filter that loses the state" was not available for this test.

**Sources.** P. Guarniero, A. M. Johansen, A. Lee (2017), The iterated auxiliary particle filter, *Journal of the American Statistical Association* 112 (arXiv 1511.06286).
J. Heng, A. N. Bishop, G. Deligiannidis, A. Doucet (2020), Controlled sequential Monte Carlo, *Annals of Statistics* 48(5) (arXiv 1708.08396).
M. Lin, R. Chen, J. S. Liu (2013), Lookahead strategies for sequential Monte Carlo, *Statistical Science* 28(1), 69-94 (arXiv 1302.5206).

## Shock variances that change (`heteroskedastic_shocks`, 30 December 2026)

With the estimation option `heteroskedastic_filter` period t has its own covariance matrix, period 1 included. It enters the search for each
side of the bound, the draws and their weights, the guided start (also when the data begin later) and the look-ahead. The decision rules and the
distribution before the sample keep the ordinary variances. Checks (`tests/test_het_bound_filters.py`): with a bound that binds, against the exact
likelihood of `nk_occ.mod` at orders 1 and 2 with complete data, gaps and a series that begins late (within 0.5 with 500 particles; ignoring the
option would be off by more than 2); mean likelihood ratio 1 within its error with 30 particles and 300 seeds.

A period in which every shock is switched off moves all particles by the rules alone. If the data do not agree, the estimate becomes noisy: on
a small linear model the standard deviation of the log likelihood with 400 particles rose from 0.07 to 0.7, and to 1.2 with a series that
begins late. It stays unbiased. More particles help; the ensemble filter does not have this problem.

## How it works

Each period, for each particle:

1. **One search per side.** Gauss-Newton steps look for the shocks that explain the data with the bound binding this period,
   and again with it not binding. Each search stays on its side. Derivatives are analytic, with the solver's active set fixed.
2. **Weight of each side.** The linearised problem is a normal distribution cut off at the bound. Its mass estimates the
   probability of the period's data on that side.
3. **Choice of particles.** Last period's particles are resampled with these masses, so with a look at the current data.
4. **Draw.** Shocks come from a Student mixture over the two sides plus 5% prior draws. Which of the three a particle uses is decided by an evenly spread sequence of its own.
5. **Weights** use the full mixture density and the true model solution. A poor proposal adds noise, not bias.

Draws without a solution get weight zero and are counted (`failed_members`). In the search, points that the fast solver
cannot settle are skipped without the complete regime search. On `bf` this gave the same likelihood 50 times faster.

**Start of the search (23 December 2026).** The search starts from the shocks that fit the data if there were no bound. If the
model has no solution there, it starts from a half, a quarter or none of those shocks. Before this fix it gave up, and all
particles of that period were drawn blind. On NKM (order 1, bound binding 21% of the time) this happened in one period at one
of seven parameter vectors: the likelihood varied over seeds with a standard deviation of 3.0 and was 5 log points too low on
average. With the fix: 0.35. More particles, more steps, more blind draws or a wider proposal did not help. `unguided` in the
result is the weight of the particles for which the search found nothing; a warning is given if it passes one half.

**No integer programme in the search (23 December 2026).** Under `lcp` too, a search point that the active-set solver leaves open
now counts as unsolved. Before, each one went to the integer programme: on NKM with a frequently binding bound, one likelihood
with 500 particles took 25 to 68 s of processor time at one of the parameter vectors in pydyn, and now takes 4 s with the same
value. Only the proposal depends on this; the weights still use the complete solver.

At order 1 away from the bound, with a normal proposal, all weights are equal: this is the conditionally optimal filter.

## Why the earlier guided filter failed (`nk_occ.mod`, order 2)

This model has one state, so its likelihood can be computed exactly on a grid. Errors of the guided filter (3,000
particles, up to -63) come almost entirely from one or two periods in which the bound **starts** to bind.

| Candidate cause | Finding |
|---|---|
| Search stops on the wrong side of the kink | **The cause.** After its two steps, 11-50% of proposals in entry periods are over 3 sd from the true mode; after ten steps, none. |
| Previous particles chosen without the data | Minor: ideal effective share 0.88-0.94 on average in entry periods, 0.20 at worst in any period. |
| Several modes | At most 9% of sampled particles in entry periods, usually none. |
| Data far in the tail | No: shocks of 1-2 sd in the median entry period, 3.2 at most. |
| Flat directions at the bound | Not tested by this diagnosis (the rate is not observed); see "Observed policy rate" below. |

**Four steps instead of two repair most of it.** `enkf.particle_filter(..., proposal='guided', newton=4)`, 1,000
particles, two `nk` datasets, 10 seeds: error 0.04 and 0.06, sd 0.20 and 0.17, against -40 and -35 (sd 32 and 26) with two
steps. Four is the default since 23 December, there and in the ensemble filter's `density='importance'`.

What the regime-by-regime filter adds to that, 12 seeds (4 for `bf`), order 2, ME 1% unless stated:

| | New: sd / smallest effective size / s | Guided, 4 steps |
|---|---|---|
| `nk`, rate observed (500) | 0.14 / 377 / 1.6 | 0.31 / 229 / 1.3 |
| `nk`, ME 0.1% (500) | 0.13 / 414 / 1.8 | 0.26 / 170 / 1.4 |
| `nk`, `sig` 0.008 (500) | 0.26 / 408 / 1.8 | 0.43 / 271 / 1.5 |
| `nk`, `sig` 0.004 (500) | 0.21 / 407 / 1.3 | 0.30 / 70 / 1.1 |
| NKM, 28% binding (1,000) | 0.39 / 789 / 4.8 | 0.67 / 12 / 4.7 |
| `bf` (500) | 0.38 / 388 / 2.7 | 0.43 / 32 / 7.2 |

So it gives 1.1 to 2.2 times less noise for similar time (less time on `bf`) and steadier weights: a refinement, not
the main cure.

## Accuracy

**Exact references.** Order 1, bound never binding, with and without gaps: mean error within 1.6 standard errors of the
Kalman filter. Five-period `nk` samples that enter the bound, 1,500 seeds: mean likelihood ratio to the exact value
0.997-1.000 (se 0.004) at 50 particles, 1.013-1.022 (se 0.009) at 10. Sixty periods, 500 seeds: 1.007 (se 0.009). A
bootstrap filter (100,000 particles, 40 seeds) agrees with the grid: 0.996, 1.001, 1.009 (se 0.008-0.018).

**Order 2 with the bound**, 20 seeds, measurement error (ME) as a share of variance. "Guided" is the old filter with its default two steps, given about
the same processor time as 1,000 particles.

| Model, share of periods binding | ME | sd at 200 / 500 / 1,000 | Mean error at 1,000 | Guided: mean error / sd |
|---|---|---|---|---|
| nk, 15-38% (4 datasets) | 1% | 0.22-0.30 / 0.11-0.20 / 0.10-0.13 | -0.06 to 0.02 | -5 to -29 / 7 to 31 |
| | 5% | 0.24-0.40 / 0.22-0.25 / 0.14-0.17 | -0.08 to -0.06 | -1.4 to 0.0 / 0.4 to 2.3 |
| | 25% | 0.30-0.40 / 0.22-0.25 / 0.13-0.20 | -0.10 to -0.05 | -0.1 to 0.0 / 0.14 to 0.23 |
| NKM, 4-7% (2 datasets) | 1%, 5% | 0.36-0.51 / 0.32-0.45 / 0.15-0.22 | -0.02 to 0.06 | -0.06 to 0.10 / 0.23 to 0.38 |
| NKM, 7% (1 dataset) | 25% | 0.58 / 0.53 / 0.30 | -0.08 | -0.06 / 0.27 |
| NKM, 24-28% (2 datasets) | 1%, 5% | 0.56-0.95 / 0.33-0.46 / 0.22-0.47 | -0.01 to 0.06 | -0.05 to 0.03 / 0.16 to 0.49 |

The smallest effective sample size was 73-85% of the particles throughout. `nk` errors are against the exact value; the
mean errors share one set of 20 seeds, and 60 other seeds gave -0.02 (se 0.02). NKM errors are against two runs of 8,000
particles, which agree with one run of the guided filter with 15,000 to within 0.35. **On NKM the old guided filter was
already as good for the same time in these runs.** The large gain is on models like `nk`, where two steps fail badly.

- **NKM, `regime` formulation** (28% binding, 12 seeds): sd 1.04 at 200 and 0.35 at 500; mean at 500 as with `lcp`.
- **Likelihood differences**, common draws, 10 seeds. `nk`, 7 parameter vectors, 500 particles: sd 0.08-0.20, mean error
  at most 0.09. NKM, 6 vectors about 4% away, 28% binding: sd 0.31-0.74 at 500 and 0.17-0.52 at 1,000, mean error at
  most 0.54 and 0.22. Independent draws: `nk` 0.17-0.25; NKM 0.93-1.23 and 0.44-0.64.
- **Observed policy rate** (`nk`; rate flat at the bound; also rate plus inflation every 4th quarter): sd 0.14-0.33 at 500.
- **Small ME** (`nk`, 500 particles): sd 0.13 at 0.1% and 0.17 at 0.01% of variance.
- **`bf`**, 1% ME: means within 0.13 at 500, 1,000 and 4,000 particles, orders 1 and 2; sd 0.15-0.17 at 1,000. About 4%
  of draws have no solution in the worst period. In rare runs one period kept almost no effective particles; at 500
  particles and order 2 this raised the sd to 0.49. Hence the default of 1,000.

## Speed

**29 December 2026.** The compiled search took at most 8 observed series and 8 shocks; larger models ran the Python code without a word. The limit is now 32.
At order 1 the derivatives of a regime are computed once, and the model's transition is compiled at both orders. Milliseconds of processor time per
likelihood, old and new code in turn on a busy machine; the same draws, log likelihoods equal to 1e-13 of their size:

| | before | now |
|---|---|---|
| NKM, 500 / 1,000 particles, order 1 | 413 / 828 | 249 / 404 |
| NKM, 1,000 particles, order 2 | 1,209 | 790 |
| Smets-Wouters with the bound (7 series), 500 particles, order 1 | 1,022 | 373 |
| the same with a financial block (10 series), 500 particles, order 1 | 4,006 | 457 |

The figures of 24 December:

Measured on 24 December 2026, after the search, the draws and the solver were compiled (`_ckernels/obc.c`, default mode; one run each on a busy
machine). Seconds of processor time per likelihood at order 2, 1% measurement error:

| Particles | 200 | 500 | 1,000 | 1,000 before |
|---|---|---|---|---|
| `nk` (150 periods) | 0.29 | 0.48 | 0.74 | 2.2 |
| NKM, `lcp` (120 periods) | 0.27 | 0.65 | 1.3 | 5.7 |
| NKM, `regime` (120 periods) | 0.38 | 0.82 | 1.6 | about 11 |
| `bf` (100 periods) | 0.25 | 0.54 | 1.1 | - |

The same draws give the same likelihood to about 1e-11; `PYDYN_REGROUP=0` runs the Python code. The older figures, with the MCMC run:

Seconds of processor time per likelihood at order 2, with 200 / 500 / 1,000 particles: `nk` (150 periods) about 1.0 / 1.6 /
2.5; NKM `lcp` (120 periods) 1.5 / 2.6 / 4.6; NKM `regime` 2.6 / 5.9 / not measured; `bf` - / 2.8 / 5.4. The ensemble
filter takes 0.25 to 1.7 with 400 members. A 200-draw MCMC run on NKM (`lcp`, 200 particles) took 256 s and accepted 16%.

## Not established

- Models with many more states or shocks (tested: at most 7 states and 3 shocks), and spells much longer than these.
- Parameter recovery and long MCMC chains beyond one model: `docs/OBC_RECOVERY.md` tests recovery on NKM (4 parameters,
  10 simulated data sets per design) and runs one chain of 4,000 draws. The likelihood is noisy but fixed for a given seed, so it has small jumps in the
  parameters: use a sampler or a derivative-free optimiser.
- Whether a smoother built on these particles would work.
- NKM has no exact reference: the agreement is between two particle filters on the same model solution.

## State / next step

**Decision: GO** (22-23 Dec 2026). The three conditions hold on both models at 1,000 particles: sd at most 0.47, differences
stable to about 0.5, means equal to much larger runs. Done: filter, option, refusals, tests, comparison, MCMC smoke run, and
the ensemble filter's errors re-measured against exact values. Most of the gain on `nk` comes from
longer searches, which the simple guided filter can also have. Four steps are now its default (and that of the ensemble
filter's `density='importance'`). An independent exact calculation on two further `nk` data sets, complete and with gaps, gave errors within 0.06 (sd 0.08 to 0.10)
at 1,000 particles.

## Results from before 30 December 2026

The starting values of the members (particles) and correlated shocks are drawn through a root of their covariance matrix. Since 30 December 2026 this root is taken with every variable
in units of its standard deviation. The distribution is the same, but the draws are others: log likelihoods move within their random error, and earlier numbers are not reproduced digit
for digit. Finish an estimation with the version it was begun with. The change matters for models with variables in very different units: before, the likelihood lost digits there (a
change of a parameter by 1e-10 moved it by 0.01 in a test with two variables 100,000 times larger; now by 0.0005) and depended on the units.
