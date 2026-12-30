# Ensemble Kalman filter (occasionally binding constraints and second order)

## What it is

A filter and smoother that only needs to *simulate* the model. Each period it moves N members forward with their own
shocks, takes the mean and covariance of the members, evaluates a Gaussian density of the **observed** series and shifts
every member by a Kalman-type update. The idea for DSGE models with a lower bound is Boehl and Strobel's (JEDC 2024);
`pydyn/enkf.py` carries econsieve's MIT notice.

**The likelihood is an approximation that more members do not remove.** It is exact only for linear Gaussian models.

## When to use it, and when not

| Situation | Advice |
|---|---|
| First order with bounds | Prefer the piecewise linear Kalman filter (the default): in our checks it agreed with a particle filter far better. |
| Second order with bounds | Use the particle filter, `obc_filter='particle'` (docs/OBC_PARTICLE.md; one constraint, needs measurement error). This filter is faster but its likelihood is biased, less so with `density='importance'`. It is the choice for two constraints or a smoother. |
| Second order without bounds, missing data | Agreed with a particle filter on the small NK model; failed on a strongly nonlinear toy model. `nlkf`, `sis` and the other nonlinear filters accept gaps too: see `docs/NONLINEAR_FILTERS.md`. |
| Strongly nonlinear observables (squares dominate) | Do not use it. |

## How to switch it on

OBC models (first or second order, `obc_method='news'`; OccBin's own solver at first order):

```python
e = OccbinEstimation(model, data=..., obc_filter="enkf", obc_method="news", obc_order=2,
                     obc_enkf_members=400)
e.log_likelihood(theta); e.smoother(theta); e.mode(); e.sample(...)
```

```
options_.occbin.obc_filter = 'enkf';
options_.occbin.obc_method = 'news';
options_.occbin.obc_order = 2;
options_.occbin.obc_enkf_members = 400;
```

Smooth second-order models (pruned rule): `filter_algorithm='enkf'` with `enkf_<option>` keywords, or in a .mod file
`estimation(order=2, filter_algorithm=enkf, ...)` (or `options_.particle.enkf = true;`) and `options_.particle.enkf_members = 400;`.
Their smoother is `e.smoother(theta)`; the `smoother` option of the `estimation` command gives a warning and does nothing.

Missing observations are `NaN`. A period with nothing observed is propagated with shocks and adds nothing to the
likelihood. The defaults of existing runs are unchanged.

## Options (`obc_enkf_` or `enkf_` prefix)

| Option | Default | Reason |
|---|---|---|
| `members` | 400 | Boehl and Strobel's number. Seed sd of the log likelihood, 1% ME: NKM 0.62 / 0.27 / 0.135 / 0.059 at 100 / 200 / 400 / 1000; bf 0.74 / 0.38 / 0.28 at 100 / 200 / 400. |
| `update` | `sqrt` | Deterministic. `perturbed` (random measurement errors) gave the same seed noise and results within 0.07 in likelihood differences on NKM and bf, and no difference without ME. Published work finds the random version more robust for strongly non-Gaussian forecasts; we did not see that consistently. |
| `draws` | `lhs` | Latin hypercube. Seed sd on NKM: lhs 0.135, Sobol 0.28, random 0.45. |
| `moment_matching` | on | Draws have mean 0 and covariance I in the sample. |
| `orthogonal` | on | Shocks are uncorrelated in the sample with the state variables and last period's shocks. A linear model (no bound) then gets the exact filter and smoother for any N above the number of states and shocks. A model with a bound does not, even where the bound is never reached: a small simulation error stays. In a small model with its bound out of reach the log likelihood was off by at most 0.40 / 0.09 / 0.06 / 0.05 at 50 / 200 / 1000 / 4000 members (12 seeds). Seed sd on NKM 0.135 against 0.52 without. |
| `seed` | 0 | The same draws are used at every parameter value. |
| `max_failures` | 0.05 | Largest share of members that may have no solution in one period before the point is rejected. See below. |
| `guided_start` | on | With `density = importance` only: the density of the first period uses members chosen with the first data in view (below). |
| `clip` | 0 (off) | Pulls in members far outside the 2.5–97.5% range. Try it if results get worse with more members. |
| `rotation` | off | Random rotation of the square-root update. No clear gain. |
| `unbiased` | off | Ghurye–Olkin density. No gain found. |
| `burnin` | 0 | Extra constrained periods before the sample. It adds periods; it does not shorten the simulation of the start at order 2 (`start_periods`). |
| `start_periods` | 200 | Order 2 only: periods without the bound that are simulated to draw the first ensemble. The first-order states start from their exact distribution, the second-order ones at their mean; these periods spread them out. Fewer cost less: with 52 states and 23 shocks the 200 periods took 0.64 of 1.65 seconds of a likelihood. On NKM 20 periods in place of 200 moved the log likelihood by at most 0.10 (its sd over seeds: 0.19), 1 period by 0.28. With strong second-order terms and slow states it matters much more: on a Smets-Wouters model with products in five equations 100 periods moved it by 14 on average, 20 by 142 (sd over seeds 7). Try your model before changing it. |
| `initial_scale` | 1 | OBC models only: standard deviations of the starting distribution, relative to the unconditional one (0 to 1). With states near a unit root many starting members may have no solution at the bound, and the point is rejected; a smaller value avoids that. It changes the model's assumption about the start, and so the likelihood. |
| `density` | `gaussian` | `importance` needs ME on every series. Needs a proposal search of four steps (since 23 December; with the earlier two it was badly wrong near a bound). On the small NK model at order 2 with the bound, 6 data sets against exact values: rms error of likelihood differences 0.7 to 0.9 against 5.4 to 5.6 for `gaussian`; level within 5.1 against 24 to 56. The NKM and bf figures with four steps are in docs/OBC_RECOVERY.md (study 1); the `importance` column of the first-order table below is older, measured with two. For final results use the particle filter (docs/OBC_PARTICLE.md). |

**Why `gaussian` is the default (settled 23 December 2026).** Near a bound `importance` is usually more accurate. Rms error of
likelihood differences, three data sets each, 1% measurement error (measured in pydyn, `gaussian` against `importance`): nk 1.7-2.2
against 0.5-0.7, NKM 0.6-3.1 against 0.15-1.15, bf 9.4 against 5.1. But it was twice as bad on one bf data set (8.2 against 3.8;
the sampler is not the cause, the ensemble after its Gaussian updates is wrong, and `gaussian`'s errors happen to cancel there), costs 3 to 8 times more, needs measurement error on every series, and adds noise where the bound never binds.

**The first period with `importance` (changed on 26 December 2026).** The members of the start ignored the data. With many persistent states
hardly any of them was near the first data, and that period's density was far too low. Repeat such estimates. Test model as in
docs/OBC_PARTICLE.md (21 states, 12 series, 60 periods, no bound in reach), error against the exact log likelihood:

| Members | Before: mean / sd | Now: mean / sd | Seconds, before / now |
|---|---|---|---|
| 400 | -51 / 18 | -0.2 / 0.8 | 3.5 / 4.0 |
| 2,000 | -33 / 10 | -0.2 / 0.3 | 19.8 / 19.6 |

Only this one density changes. Separate members are drawn for it, as the particle filter draws its start (docs/OBC_PARTICLE.md, "Start of the sample"). The
ensemble itself, its filtered values and all later periods are the same as before. On `nk`, at the bound, the mean ratio of this density to the
exact value is 1.001 to 1.026 (at most 1.8 standard errors from 1; 50 members, 500 seeds). It also works with two constraints, at order 2 and
for smooth models (`enkf_guided_start`). Not covered: `burnin` and `obc_method = 'occbin'`, which keep the old start. The default `gaussian` density never had the
problem (error -0.01 on this model) and is unchanged.

The same start is used by the reference filter `enkf.particle_filter(..., proposal='guided')` (2,000 particles: -46 before, -0.2 now; `guided_start=False` gives
the old results).

## Design notes

- **`filter_initial_state`**: the block gives the mean of the states before the sample, exactly the stated value, at order 1 and 2 (at order 2 without the
  mean of the second-order part); the covariance stays the unconditional one. The particle filter (docs/OBC_PARTICLE.md) does the same.
- **Initial ensemble**: the unconditional distribution of the unconstrained model (order 1: Lyapunov; order 2: also the
  pruned second-order states). A bound that binds often makes this inaccurate; `burnin` runs constrained periods first.
- **Update**: one linear gain for all carried components (first-order, second-order, news effects, totals). Updated
  members therefore need not satisfy the model's nonlinear identities exactly.
- **Draws and reproducibility**: the shocks are orthogonalised against the *state variables* and last period's shocks
  only, with a smooth damping of nearly dependent directions (no rank cut-off).
  Orthogonalising against every carried row was tried and removed: at second order the nearly dependent second-order rows
  magnified rounding, and the likelihood differed by about 1 between processes at the same parameters.
- **Smoothness in the parameters**: with `lcp`, smooth at steps of 4e-7. With the `regime` formulation (the `auto` choice
  for models such as NKM) a member can jump when it changes regime; with orthogonal draws that moves all draws, and the log
  likelihood jumps by up to about 0.01. This is harmless for MCMC but can stall a gradient optimiser (seen on one of eight
  simulated datasets, with an earlier version of the orthogonalisation; the jumps themselves remain). Then use `mode_compute=7` or `8`, `obc_enkf_orthogonal=False` (no visible jumps, about 4 times the
  seed noise), or `obc_formulation='lcp'` where its approximation is acceptable.
- **Failed members**: if some members have no solution, the batch is split to find them, they are replaced by other
  members, and the number is recorded (`failed_members`, `failed_periods`). More than `max_failures` in one period rejects
  the point. On `bf` about 25–40 member-periods fail per 100 periods (at most 1.25% of members in one period). A longer news
  horizon (80, 160) did not change this, and the integer programme (`obc_milp_time_limit = 5`) found no solution either
  while taking about 150 times longer.
- **Smoother**: ensemble Rauch–Tung–Striebel; shocks are smoothed by the same regression. `piecewise` is the replay of the
  mean smoothed shocks and `replay_gap` how far it is from the mean smoothed states.

## Differences from Boehl and Strobel / econsieve

- Missing data, and any number of shocks and observables.
- Shocks and measurement errors are drawn independently. econsieve uses the same random numbers for both (measured
  correlation 1.000).
- Square-root update by default (econsieve: random); Latin hypercube, moment-matched, orthogonalised draws.
- Smoothed shocks. **Not implemented**: their nonlinear path adjustment of the smoothed states (NPAS).

## Accuracy evidence

The seed-noise, particle-filter and toy-model figures were measured before the last two changes to the orthogonalisation
(state variables only, then smooth damping). These change the draws, not the method; they have not been rerun. The linear,
econsieve, reproducibility, recovery and speed results are from the current code, except that recovery's four
far-from-the-bound datasets predate the damping.

**Linear Gaussian model** (120 periods; no gaps, random gaps, empty periods, one series every 4th; with and without ME;
N = 20 to 10,000; both updates): log likelihood within 2.4e-8 of the Kalman filter, smoothed states and shocks within
1e-9. Without orthogonalisation the error falls slowly with N (gaps, lhs: 2.9 at N=100, 0.3 at N=10,000).

**Same draws as econsieve**: linear model, likelihood difference 2e-13; NKM with the bound, 7e-13. econsieve's test is in
`tests/test_enkf.py`, skipped unless `PYDYN_ECONSIEVE` points to `tenkf.py`.

**Missing runs**: over 12 empty periods the forecast standard deviation was 0.97–1.03 times a long Monte Carlo's
(NKM orders 1 and 2, bf order 1).

**First order with the bound**, against a guided particle filter (4000 particles):

| Model, ME (share of variance) | EnKF 400: level error / rms error of differences | with `importance` (two search steps; four: docs/OBC_RECOVERY.md) |
|---|---|---|
| NKM 1% | −10.2 / 2.9 | −0.3 / 0.65 |
| NKM 5% | −9.2 / 2.2 | −0.3 / 0.61 |
| NKM 25% | −5.4 / 1.2 | −1.4 / 0.54 |
| bf 1% | −16.4 / 9.3 | −7.3 / 2.5 |

The piecewise linear Kalman filter on NKM 1%: level 0.19, differences 0.51. The errors are the same with 4000 members.
They come from a few periods where the data enter the bound, far in the tail of a Gaussian forecast. Without ME there
is no particle-filter reference: the three filters differ (NKM: PKF and inversion are 8–11 above the EnKF, differences
rms about 3; bf: EnKF 577, inversion 552, PKF 603).

**Second order, small NK model** (`nk_occ.mod`, one shock, two observables, 150 periods, ME sd 10%, 3 datasets ×
full / random gaps / one series every 4th; differences are between `rho` 0.80 and 0.83):

| | level error (medians) | rms error of a likelihood difference (400 members) | largest |
|---|---|---|---|
| without the bound, `sig` 0.004 and 0.006 | within 0.35 | 0.14 to 0.8 | 1 |
| with the bound, `sig` 0.004 (binds 11–31%) | −31 to −39 | 2.4 to 4.7 | 8 |
| with the bound, `sig` 0.006 | −43 to −48 | 4.7 to 6.9 | 11 |

2000 members are no better. **The rows with the bound are measured against the exact likelihood** (one-dimensional
quadrature: this model's state is one number). They replace figures against a guided particle filter with 20,000 particles,
which was itself off by 0.6 on average and 4.7 at most in level, and by 1.4 (rms) and 5.2 at most in differences; the
conclusions do not change. With 3000 particles that filter was off by up to 63; four
Gauss-Newton steps (`newton=4`) instead of two cure this. The rows without the bound still use a
3000-particle reference. `density='importance'` had rms errors of 41 to 118 in differences with the bound, because its search took two steps; with four (the setting since 23 December) they are 0.7 to 0.9 (see the options table).
With one constraint, `obc_filter='particle'` (`docs/OBC_PARTICLE.md`) is far more accurate.

**Second-order toy model** (strong curvature): mild curvature, gaps and complete data: median error of differences
0.4–1. Mild curvature, one series every 4th: 3 at N=400 and **18 at N=2000**, because a few extreme members inflate the
forecast variance; `clip=4` gave 0.8. Strong curvature: errors of 10–40 whatever the option.

**Parameter recovery** (NKM simulated at the true values, 120 periods, the bound binding 9–11% of periods, 4 datasets,
csminwel from the truth, 200 members): root mean square relative error of the modes is at most 11% (EnKF, `sigs`), against
11% for the piecewise Kalman filter and 10% for the inversion filter. Mean relative errors are below 3% for the EnKF.
Four earlier datasets where the bound hardly binds gave the same picture. With 4 datasets this only rules out gross bias,
and `varphip` is not identified (it stays at its start).

A larger study (4 estimated parameters, order 2, bound binding in 5% and 25-30% of periods, 20 simulated data sets, both
densities) found the ensemble filter's estimates as good as the particle filter's to within about 1% of the true values:
`docs/OBC_RECOVERY.md`.

## Speed

Since 29 December 2026 the filter's period loop is compiled (`pydyn/enkf_kernel.py`, `_ckernels/obc.c`; default mode, orders 1 and 2, `update = sqrt`,
`density = gaussian`, no `clip`, `rotation` or `unbiased`; everything else runs the Python loop). The method, the draws and the tolerances are the same: the log
likelihood differs by about 1e-14 of its size, less than when the parameters move by one unit in the last place. Without measurement error both
versions are uncertain by up to 1e-7 for that reason. `PYDYN_OBC_KERNEL=0` runs the Python code. Medium-scale model: Smets-Wouters with the bound and a
financial block (39 variables, 16 states, 10 shocks, 10 series, 110 quarters, the bound binding in 35% of them).

Milliseconds of processor time per likelihood, 400 members, old and new code in turn on a busy machine:

| | before | now |
|---|---|---|
| NKM, `regime` / `lcp` | 129 / 115 | 16 / 21 |
| NKM order 2, `regime` / `lcp` | 170 / 149 | 41 / 38 |
| NKM, `regime`, 1,000 members | 270 | 33 |
| medium-scale model, order 1 | 339 | 42 |
| the same with nonzero second-order terms, order 2 | 2,283 | 197 |

What is left at order 1 on the medium-scale model: about 40% the bound (regimes of 44,000 members), 20% the orthogonal draws, 15% model solution and matrices, 25% the rest.
A likelihood evaluation computes the filtered means only when they are read; `run_filter` takes about 1.4 times as long. A model with many more states costs more
(119 variables, 56 states: 725 before, about 100 now).

The figures before that. Seconds of processor time per likelihood on 24 December 2026, with the compiled solver (default mode; one run each on a busy machine, so the
smallest gains are within the noise):

| | N=100 | N=400 | N=1000 |
|---|---|---|---|
| NKM, `regime` | 0.09 | 0.20 | 0.40 |
| NKM, `lcp` | 0.05 | 0.16 | 0.40 |
| NKM order 2, `regime` | 0.17 | 0.30 | 0.67 |
| NKM order 2, `lcp` | 0.09 | 0.25 | 0.56 |
| bf, `regime` | 0.12 | 0.39 | 0.74 |

With `density='importance'` NKM at order 2 and N=400 takes 1.5 (before: 12). NKM piecewise Kalman 0.003, inversion 0.003.

The figures before that:

Seconds per likelihood, one core, order 1 unless stated:

| | N=100 | N=400 | N=1000 |
|---|---|---|---|
| NKM, `regime` | 0.21 | 0.57 | 1.3 |
| NKM, `lcp` | 0.11 | 0.20 | 0.35 |
| NKM order 2, `regime` | 0.24 | 0.73 | 1.8 |
| NKM order 2, `lcp` | 0.13 | 0.25 | 0.46 |
| bf, `regime` | 0.54 | 1.7 | 5.7 |

For comparison: NKM piecewise Kalman 0.21, inversion 0.16; bf 0.09 and 0.14. The smoother at N=400 takes about 1.5 to 2.5
times a likelihood. bf was slow partly because a batch with a failing member was split and solved again to find it (no longer in the default mode).

**Variables in very small units (30 December 2026).** The compiled code used to decline a model whose coefficients are large, without saying so, and the filter ran 3 to 6 times
slower. It compares two solutions of the model, which come from different factorisations and differ in proportion to the largest coefficient. The comparison is now made in standard
deviations of the variables, and at order 1 there is only one solution (the one OccBin uses), so that nothing differs. `last_route` says which code ran and why.

A variable in units 100,000 times smaller than the others still costs digits: the starting ensemble needs the square root of the states' covariance matrix, whose entries then span 10 to 12
orders of magnitude. On the stand-in the log likelihood moved by 1e-2 at order 1 and 5e-4 at order 2 when a parameter moved by 1e-10, against 3e-6 in ordinary units. At order 2 pydyn
names such variables once (coefficients above 10,000 times those of the median variable). Divide them by a constant, for instance their steady state. `pydyn.first_order(model).scale` (also
`Occbin.scale`) holds the largest coefficient, its variable, and all variables' sizes.

## Shock variances that change (`heteroskedastic_shocks`, 30 December 2026)

With the estimation option `heteroskedastic_filter` the shocks of period t are drawn with that period's covariance matrix, period 1 included;
the density `obc_enkf_density = 'importance'` and the smoother use it too. The decision rules, the bound's expected duration and the ensemble before
the sample keep the ordinary variances: the agents do not know that the variances change. A shock may be switched off for some periods. The
compiled filter covers it. On a linear model the log likelihood differs from the Kalman filter's by as much as without the option
(`tests/test_het_bound_filters.py`: up to 0.005 at order 1 and 0.03 at order 2 with 400 members).

## Known limits

- Biased likelihood near a bound, and no member count cures it.
- Gaussian forecast: cannot represent two modes.
- No NPAS adjustment; order 3 and estimated initial states are refused; `lik_init` other than 1 is refused.
- With no ME the forecast variance of a rate at its bound can vanish; `near_singular` lists such periods. A small ME on
  the policy rate is advisable.
- The guided particle filter used as reference is in `enkf.particle_filter` (needs ME on every series).

## Porting to Julia: checklist

1. Transition interface: batched `initial`, `step(X, U) -> (X, failed)`, `state_of`.
2. Density and update on observed rows only; empty periods skip both.
3. Draws fixed across parameters: moment-matched Latin hypercube; orthogonalise against **state variables only** and last
   posterior shocks, with a rank tolerance.
4. Draw shocks and measurement errors from separate streams.
5. Never form an N×N matrix in the update or smoother.
6. Count and report failed members; never drop them silently.
7. Test values: exact Kalman equality on a linear model with gaps; equality with econsieve under injected draws.
8. Test continuity in the parameters and reproducibility across processes.

## State / next step

- Core, glue for OBC and smooth order 2, smoother, tests (`tests/test_enkf.py`): done.
- Measured: linear and econsieve checks, order 1 and order 2 against particle filters, seed noise, parameter recovery,
  speed, a short MCMC run and the `dynare()` smoother route.
- Next, if the work is taken further: a better approximation near the bound (NPAS adjustment, or a particle filter with
  the ensemble as proposal), and removing the batch splitting in `bf`.

## Results from before 30 December 2026

The starting values of the members (particles) and correlated shocks are drawn through a root of their covariance matrix. Since 30 December 2026 this root is taken with every variable
in units of its standard deviation. The distribution is the same, but the draws are others: log likelihoods move within their random error, and earlier numbers are not reproduced digit
for digit. Finish an estimation with the version it was begun with. The change matters for models with variables in very different units: before, the likelihood lost digits there (a
change of a parameter by 1e-10 moved it by 0.01 in a test with two variables 100,000 times larger; now by 0.0005) and depended on the units.
