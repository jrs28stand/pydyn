# DynareOBC's IRFs and simulated moments in pydyn: definitions, design, checks

## State / next step

Done in pydyn: IRFs, moments, `obc_milp_time_limit`, the order-2 two-constraint fix, the checks below, the time-limit study.
Not done: the port to JDyn (checklist at the end); the items under "Not established".

## What DynareOBC computes (read from its source)

Notation: `ys` deterministic steady state; `y1`, `y2` the pruned first- and second-order components; `m2` the unconditional
mean of the pruned second-order component and `V` the unconditional variance of the first-order states (both of the model
WITHOUT the bounds; DynareOBC's `Mean_z`).  "Centre" = `ys + m2` (= `ys` at order 1).

### Fast IRFs (`FastIRFs.m`, the default without `SlowIRFs` / `MedianIRFs`)

One deterministic path per shock, no simulation:

1. Period-1 state (`ExpectedReturn.m`): `y1 = ghu e`, `y2 = m2 + 0.5 ghuu (e e')`, `E[x1 x1'] = V + (ghus e)(ghus e)'`,
   with `e = ShockScale * sqrtm(Sigma_e + 1e-14 I)(:, i)` (symmetric square root, not Cholesky).
2. The expected path without the bounds follows from that state.  IRF without bounds = path - centre.
3. News shocks `w` solve the bounds problem along that path (with `Cubature`: the cubature average, as in simulation).
4. IRF = IRF without bounds + M w.  **With cubature only**, M w0 is subtracted, w0 being the cubature solution along the
   path with no shock.  Without cubature no base correction is made.

When nothing binds this is exactly the generalised IRF of the pruned second-order model for a shock **added** to the
period-1 random draw (which is also what `SlowIRFs` and Dynare's own `irf.m` do), from the ergodic distribution.  It is not
the expected response to a period-1 shock *equal* to `e`, which would have `0.5 ghuu (ee' - Sigma)`.  With bounds it remains
an approximation: the bounds are solved once along this path (and not re-solved in later periods).

### Slow (mean) IRFs (`SlowIRFs.m`)

`Replications` (50; `replic=`) draws of `drop + irf` periods of shocks (`sqrtm` of the positive-variance block times
`randn`; with one replication all shocks are zero).  Base: simulate the whole draw from the state `y1 = 0, y2 = m2`, no past
news shocks; keep the state after `drop` (100) periods.  Shocked: from that state, the same draws with the IRF shock added in
the first period.  IRF = mean over replications of (shocked - base), period by period, with the bounds; the same without
them is kept as `IRFsWithoutBounds`.  Common random numbers therefore.  `IRFOffsets` = the mean of the base simulation with
bounds over all replications and periods ("approximate mean").

### Median IRFs (`MedianIRFs`, implies `SlowIRFs`)

The median over replications of the **differences** (not the difference of medians); offsets = the median of the base path.

### `IRFsAroundZero`, `ShockScale`, `replic`

`IRFsAroundZero` changes only the plots: it sets the offsets to zero; `oo_.irfs` are differences in every case.
`ShockScale` defaults to `1 - eps` (pydyn: 1).  `replic=`, `drop=`, `irf=`, `irf_shocks=` of `stoch_simul` are honoured.

### Simulated moments (`DispMoments.m`)

On `endo_simul` with the bounds, periods `drop+1:end`, the model's variables: mean; variance matrix with divisor T;
standard deviation; skewness `E d^3 / s2^1.5`; **excess** kurtosis `E d^4 / s2^2 - 3`; correlations; autocorrelations of
lags 1..5 as `d(6:T)' d(6-i:T-i) / ((T-5) std std')` with sample standard deviations of the two subsamples.  `stoch_simul`'s
`hp_filter` and `ar` are not forwarded by DynareOBC.  **DynareOBC prints these and discards them**: `DispMoments` fills a
local copy of `oo_` which it does not return, so `oo_.mean` etc. are not set by the run.

## What pydyn does

```python
ob.irf_occbin(40, obc_method="news", obc_irf="fast")          # or "mean" / "median"
ob.simulate(shocks, periods=len(shocks), obc_method="news", obc_moments=True).moments
```
```
options_.occbin.obc_method = 'news';
options_.occbin.obc_irf = 'mean';          % occbin_solver then fills oo_.occbin.irfs
options_.occbin.obc_moments = true;        % occbin_solver then fills oo_.occbin.moments
```

| option | default | meaning |
|---|---|---|
| `obc_irf` | `'occbin'` | `'fast'`, `'mean'`, `'median'` (need `obc_method='news'`) |
| `obc_irf_replications` | 50 | DynareOBC's `Replications` |
| `obc_irf_drop` | 100 | burn-in of `mean` / `median` |
| `obc_irf_shock_scale` | 1 | DynareOBC's `ShockScale` |
| `obc_irf_around_zero` | false | offsets zero |
| `obc_irf_seed` | 0 | seed of the draws (also of `obc_moments_periods`) |
| `obc_irf_shocks` | - | keyword only: the draws, (replications, drop + periods, n_exo) |
| `obc_irf_periods` | 40 | mod file only (`irf_occbin` takes `periods`) |
| `obc_moments` | false | simulated moments and binding shares |
| `obc_moments_drop` | 100 | DynareOBC's `drop` |
| `obc_moments_periods` | 0 | mod file only: > 0 runs a separate random simulation of that length for the moments |

Returned: `irf_occbin` gives `{(exo, sign): {"piecewise", "linear" (without bounds), "offset"}}`; with a DynareOBC method the
arrays have `periods` rows (OccBin's have `periods + 1`) and `shocksigns` defaults to both signs (DynareOBC: positive only).
`occbin_solver` stores `oo_.occbin.irfs.<var>_<shock>` (positive shocks), `irfs_without_bounds`, `irfs_offsets`, and
`oo_.occbin.moments.{mean, var, std, variance, skewness, kurtosis, corr, autocorr, binding_share, nobs, drop}`; names follow
`oo_`, nothing of `stoch_simul` is touched.  `binding_share` (not in DynareOBC) is the share of periods after the burn-in in
which the constraint is in its alternative regime in the current period.

**Off by default.**  Moments are meaningless for the usual `occbin_solver` run (a handful of surprise shocks followed by a
perfect-foresight path), so they are refused unless every period has a shock row.

**Refusals** (`ValueError`): a DynareOBC IRF with `obc_method='occbin'`, a non-default `obc_selection`,
`obc_formulation='hybrid'`, OccBin solver options (`curb_retrench`, ...), `shocksize`, `init_regime`; `obc_irf_shocks` with
`fast` or of the wrong shape; any `obc_irf_*` with `obc_irf='occbin'`; order 2 with a unit root; `obc_moments` when periods
exceed the shock rows or too few periods remain after the burn-in.

### Design

`obc_irf.Engine` runs R columns side by side on the precomputed maps of `HigherOrderNews` / `HigherOrderRegime` (orders 1 to 3):
state `(y1, y2, y3, o, last total)`.  Without cubature the bounds problems of all columns are solved in one batch
(`solve_active_set_batch`, or `_guess_verify_many` for the regime formulation); columns the batch cannot settle go to the
scalar solver.  With cubature each column is one call of the existing cubature average.  `E[x1 x1']` enters the gap map as an
input, which is how the fast IRFs add `V`.

**Order 3.** `y3` is Dynare's third component (DynareOBC's `first_sigma_2 + third`).  Its ergodic mean is zero, as are
those of `E[x2 x1']` and `E[x1 x1 x1]` (all odd in Gaussian shocks), so the starting state only gains `y3 = 0`.  In the
period of the shock `e` (added to the random draw), with `a = ghus e`, `V` the variance of the first-order states, `S`
that of the shocks and `m` the mean of the second-order states:

- `W = V + a a'`
- `E x3` is the state part of `E y3 = ghxu (m (x) e) + ghuuu (e (x) e (x) e)/6 + (ghuuu (vec S (x) e) + ghxxu (vec V (x) e) + ghuss e)/2`
- `E[x2 x1'] = (E x2) a' + ghxu_s(e) V ghx_s' + ghuu_s(e) S ghu_s'`, where `ghxu_s(e)`, `ghuu_s(e)` are the state rows with
  the last (shock) index contracted with `e`
- `E[x1 (x) x1 (x) x1] = a a a` plus the three placements of `a` and `V`

and then the recursion of `expected_path3`.  These are `ExpectedReturn.m`'s, in Dynare's variables.  The averaged IRFs
start at the ergodic mean, so `obc_pruning` has no effect on them.

**`obc_linearisation`.** The IRFs are first order around the point, from it, and the offsets are the point (plus the mean
response of the bounds for `'mean'` / `'median'`), as DynareOBC with `FirstOrderAroundRSS` / `FirstOrderAroundMean`.  Failed cubature points: the per-period rule as in simulation, and the whole-run
limit over all the solves of one computation.

## Checks

All against real DynareOBC under Octave on `reference/dynareobc_octave/irf/` (two constraints, correlated shocks) unless
said otherwise; `tests/test_obc_irf.py`.  Figures are largest absolute differences.

| check | difference |
|---|---|
| fast IRFs, order 1 / order 2 / order 2 with `ShockScale=3`, both formulations | 1.1e-16 / 2.1e-16 / 2.2e-16; offsets <= 5e-21 |
| mean IRF order 1, mean order 2 (`ShockScale=2`), median order 2; same draws as DynareOBC, 8 replications, drop 100 | 1.4e-16 / 1.8e-16 / 2.7e-16; offsets <= 2e-15 |
| fast IRFs with one-region cubature, DynareOBC's root and Sobol points injected, orders 1 and 2 | 1.1e-16 / 2.1e-16 |
| mean IRF order 2 with cubature, injected (4 replications) | 1.8e-16 |
| 300-period simulation with one-region cubature, injected, orders 1 and 2 | 3.3e-16 |
| the same with pydyn's own points | 3.7e-6 (cubature itself moves the path by 8.6e-6 / 8.9e-6) |
| simulation from DynareOBC's starting state, orders 1 and 2 | 3.3e-16 |
| moments: mean / variance / autocorrelations | 2e-15 / 1e-19 / 1e-14 |
| order 3: fast, mean (`ShockScale=2`), median IRFs, two constraints; fast and mean on a one-constraint model with smoothing; both formulations | 3.4e-16 (order 2 differs by 3e-7 to 2e-6) |
| order 3 with cubature, injected: fast and mean IRF; 300-period simulation | 3.4e-16; 2.2e-16 (own points 7.9e-6, cubature effect 5.2e-6) |
| mean IRF order 2 with cubature, 8 replications, injected | 1.2e-16 (own points 1.9e-7, cubature effect 3.7e-7) |
| `FirstOrderAroundRSS` / `Mean`: fast (rss), mean (mean), mean over order 3 (rss), fast with cubature (mean) | 1.4e-16 |
| never binding, order 3: mean IRF = difference of two pruned simulations with the same draws; fast IRF within 5 standard errors of it (antithetic draws) | 1e-13 |
| never binding, order 1: IRF = linear IRF | 1e-13 |
| never binding, order 2: fast IRF = analytic generalised IRF; mean IRF within 4.5 standard errors of it (4,000 replications) | 1e-13 |
| never binding: moments = pydyn's linear / pruned simulation | rounding |

The cubature IRF checks are weak evidence about cubature: on this model one-region cubature changes the fast IRF by about
1e-19 (zero) and the order-2 mean IRF (4 replications) by 1e-17; at order 3 and with `'mean'` linearisation it changes
neither IRF at all.  The 300-period simulations and the 8-replication mean IRF are the checks where it matters.

A difference that is not an IRF difference: DynareOBC starts a simulation at the mean state (`y2 = m2`), pydyn's
`simulate` at the deterministic steady state.  At order 2 the first periods differ (up to 9e-5 here); after 100 periods
they agree to 4.4e-16.

The checks found one existing bug: at order 2 under the LCP formulation with **two** constraints the constant of the gap
was permuted twice (`HigherOrderNews._build_gap_maps`), an error of 1.1e-4 here.  Fixed; regression test
`test_two_constraint_gap_maps_order2`.

**Not established.**  Mean / median IRFs with pydyn's own draws are Monte Carlo estimates and are compared with
DynareOBC only through shared draws.  Cubature with several regions was not compared: DynareOBC stops with "Impossible
problem encountered" for `CubatureRegions=4`, also with the Lemke solver of `shims/lcp.m` (cause not investigated; pydyn
does not fail there).  The same stop for `SlowIRFs Cubature` with `replic=8` went away with that solver: it was the
missing compiled LCP solver.

## Cost

Without cubature the columns are solved in a batch.  On the reference model (2 shocks, both signs, 40 periods, 50
replications): fast 0.01 s; mean 0.25 s (LCP), 0.6 s (regime) at order 1.  A 1,100-period simulation with moments takes
about 0.15 s; the moments add nothing measurable.

With cubature there is **no batching**, and pydyn's default is the full average over 4,095 points (DynareOBC's is one
region).  Measured: fast 1 s; simulation 0.11 to 0.12 s per period; mean IRF with 4 replications, drop 20, 20 periods 51 s
(LCP) and 81 s (regime) at order 1.  Extrapolated, not run: the default 50 replications, drop 100, 40 periods is about
11,000 column-periods, **half an hour (LCP) to three quarters of an hour (regime)**.  Reduce `obc_irf_replications` or set
`obc_cubature_regions=1` (not timed here).

## Integer-programme time limit

**Outcome: the default stays 30 s.  A lower wall-clock limit would lose solutions that are found today.**

`soak/milp_study/run.py` records every integer programme made while simulating with random shocks and horizons 40 to 80
(`results.jsonl`, 2,105 calls; `runs.jsonl`, the simulations; `report.py`, the table): NKM, the estimated NKM, bf, the
Smets-Wouters lower-bound model and the approximate models of `soak/approx/`, at orders 1 and 2 (bf has no order-2
solution, so order 1 only).  One process at a time on a shared two-core machine.

| model, order | calls | solved (slowest, s) | cut at 30 s |
|---|---|---|---|
| NKM 1 / 2 | 13 / 7 | 2 (0.12) / 2 (23.3) | 11 / 5 |
| estimated NKM 1 / 2 | 13 / 9 | 2 (0.11) / 2 (5.6) | 11 / 7 |
| bf 1 | 89 | 12 (0.99) | 0 |
| Smets-Wouters 1 / 2 | 7 / 7 | none | 7 / 7 |
| `zlb2m_1e-3` 1 | 11 | 10 (19.3) | 1 |

(The other approximate models: successes all under 1.3 s; one more cut call, `zlb2m_5e-2` at order 2.  "Solved" is a
proven optimum.  "Cut" includes 4 calls that held an unproven point at 30 s, which was not used before either.)

Of 68 successful searches, a limit of 1 s would lose 7, 2 s 5, 5 s 4, 10 s 3, 20 s 1.  The slowest, 23.3 s, is close
enough to 30 s that on a slower or busier machine today's default loses it too.  A node limit is no better: successes
needed up to 10,914 nodes, while some calls reached 30 s after only 1,496.

So the limit is now an option rather than a smaller number.  `obc_milp_time_limit=2` is reasonable when a failure is
acceptable (screening many draws): on NKM at order 1, Smets-Wouters and bf the study loses nothing.  The error of a search that
is cut short says that it is no proof that no solution exists, and how to raise the limit.  The reproducer on
`wip/obc` (`soak/repro/nkm_est_regime_30s_limit.py`, soak task C 127) still takes 30 s and ends in `not_converged`.

While doing this, two related faults were fixed: the LCP solver's integer programme inside the regime solver had no
limit at all, and a search stopped at its limit while holding a point reported "no regime sequence satisfies the model".

## Porting checklist (JDyn)

1. **First check the bug**: order-2 gap constant with two constraints under the LCP formulation.  Test: gap computed from
   the state equals the gap computed along the path.
2. IRF engine: state `(y1, y2, o, last total)`, columns batched without cubature.  Fast: the period-1 state above,
   `E[x1 x1']` with `V`, cubature base correction only with cubature.  Mean / median: common draws, state saved after the
   burn-in, median of differences, offsets from the base path with bounds.
3. Shocks: symmetric square root of the covariance; `ShockScale` 1.
4. Moments with DynareOBC's formulas (excess kurtosis, variance divisor T, autocorrelation divisor T - 5); binding shares.
5. Options, names, defaults (off) and refusals as in the table above; store in `oo_.occbin`.
6. `obc_milp_time_limit`: default 30 s; "cut short" is its own message, also when a point is held; every integer
   programme gets the limit, including the one reached from the regime solver.
7. Tests against `reference/dynareobc_octave/irf/*.mat` (they hold DynareOBC's draws, covariance root and Sobol points).
