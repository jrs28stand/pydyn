# DynareOBC's IRFs and simulated moments in pydyn: definitions, design, checks

## State / next step

Implemented: `pydyn/obc_irf.py`, the `obc_irf*` / `obc_moments*` / `obc_milp_time_limit` options, `occbin_solver` storage.
Fast, mean (order 1) and moments checked against DynareOBC on `reference/dynareobc_octave/irf/`.
Next: median / mean order 2 / cubature checks, tests, time-limit study (`soak/milp_study/`), DynareOBC differences page.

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

`obc_irf.Engine` runs R columns side by side on the precomputed maps of `HigherOrderNews` / `HigherOrderRegime` (order 1 and
2): state `(y1, y2, o, last total)`.  Without cubature the bounds problems of all columns are solved in one batch
(`solve_active_set_batch`, or `_guess_verify_many` for the regime formulation); columns the batch cannot settle go to the
scalar solver.  With cubature each column is one call of the existing cubature average.  `E[x1 x1']` enters the gap map as an
input, which is how the fast IRFs add `V`.  Failed cubature points: the per-period rule as in simulation, and the whole-run
limit over all the solves of one computation.

## Checks

## Integer-programme time limit
