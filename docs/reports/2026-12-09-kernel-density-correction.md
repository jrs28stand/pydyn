# Bandwidth correction for repeated draws (`kernel-density-repeated-draws-tolerance`)

9 December 2026, copy `/home/claude/agent_kd` (git-archive of main 72799226, base commit 2822434). Task agreed with Jacob (13:23) and
JDyn (13:40): register and correct the absolute `2*eps` tolerance of `correction_for_repeated_draws` in `mh_optimal_bandwidth.m`.

## The bug

`mh_optimal_bandwidth.m` multiplies the kernel bandwidth by the Skold-Roberts correction for the repeated draws of a
Metropolis-Hastings chain (`h = h*correction^(1/5)` for `bandwidth=0`, inside the plug-in for `-1`). `correction_for_repeated_draws`
walks the sorted values of the series and counts `j` as a repeat of `i` while `draws(j)-draws(i) < 2*eps`: an absolute tolerance on the
values. On the parameter draws themselves this finds the chain's repeats (a run of `k` equal values adds `k^2`). On a derived series
(smoothed variable, theoretical moment) it is scale-dependent (distinct values of a variable of magnitude `1e-3` can be closer than
`4.4e-16`, the same variable times 100 not) and platform-dependent (whether the values at two identical draws are bit-identical, and
whether two different draws give values a few ulps apart, depends on the arithmetic of the platform). It is registered as bug 49 with a
README section, `#dynare-bug-kernel-density-repeated-draws-tolerance`. JDyn's registry has no such id.

## The correction (`pydyn/posterior.py`)

* `repeated_draws_correction_groups(theta)`: `sum_g k_g^2 / n` over the groups of identical rows of `theta` (equal by value; lexsort,
  so independent of the order).
* `RepeatedDraws(theta, replicate=False, run=None)`: the groups of the parameter draws behind a set of densities, computed once;
  `correction_for(sorted_values)` computes Dynare's value for the series, returns it when the two agree, else calls
  `dynare_bug("kernel-density-repeated-draws-tolerance", replicate, run)` and returns Dynare's value (replicate) or the corrected one.
  `repeated_draws(theta, est)` takes the flag and the run from `est.model`.
* `posterior_moments(..., repeats=None)`: with `repeats` the bandwidth uses `repeats.correction_for(xx)`; without it Dynare's rule on
  the values, exactly as before (`optimal_bandwidth(..., correction=None)` is unchanged).

Wired into every kernel density over posterior or prior draws:

| density | draws behind the values |
|---|---|
| `oo_.posterior_density` (`posterior_statistics`, also SMC particles), `posterior_plots.posterior_density_data` | the pooled kept parameter draws |
| pm3 densities in `pydyn.dynare()` (`_pm3_struct`): SmoothedVariables, SmoothedShocks, UpdatedVariables, FilteredVariables, Filtered_Variables_k_step_ahead, Smoother.Trend/TrendCoeff/Init_State, Constant, SmoothedMeasurementErrors, MeanForecast | the `B` parameter sub-draws (`_dynare_subsample`), or the prior draws of `prior_posterior_statistics('prior', ...)` |
| PointForecast, PointForecastME | the (sub-draw, shock path) pairs: all distinct, correction 1 (see the decision below) |
| `posterior_theoretical_moments` (and `prior_theoretical_moments`, which calls it) | its `theta` (sub-draws, or prior draws) |
| `posterior_smoother_statistics` (API) | its `theta`, with its own `replicate_dynare_bugs` |

Posterior IRFs and the forecast statistics of `pydyn.forecast` compute no densities (Dynare's `PosteriorIRF_core2.m` calls
`posterior_moments` without the density output), so nothing changes there. The MATLAB-callable `mh_optimal_bandwidth` (`results_ppf.py`)
keeps Dynare's rule: it receives the values only (docstring and README say so). `bandwidth=-1` takes the same correction; `bandwidth=-2`
stays refused: in Dynare 7.2 its branch divides by `n^2` where `n` is undefined (`mh_optimal_bandwidth.m`, `Ihat3 = -Ihat3/((n^2)*g3^7)`)
-- noted in the README section.

### Decision to check: the point forecasts

The task's rule counts the repeats of the parameter draws behind the values, for "forecast densities over subdraws" too. For
`MeanForecast` the values are functions of the sub-draw, and the rule applies as written. `PointForecast` and `PointForecastME` add a path
of shocks drawn for each sub-draw (`forecast_core`), so identical sub-draws give different values. Applied literally the rule gives them the
correction of the sub-draws (4.5 on the AR(1) check below, bandwidths 35% wider) where the values have no repeats at all and Dynare's rule
gives 1. I counted the draws behind those values as the (sub-draw, shock path) pairs, all distinct: correction 1, so Dynare and pydyn agree
there (up to near-ties). Switching to the literal rule is one line (`own = None` in `results_est._posterior_statistics`); JDyn should do the
same as pydyn either way.

## Size: larger than expected where the values at a draw are not exact functions of it

* AR(1) estimation (`smoother`, `forecast=3`, `moments_varendo`, 400 MH draws, default path): the two rules agree on all 115 densities
  (the values at identical draws are bit-identical, distinct draws are never within `2*eps`); no warning.
* `dennis_1_estim` (discretionary policy, 1,000 sub-draws, default path): 1,590 of the 1,592 densities change. Dynare's rule gives 1.0 to
  1.34 (median 1.15) on the derived series; the sub-draws' groups give 4.5 and 5.7 (two independent sets of 1,000 sub-draws, with
  replacement, from a chain with many rejections). Bandwidths widen by 27% to 42% (median 31%). The reason: under discretion the solution at
  a draw starts from the previous draw's (`discretionary_policy_1.m`'s persistent starting point), so identical draws give values that
  differ by more than `2*eps`, and Dynare's count finds almost none of the chain's repeats. The two parameter densities do not change.

So the coordinator's estimate (bandwidths change by 0.1-2%) holds where values are deterministic functions of the draw (there the change is
0 except at rare near-ties); where they are not (discretionary policy, and any solver run to a tolerance from a previous solution) the
corrected bandwidth is much wider. Only `density` fields change in any case: means, medians, variances, HPD intervals and deciles do not
use the bandwidth.

## The 10 extra bandwidth computations of dennis_1_estim (loose end)

pydyn made 1,602 bandwidth computations to Octave's 1,592. The extra ones (calls 5-25 in pydyn's order, `n=1000`) repeated the medians of
earlier calls: they were the lower triangle of `oo_.PosteriorTheoreticalMoments.dsge.covariance` (5 variables: 25 entries computed, 15
needed). `posterior_theoretical_moments` computed the statistics of the full `n x n` covariance (and contemporaneous-correlation) matrix and
`_symmetrise` then overwrote the lower triangle with the upper one. Wasted work, not an extra field (nothing the comparator could flag).
Now `_symmetric_family` computes the upper triangle only (the pairs `covariance_mc_analysis.m` is called for) and copies it: pydyn makes
1,592 computations, and the outputs are bit-identical (below).

## Checks

* Replicate path bit-identical: `dennis_1_estim` with `replicate_dynare_bugs=True`, base commit vs this branch: all 875 `oo_` fields equal
  bit for bit (including every density).
* Tests (`tests/test_kernel_density_correction.py`, new): (1) `sum k_g^2 / n` on a constructed chain with a group split over two runs,
  order independence, equality with Dynare's count on exact parameter repeats; (2) scale invariance: the corrected bandwidth of `128*x` is
  exactly 128 times that of `x` (and `100*x` to 1e-13), also for the plug-in `-1`, while Dynare's rule is not (near-ties at `1e-17`);
  (3) `RepeatedDraws(theta, replicate=True)` gives bit for bit the bandwidth, density and statistics of the code path before the fix, for
  parameters and derived series, `bandwidth` 0 and -1, and the warning fires only where the rules differ, once per run, with the text of the
  mode; (4) a short discretionary estimation (dennis-like, 300 MH draws, `moments_varendo`) through `pydyn.dynare()`: one warning per run in
  each mode, means and HPD bounds bit-equal between the modes, the density of a covariance differs, the parameter densities do not.
* Full suite: 4636 passed, 8 skipped (18 min, at commit 360ca2b plus the module note).
* Acceptance (`--only estimation kalman_filter_smoother filter_step_ahead observation_trends_and_prefiltering discretionary_policy moments
  particle smoother2histval fs2000`, `--jobs 1`, own output and verdicts paths) against `/home/claude/sweep_wb`: NOT YET COMPARED. The run (pid 26434, `--out /var/tmp/kd_scratch/acc`, log
  `/var/tmp/kd_scratch/acc_run.log`) survived the 14:25 server restart and had finished 236 of the 237 tests (all `ok` or the
  expected `refused`) when work was paused at about 15:18, the last one (`particle/...` after `particle/first_spec_MCMC`) still running.
  It was left running. Remaining step: once it ends, `python tools/accept_compare.py /var/tmp/kd_scratch/acc --name pydyn --scope
  tools/accept_scope_pydyn.json --verdicts /var/tmp/kd_scratch/acc_verdicts.json --report /var/tmp/kd_scratch/acc_report.md` and
  compare the verdicts file by file with `/home/claude/sweep_wb/_verdicts.json` (expected: unchanged, since the acceptance runner
  uses `replicate_dynare_bugs` and that path is bit-identical on `dennis_1_estim`).

## Other finding (not fixed)

An `estimation` command without `order=` skips `moments_varendo` in pydyn ("theoretical moments at order>1 require pruning. Skipping
computations.") where Dynare computes them: the preprocessor writes `options_.order = 1;` for an estimation statement without the option
(`ComputingTasks.cc`, EstimationStatement::writeOutput, line 1009), while pydyn's `_estimation_order` only drops the stoch_simul default
from the model's option dicts and `_moments_varendo` then reads `options_.order` = 2. Every Dynare test with `moments_varendo` gives
`order` explicitly, so the acceptance suite does not see it; the AR(1) check above shows it (`estimation(datafile=..., mh_replic=400,
moments_varendo, ...)`). Fix proposal: set `options_.order = 1` when the statement has no `order`, as the driver does.

## Status at the pause (9 Dec, about 15:18)

Done: the correction, its wiring into every posterior/prior kernel density, the registry entry (49 ids), the README section, the
docstrings, the four tests, the 10 extra bandwidth calls (found and removed), the bit-identity check of the replicate path, the full
suite. Remaining: the acceptance comparison above; Jacob's (and JDyn's) decision on the point forecasts; the separate `order`
finding. Scratch files in `/var/tmp/kd_scratch` (acceptance output, dennis/AR(1) checks) are still there for the comparison; delete
the folder afterwards.
