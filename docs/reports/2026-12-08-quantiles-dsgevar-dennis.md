# Octave's prior quantiles, the DSGE-VAR smoother sample, dennis_1_estim's posterior stage

Work in `/home/claude/agent_inv` (git-archive of branch `initial-states`, base commit 204bce0; local commits only). Testing
standard: Octave mode with Dynare's bugs reproduced, as `tools/accept_pydyn.py` runs. Each cause below was found as a first
divergence from an instrumented Octave run (scratch tools in `/home/claude/agent_inv_runs/tools/`: `octrun.py` runs a test folder
under Octave with patched copies of Dynare files; `pyden.py`, `dbg_*.py` log the matching pydyn stages).

## 1. Octave's prior inverse CDFs

Octave 8.4 here loads the statistics package **1.6.3** (`pkg list`); Dynare's `dynare_config.m` adds none of its own
`missing/stats` replacements under Octave.  The chain Dynare reaches:

* `gaminv` (statistics 1.6.3) -> `gammaincinv.m` (Octave 8.4, Newton) -> `gammainc.m` -> builtin `__gammainc__` (Lentz), plus
  `gamma` (`octave::math::gamma` = `std::tgamma` with Octave's special cases), `gammaln`, `erfcinv`, `log1p`, `expm1`;
* `betainv` (statistics 1.6.3: Newton on `betacdf`/`betapdf`) -> `betainc.m` -> builtin `__betainc__`;
* `norminv` (`mu + sigma * (-sqrt (2) * erfcinv (2 * p))`), `wblinv`, and `chi2inv` = `gaminv (p, n/2, 2)`.

New `pydyn/octave_specfun.py` ports them statement for statement for scalars (Dynare calls them element by element), with the C
library's elementary functions. The C++ builtins were taken from Octave's sources (doxygen of 8.1: `__gammainc__.cc`,
`__betainc__.cc`, `lo-specfun.cc`'s `do_erfcinv`); `erfcinv` and `gamma` are bit-equal to the functions exported by this
machine's `liboctave.so.10` on 240 000 / 55 000 arguments, and every function is bit-equal to Octave on a 6 000-point grid of
arguments (one scalar call per element; `tools/verify_optimisers/octave/gen_octave_specfun_fixture.m`, fixture
`tests/data/octave_specfun.npz`, tests `tests/test_octave_specfun.py`).

Used in Octave mode by `Prior.bounds` (`prior_bounds.m`), `posterior.prior_density` (`draw_prior_density.m`), the modified
harmonic mean's `chi2inv`, Raftery-Lewis's and the forecasts' `norminv`.  **Default path: scipy stays**: against 30-digit
mpmath, on 40 random cases, Octave's functions are less accurate (median/max error in ulps: gaminv 0.7/60 vs scipy 0.6/23;
betainv 110/2e16 vs 0.4/17 (its Newton loop stops when the step is below sqrt(eps)); norminv 147/7e6 vs 0.3/1.7 (the erfcinv
route loses the tail)).

First divergence it removes (proven earlier, 2026-12-08-skipped-partials.md): the slice sampler's stepping-out bound of
`e_a` (1999.9956546684411 in Octave, scipy 1999.995654668444).

| file | before | after |
|---|---|---|
| estimation/slice/fs2000_slice_use_prior | partial (13 skipped) | **match** |
| estimation/fs2000_init_from_previous | partial (13 skipped) | **match** |
| estimation/slice/fs2000_estimate_initial_states | partial on this branch (the baseline file, older, says refused) | **match** (1126 rows) |

**Cross-check with JDyn's independent fixture** (7 functions x 672 cases from Octave 8.4 / statistics 1.6.3, JDyn commit ebd5bcb,
copied to `tests/data/octave_quantiles_672.csv`, test `test_jdyn_quantile_fixture_672`): all 4704 values bit-equal.  The 48
one-ulp differences of `gammainc` reported by the coordinator come from the argument, not from `gammainc`: the generator
evaluates `gammainc(p*a*3, a)`, i.e. `(p*a)*3`, while the column header (and the check) said `3*p*a`, which rounds differently
in 48 rows; with the generator's `p*a*3` pydyn is 672/672.

## 2. DSGE-VAR smoother sample

`dynare_estimation_init.m` calls `makedataset(options_, dsge_var*dsge_varlag, ...)`, which keeps the `dsge_varlag`
observations before `first_obs` (the VAR's initial conditions) in `dataset_`; `options_.nobs = dataset_.nobs` (94 for
nobs=90, dsge_varlag=4, reference value) and the smoothers (`DsgeSmoother` in `dynare_estimation_1.m` and
`prior_posterior_statistics_core.m`) run on that dataset.  pydyn smoothed the 90 periods.  Now
`_dsge_var_smoother_sample` gives the smoothers `first_obs - dsge_varlag` and `nobs + dsge_varlag`, and `options_.nobs` is set
as Dynare sets it.  (Observation trends would still be dated from `first_obs` by `compute_trend_coefficients.m`; pydyn dates
them from the first smoothed period: noted in the code, no test file has trends with dsge_var.)

| file | before | after |
|---|---|---|
| dsge-var/dsgevar_forward_calibrated_lambda | wrong (55 smoother rows) | **match** (the oo_.dsge_var row is now produced on this branch) |
| dsge-var/dsgevar_forward_estimated_lambda | wrong (55) | **match** |

Test: `tests/test_dsge_var_sample.py`.

## 3. dennis_1_estim (discretion, posterior stage)

Method: Octave run with `discretionary_policy_1.m` patched to log, for every call of the engine, its callers (`dbstack`) and
the starting point `Hold`; pydyn the same (`pyden.py`).  Octave makes 6230 engine calls, pydyn made 6220.  Aligned call by call
(input `Hold` compared to the last bit), the first differences were, in order:

1. **After the chain** pydyn solved once for `oo_.dr` (`_solve_dr_at_current`); Dynare solves nothing there (its next solve is
   PosteriorIRF's): the extra solution moved `Hold`.  Now kept out of the persistent state (`_persistent_state_kept`).
2. **Posterior moments**: Dynare's `select_posterior_draws` solves at each of the 1000 draws and stores the rules;
   `dsge_simulated_theoretical_covariance.m` (and the decompositions) *read the stored rules*.  pydyn solved again at every draw
   (1000 more solves, each from the previous solution).  Now the rules computed by `_posterior_draw_rules` are passed, in draw
   order, to `posterior_theoretical_moments` (`stored_rules`).  (A first attempt keyed them by the parameter vector: an MH
   subsample repeats parameter vectors, so later draws overwrote earlier ones; found by comparing the stored rules of draws 1-3
   with Octave's, dumped from `dsge_simulated_theoretical_covariance.m`.)
3. **Posterior smoother**: `prior_posterior_statistics_core.m` solves twice per draw (`compute_decision_rules`, then
   `DsgeSmoother`'s `dynare_resolve`); pydyn once.  Now a first solve precedes the smoother's own for discretionary models.

After these, the engine-call sequences agree to the last bit up to the identification command at the end of the file (6205 of
6230 calls; identification's numerical derivatives solve 26 times in Octave, 13 in pydyn: not part of these rows).

| rows | before | after |
|---|---|---|
| total wrong | 93 | **10** |
| PosteriorTheoreticalMoments | 31 wrong | **all match** |
| PosteriorIRF, posterior smoother means, medians, variances, deciles, HPD | wrong | **match** |
| `density` of 3 Smoother.Init_State, 2 SmoothedVariables, 3 SmoothedShocks, 2 UpdatedVariables | wrong | wrong (0.1-0.5 %) |

**The remaining 10 density rows: proven cause.** Dumping all 1000 posterior smoother draws of `pi_c` in both runs: they agree
to 4e-15 absolute (the smoother itself is not Octave-exact: `DsgeSmoother`/the Kalman smoother are numpy products in pydyn).
The bandwidth of the kernel density (`mh_optimal_bandwidth.m`) multiplies the rule of thumb by `correction_for_repeated_draws`,
which counts the draws equal to within `2*eps` **absolute**.  Under discretion a repeated parameter vector, solved again from a
different `Hold`, gives smoothed values that differ by a few ulps, so whether two such draws count as repeats depends on the last
bits: at period 184, 64 sorted gaps below 2 eps in Octave, 55 in pydyn; correction 1.222 vs 1.196; bandwidth 3.0607e-4 vs
3.0476e-4: the densities differ by 0.1-0.5 %, everything else equal.  Removing it needs an Octave-exact posterior smoother
(`DsgeSmoother.m` and its Kalman smoother) - not done here.  Commit d5c1172.

## Commits (`git log 204bce0..`)

1. 6af092b Octave mode: the prior inverse CDFs as Octave 8.4 / statistics 1.6.3 compute them (+ tests, fixture, generator).
2. f331213 DSGE-VAR: smoothers and options_.nobs on the dataset with the VAR's initial conditions (+ test).
3. d5c1172 Discretionary policy, posterior stage: Hold kept by the oo_.dr solve, stored rules for the moments, two solves per
   smoother draw.

## Regression check

Full acceptance sweep of the copy (`accept_pydyn.py --jobs 1 --force`, 846 tests, Octave mode, compared into its own folder;
`/home/claude/sweep_wb/_verdicts.json` read only), 17:59-19:59 on 8 Dec.

| | baseline | this copy |
|---|---|---|
| match | 615 | **620** |
| partial | 5 | 3 |
| wrong | 8 | 4 |
| port-error | 0 | 1 |

Changed verdicts: the five target files of items 1-2 (partial/wrong -> match: `dsgevar_forward_calibrated_lambda`,
`dsgevar_forward_estimated_lambda`, `fs2000_init_from_previous`, `fs2000_estimate_initial_states`, `fs2000_slice_use_prior`),
and two files of the follow-up task (analytic derivatives, see `2026-12-08-analytic-derivatives.md`), which the sweep ran with
that work in progress: `optimizers/fs2000_3` wrong -> partial, `analytic_derivatives/fs2000_analytic_derivation` wrong ->
timeout (the first, unvectorised version of the Octave-exact score was too slow for this file's eight estimations; rerun with
the final code in the second report).  No other file changed verdict and no file lost a matching row (`dennis_1_estim`:
wrong before and after, 10 density rows explained above).

