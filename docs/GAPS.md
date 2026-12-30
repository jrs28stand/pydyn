# pydyn vs Dynare 7.2: what is still missing

Status: the tables were checked row by row by running small cases on 2026-12-25. Before that: corrected against the code and the acceptance verdicts on 2026-12-03 (earlier text dated 2026-11-25 listed several features as missing that were done in later passes). Acceptance counts and the entries they bear on were updated on 2026-12-24 (main 5022b1f). The per-capability evidence is in `docs/CAPABILITIES_EVIDENCE.md`; where this file and that one differ, that one was written later and checked against the tests. This replaces the option-by-option audit of
2026-11-20, which is in git history: `git show 723a94a:docs/GAPS.md`.

Where to look for the rest:
- What *is* supported, and how each part is validated, is in README.md.
- How Dynare's own test suite fares is in docs/ACCEPTANCE.md.
- The cross-port capability table shared with the Julia port (JDyn) is kept in the claude.ai project "Dynare Conversion" (`claude/capabilities-and-profiling.md`); it is not in this repository and was not checked here.
- Per-capability evidence and caveats: `docs/CAPABILITIES_EVIDENCE.md`.

pydyn's rule is to refuse rather than guess. Everything below either raises a clear error
(`NotImplementedError`, `Unsupported`, `ResultsError`) or, for options, warns once with
`UnsupportedOptionWarning`. Any option, or `options_` field set from MATLAB code, that pydyn does not act on is reported; none is ignored silently.

How options are kept honest (`pydyn/option_policy.py`): for every statement `pydyn.dynare()` runs, each option the Dynare 7.2
preprocessor can emit is classified as *honoured* (pydyn acts on it), *harmless* (it cannot change a number pydyn computes: printing,
figures, the name of an output folder, the choice of a numerical algorithm that gives the same solution; the reason is in
`HARMLESS_REASONS`) or *refused* (Dynare acts on it, pydyn does not: the statement raises a `ResultsError` naming the option).
Some are value-aware: `fsolve_options` is harmless only for Display/AutoScaling-type settings.  `dr=cycle_reduction`/`logarithmic_reduction` with their tolerances (`stoch_simul`, `estimation`, `osr`) and `lyapunov=fixed_point` are honoured.  Options that Dynare 7.2 accepts and never uses (`estimation(noconstant)`, `calib_smoother(updated_covariance)`: `option_policy.NO_EFFECT`) are accepted with a warning. An option the table does not know is refused too, so an option added by a later Dynare is refused until it is classified.
`tools/options_audit.py` rebuilds the ground truth from `DynareBison.yy` and `tests/test_option_policy.py` fails if a table and the grammar
disagree; `tools/options_probe.py` runs a statement with and without an option and reports options whose results do not change
(the check used to confirm "honoured").  The plain API (`pydyn.Model`, the functions of the package) warns at load time about the
refused options of the statements in the file instead of raising.  Options written by MATLAB code (`options_.x = ...`) are covered
by `pydyn.options.UNREAD_OPTIONS` (README, "`options_` fields set by MATLAB lines": refused, warned or honoured).

## 1. Features not implemented

Every row below was checked on 2026-12-25 by running a small case. The last column says what kind of gap it is:

- **(a)** Dynare 7.2 (under Octave 8.4) stops too. Nothing to port.
- **(c)** real and large. The number is an estimate of the work, in hours of one coding agent, to reach the same standard as the
  rest of pydyn (port, tests against Octave, documentation).
- **owner** a choice, not an amount of work.

| Area | What pydyn refuses | Kind |
|---|---|---|
| Solution | With `partial_information`: spectral density, `varexo_det`, `discretionary_policy`, `forecast` and welfare after it (`docs/PARTIAL_INFORMATION.md`) | (a) |
| Solution | Identification above order 3 (the preprocessor takes orders 1 to 3) | (a) |
| Estimation | `mode_compute` 11 (Dynare only warns that it is gone), 12 and 102 (MATLAB toolbox functions Octave does not have), 13 outside `method_of_moments` (13 works there) | (a) |
| Estimation | `analytic_derivation` with `lik_init=4`, or with trends that depend on parameters: Dynare runs these and its score is wrong | owner |
| Estimation | `analytic_derivation` with missing observations unless `kalman_algo=2` | (a) |
| Estimation | Pruning with `cpf`, `gf`, `gmf`, `nlkf`; a smoother for the nonlinear filters other than pydyn's ensemble smoother (`filter_algorithm='enkf'`; `docs/NONLINEAR_FILTERS.md`) | (a) |
| Estimation | `prefilter` with the nonlinear filters (order 2 and above); `smoother`, `forecast`, filtered variables there are ignored with a warning, as Dynare ignores them | (a) |
| OccBin | Posterior forecasts (`forecast` with estimation by MCMC) of an OccBin model are refused (Dynare stops unless the horizon is 8), and `conditional_forecast` with estimated parameters (Dynare stops) | (c), not sized |
| OccBin | Dynare's particle filter (`options_.occbin.filter.particle.status`) with `heteroskedastic_filter`: refused; pydyn's own, `obc_filter='particle'`, takes it (this port draws its particles with constant shock variances) | (c) 3 h |
| OccBin | `filtered_vars` and the covariances with the inversion filter (Dynare switches them off), `loglinear` (Dynare's results are incoherent) | (a) |
| OccBin | Particle filter: the six diagnostic figures that Dynare draws only under MATLAB (`docs/OCCBIN_PPF.md`) | (a), not verifiable under Octave |
| Forecasts | `varexo_det` forecasts at order 3 or with pruning | (a) |
| Extended path, perfect foresight | `solve_algo = 11` / `ep.solve_algo = 11` (the PATH solver, a MATLAB add-on) | (a) |
| Perfect foresight | `varexo_det` (the preprocessor refuses it) | (a) |
| Semi-structural | `pac.estimate` with `particleswarm`; PAC lags other than 1 and non-additive residuals | (a) |
| Identification | Dynare's unit test `BrockMirman_PertParamsDerivs.mod` calls internal functions pydyn does not offer from MATLAB lines (`dynamic_g2`, `dynamic_g3`, `identification.legacy_dynamic_g1`, `d2flag = 1`). The numbers are tested directly in `tests/test_mom.py`. (The other unit test, `burnside_3_order_PertParamsDerivs.mod`, runs) | (c) 2 h |
| Output | Reports: the function form `write(r)` (use `r.write()`); a `compiler` other than a TeX engine from a .mod file (docs/REPORTING.md) | (a) |
| Data | `dseries`: the operation history (`ops`), saving as `.m` or `.csv`, `.xls` files, `flip`, `vertcat`, `projection` and other rarer methods | (c) |

Supported, although older versions of this file said otherwise: Markov-switching SBVARs (`docs/MS_SBVAR.md`; Dynare 7.2 has no
MS-DSGE estimation), heterogeneous-agent models (`docs/HETEROGENEITY.md`), whole TaRB chains (checked in the acceptance sweep:
`fs2000_tarb`, `fs2000_recover_tarb`, `cet_tarb`), the online sampler (`docs/ONLINE.md`), the balanced growth path tools (`docs/BGP.md`), `osr` with
`opt_algo = 101`, `with_epilogue` in the three decompositions, figures after `squeeze_shock_decomposition`, the LaTeX files of
forecast and `occbin_graph` figures, `oo_.initval_series`, `oo_.time`, and backward models with `histval` and `maximum_lag > 1`.
`dseries` covers names, dates, arithmetic, lags and leads, the common transformations (cumulation, differences, growth rates
also weekly and daily, centring, detrending, HP and one-sided HP filters, Baxter-King, rounding), `chain`, `backcast`,
`insert`, tags, summary statistics, renaming and removing, field, brace and paren assignment (Dynare's merge rules), and MAT,
`.csv`, `.m` and `.xlsx` files.

## 2. The MATLAB interpreter and `pydyn.dynare()`

The interpreter runs the MATLAB code people put in `.mod` and steady-state files. It is sandboxed:
- Python builtins are unreachable.
- Helper functions from `addpath` folders are interpreted, never run natively.
- Writes are confined to the model's folder and never overwrite files pydyn did not write, with two exceptions, as in Dynare (never a link, a
  model source or a program): `save_params_and_steady_state` replaces the data file it names, and `save` replaces a `.mat` file and keeps the
  original as `<name>.mat.orig`. Both give a warning.

It deliberately refuses these (checked 2026-12-25; kind (c), each on demand, a few hours for any one of them):
- **Data types and objects:** complex numbers, classes, `containers.Map`, function handles beyond simple ones, N-d cell and char arrays.
- **Environment and time:** file I/O other than the sandboxed operations (`save`, `delete`, `copyfile`, `mkdir` in the model folder, read-only `isfile`/`isfolder`/`exist`), `fileread`, shell commands, and results that depend on the clock (`clock`, `datestr(now)`; `tic`/`toc` run).
- **Random numbers:** generators other than Octave's Mersenne Twister. `rand`/`randn`/`randi`/`randperm` are bit-exact with Octave 8.4, not with MATLAB.
- **Places where Octave and MATLAB disagree or are undocumented:** certain deletions; `sprintf` of negative values with `%u`/`%o`/`%x`; `all(X,dim)` with NaN above the first dimension; `unique` of non-0x0 empties.

`oo_.dr.fuu` does not exist with `k_order_solver`, as in Dynare.

- **Statements formerly refused, now implemented:** `load_results_after_load_mh` (`results_est.py`, `docs/MH_FILES.md`), `shock_paths` (with both perfect foresight commands, `overwrite` and `exogenize`/`endogenize` included: `tests/test_shock_paths_rf4.py`, `tests/data/review/deterministic/s2_paths*`), `simul(...)`, `filter_decomposition` (`tests/test_refusals_rf2.py`); `smoother_redux` stays refused with `filter_decomposition`, or a diffuse phase together with correlated measurement errors.

## 3. Numerical differences that are expected

- **Steady states.** Under `pydyn.dynare()` every internal steady-state solve starts from the live `oo_.steady_state` with `options_.solve_algo`, as Dynare's `resol`/`evaluate_steady_state` does, so a point that already satisfies Dynare's tolerance is kept and `oo_.dr.ys` equals `oo_.steady_state`. The plain API polishes to about 1e-12, so it can differ from Dynare at the 1e-5 level on badly scaled models.
- **Optimisers.** The optimisers are ported and follow Dynare's path until rounding noise separates them (in Octave mode the traced runs agree call for call; see `docs/WRONGS_NOTES.md`, round 6). On flat likelihoods or chaotic paths the stopping points can still differ; in the current Octave-mode sweep no file is `wrong` or `partial` (`docs/ACCEPTANCE.md`). The tests state each tolerance and its cause.
- **Ill-conditioned models.** For example, on `nk_baseline` the decision rules agree to about 2e-9, not 1e-12.

- **Shock variances that change, and forecasts (as Dynare).** With `heteroskedastic_filter`, the filter's forecasts several periods ahead keep the
  variances of the next period over the whole horizon. `estimation(..., forecast=)` uses the standard deviations of the `shocks` block (or their estimates),
  not those of the last period of the sample: a shock switched off with `heteroskedastic_shocks` comes back in the forecast. pydyn says so once per
  run (`HeteroskedasticForecastNote`). For a shock that is active only in the first segment, set its standard deviation to 0 in `shocks`
  and give the first segment in `heteroskedastic_shocks`: it then stays off.

## 4. Dynare 7.2 defects found

Where Dynare 7.2 has what looks like a defect, pydyn gives the corrected result by default and `pydyn.dynare(..., replicate_dynare_bugs=True)` reproduces Dynare's. The registry
(`pydyn/dynare_bugs.py`) holds every one with its id; each has a section in `docs/DYNARE_BUGS.md` (`#dynare-bug-<id>`), a `DynareBugWarning` where a run reaches it,
and a test of both modes. A summary of the ones found in the ports, by area:

- **Steady state**: `dynare-solve-block-columns` (solve_algo 2/4 on structurally singular systems), `backward-initial-guess-redraw`.
- **OccBin**: `occbin-initial-state-moved-twice`.
- **Smoother, posterior statistics**: `smoother-multivariate-diffuse`, `smoother-univariate-uncertainty`, `filter-initial-state`, `pm3-filtered-variables-step`,
  `pm3-k-step-ahead-variances`, `posterior-smoother-auxiliary-loglinear`, `occbin-k-step-variance-regimes`, `occbin-posterior-duration2`,
  `smoother-redux-zero-variances`, `redux-heteroskedastic`, `redux-updated-after-missing-period`.
- **Estimation**: `init-state-draw-no-proposal-density`, `slice-initial-states-fixed-values`, `slice-loglinear-initial-states-in-levels`, `hssmc-final-resampling-log-posterior`, `check-calibrated-covariances-no-correlation`, `mcmc-jumping-covariance-file`, `dsge-var-sample-size`, the analytic-derivation defects (`ad-*`),
  `csminwel-analytic-gradient`, `simpsa-contraction`, the Metropolis-file defects (`mh-*`).
- **Method of moments**: `mom-analytic-se-steady-state-parameters` and the others in `docs/METHOD_OF_MOMENTS.md`, "Differences from Dynare".
- **Forecasts**: `forecast-hpd-bands-trend`, `forecast-prefilter-var-list`, `posterior-measurement-error-cholesky`.
- **Particle filters**: `particle-resampling-threshold`, `particle-sis-generic-no-resampling`, `particle-stratified-resampling`, `particle-apf-student-weights`,
  `particle-iterate-law-of-motion`, `particle-auxiliary-pruning`, `particle-smooth-resampling`, `particle-pruned-initial-state`,
  `particle-initialization-2-finite-check`, `nonlinear-singular-initial-covariance`.
- **Other nonlinear filters**: `nlkf-predictive-density`, `gf-measurement-timing`, `gf-weight-floor`, `gmf-measurement-timing`, `gmf-component-covariances`,
  `gmf-shock-mixture-variance`, `cpf-proposal-state-space`, `cpf-murrayjonesparslow-timing` (`docs/NONLINEAR_FILTERS.md`).
- **OccBin**: `occbin-write-regimes-rows`, `occbin-inversion-filter-rng`, `occbin-check-ahead-periods`.
- **Backward models**: `backward-lagged-exogenous-history`.
- **Epilogue**: `epilogue-six-decimal-rounding` (the six-decimal rounding and the lead read as a lag).
- **Optimal policy**: `korder-welfare-index-order` (`evaluate_planner_objective` at order 2; all of Dynare's tests have one shock, so it is unconfirmed there).

Reproduced by default, without a switch, because they are intended or the owner has not decided (`AGENT_REPORT.md`, "needs the owner's decision"):
- `gf` and `nlkf` with sigma points use no resampling options (intended: the nodes are deterministic).
- `merge` of two dseries sorts the variable names (`unique(..., 'last')`).
- `conditional_likelihood.order` other than 1 gives the ordinary likelihood, as in Dynare, with a warning (decided, 29 December:
  it stays so).
- `dseries` now has `chain`, `backcast`, `insert`, `baxter_king_filter`, the one-sided HP filters, weekly and daily `ydiff`,
  `ygrowth` and `dgrowth`, tags and `.xlsx` files (`tests/test_dseries_rest.py`).
- Corrected, `replicate_dynare_bugs=True` as Dynare ([list](DYNARE_BUGS.md#dynare-bug-dseries-backcast-first-variable)):
  `backcast` of several variables, the tags of `[a, b]` and of `merge`, and the one-sided HP filters with `'hpfilter'`.
  `insert` after the last variable runs in both modes (Dynare runs or stops by the operation history, which pydyn does
  not keep).
- pydyn accepts `./`, `.*` and `.^` between two series. Dynare's class has no such method, so Dynare stops there.
- A `.mat` file in Octave's text format (what `ts.save` writes under Octave by default) is refused; save it with `-v7`.
- Sums and differences of series with different numbers of variables name the result differently from Dynare (`a - t` gives
  the names of `t`; Dynare repeats `a`'s).

**Behaviour of Dynare that pydyn follows, or leaves out without a warning** (owner's decisions, 23 Dec 2026)
- *`sub_draws` carries over (as Dynare, both modes).* A `sub_draws` that is not set is worked out from the draws of the first estimation that needs it and stored in
  `options_`; later estimations use that number, however many draws they have. Set `sub_draws` in the later command to change it.
- *`oo_.autocorr` after a longer `ar`.* Dynare keeps the cells of the earlier run beyond the new `ar`. pydyn's `oo_.autocorr` has the cells of the last run only;
  `replicate_dynare_bugs=True` keeps the old ones. No warning.
- *`noprint` after `prior irfs(distribution)`.* Dynare leaves `options_.noprint = 1` (unless `moments(distribution)` is asked for in the same command), so later
  commands print nothing. pydyn leaves `noprint` as it was; `replicate_dynare_bugs=True` does as Dynare. No warning.
- *Empty cells of a `.csv` data file (both modes).* pydyn reads them as missing observations, as Dynare does under MATLAB. Dynare under Octave reads them as 0
  (`csvread`).

**Dynare's own test suite**
- Several test files call functions absent from 7.2.
- Some files are missing from `meson.build`.

## OccBin smoother: forecasts, covariances, diffuse filter (25 Dec 2026)

`filter_step_ahead`, `filter_covariance`, `smoother_redux` and the diffuse filter work with the OccBin smoother, checked against
Octave (`tests/test_occbin_smoother_fsa.py`).

- Until 25 December 2026 the OccBin likelihood and smoother ignored `heteroskedastic_filter` without saying so (constant shock
  variances). Fixed.
- The k-step covariances beyond one step take each period's own shock impact matrix
  ([`occbin-k-step-variance-regimes`](DYNARE_BUGS.md#dynare-bug-occbin-k-step-variance-regimes)). The shock covariance is still that
  of the next period at every step, as in Dynare: with `heteroskedastic_filter` the variances of later periods are not used. (Ruling of 29 December 2026: not a bug. It depends on whether
  the forecaster takes the changed variance to last; the manual says that the variances change "unexpectedly".)
- Only the smoother has the diffuse filter. The piecewise **likelihood** refuses it: `estimation(diffuse_filter)` or `lik_init=3` with OccBin
  stops with a message, where Dynare runs it.
- With `smoother_redux` and the diffuse filter Dynare can stop with a singular-F error from its linear smoother where pydyn
  (which runs that one univariate) returns results.
- When the smoother is close to singular (for example two observed variables driven by one shock while the constraint binds),
  rounding decides the smoothed values of weakly identified variables: agreement with Dynare is then about 1e-4, not 1e-7.

## OccBin posterior bands (25 Dec 2026)

`filter_covariance`, `filter_step_ahead`, `smoothed_state_uncertainty` and the bands of the binding regimes (with their figures)
work after MCMC, checked against Octave (`tests/test_occbin_posterior_bands.py`). With `smoothed_state_uncertainty` the initial
state of each draw is drawn at random, with Dynare's random numbers.

Corrected (ruling 29 December): for a draw whose regimes are periodic the bands take the regimes the smoothed path belongs to, where
Dynare stores the last ones tried ([`occbin-posterior-periodic-regimes`](DYNARE_BUGS.md#dynare-bug-occbin-posterior-periodic-regimes)).

Dynare's OccBin particle filter (ppf): its eight suspected bugs are ruled, corrected or passed by default ([OCCBIN_PPF.md](OCCBIN_PPF.md#dynares-bugs)).  Comparisons with
Dynare need `replicate_dynare_bugs=True`.

## Shock decomposition figures: type, realtime, dates, the annual squeeze (25 Dec 2026)

`pydyn.dynare()` now draws `plot_shock_decomposition` with `type` (qoq, yoy, aoa), `realtime`, `vintage`, `plot_init_date`,
`plot_end_date` and `options_.plot_shock_decomp.q2a`, and writes the matching spreadsheets. The annual numbers match Octave to
1e-10 (`tests/test_q2a.py`). Since 30 December also `use_shock_groups` and `detail_plot`, alone or with all of these:
[FORECAST_DECOMPOSITIONS.md](FORECAST_DECOMPOSITIONS.md#figures-of-plot_shock_decomposition). Still refused: `init2shocks` (`pydyn.plotting` has it).

Dynare stops on these or gives nonsense; pydyn's corrections are in [DYNARE_BUGS.md](DYNARE_BUGS.md): `q2a-without-name-stops`,
`aoa-decomposition-first-year-dropped`, `decomposition-spreadsheet-names`, `q2a-aux-without-realtime-stops`, `q2a-entry-without-aux-stops`, `plot-dates-outside-sample-stop`, `q2a-type-4-complex`; the label and
the Excel file name of the initial-condition decomposition: `initval-decomposition-label`, `initval-decomposition-file-names`.

Kept as Dynare: with `flip`, q2a and a realtime decomposition the sign is flipped twice.

Periods after the sample: `options_.shock_decomp.forecast_periods = N;` (pydyn's own; refused with `forecast_type` and in OccBin models),
[FORECAST_DECOMPOSITIONS.md](FORECAST_DECOMPOSITIONS.md).

## OccBin's piecewise Kalman filter is not bit for bit in Octave mode

Likelihoods agree with Dynare 7.2 under Octave to about 1e-14, not exactly. With `mode_compute=5` the finite differences of the search
magnify this: on a small model the two paths separate in the first gradient and end at -27.644720 (pydyn) and -27.644723 (Octave).

Traced on 25 December 2026, term by term, at the parameter vectors Octave evaluated:

1. The initial covariance was solved with numpy's operators. Corrected: Octave mode now uses Octave's.
2. The products, `det` and `inv` of each filter update are numpy's (compiled kernel and Python path). Dynare's intermediates of an update
   are reproduced bit for bit with Octave's operators, and not with numpy's.
3. The updated state of an update is the OccBin solver's simulated path minus the steady state (`kalman_update_algo_1.m`). The solver
   also uses numpy's operators: with 1 and 2 changed, this state still differs by about 1e-16 from the second update on, and the likelihood
   terms from the eighth period.

To close the gap the OccBin solver, its rules and both filters, compiled kernels included, need Octave's operation order (about a day).
Changing the filter alone (step 2) moves the search's end point on the small model from 2.5e-4 to 2.7e-5 of Octave's (relative,
largest parameter difference), not to zero; it is not applied, as it also switches the compiled filter off in Octave mode.

**A last digit in Octave mode.** The OccBin Kalman filter now takes its first covariance with exactly Octave's operations; the later
steps still use numpy's. In `occbin/filter/NKM_non_restrict_state_space` the Laplace approximation therefore differs from Octave's
by 1.4e-15 relative. It was equal before, by coincidence of the rounding (checked by undoing this one change).

## The piecewise Kalman filter after a regime search that cycles

**Ruled (26 December 2026): Dynare's behaviour stays the default, in both modes.** pydyn warns when there is a periodic solution and offers
`filter.periodic_solution_state = 'last_update'` as an option. Registered as noted, not corrected: [`pkf-cycle-two-states`](DYNARE_BUGS.md#dynare-bug-pkf-cycle-two-states),
which also describes the warnings.

**What a user sees.** The bound binds and little or nothing is observed for some quarters. The expected spell at the bound should then fall by one
per quarter. Instead it jumps, for example 6, 7, 3, 5, 1, 3, 0, 1. Later quarters can lose many log points.

**Where it starts.** In each period the filter searches for a regime that fits the data and the state. Sometimes the search returns to a regime it
has already left: it cycles. This happens most often when only the policy rate is observed at the bound. It can also happen with all series observed,
and with measurement error.

**The fault** (`+occbin/kalman_update_algo_1.m`; `kalman_update_algo_3.m`, lines 258-271, for the smoother):

- Lines 291-293 run the solver once more, with the shocks and the state of the update *before*.
- Line 305 then repeats the update under the chosen regime. This gives new shocks and a new state.
- Line 330 still takes the filtered state from the solver run, so from the old shocks.
- The next period predicts from this old state (line 374). It smooths from the new one (line 448).
- Without data nothing brings the two together. They change places every period, so the spell follows one state in even quarters and the other in odd ones.

**The option `'last_update'`.** The filtered state is that of the last update, and the next prediction starts from it. If no search cycles, every number stays the
same to the last bit. If one cycles, results change, also with complete data. To use it: `OccbinEstimation(model, occbin={"filter.periodic_solution_state": "last_update"})`, or
`options_.occbin.filter.periodic_solution_state = 'last_update';` in the `.mod` file.

**When the spell must fall by exactly one.** Nothing is observed in the quarter; the quarter before ended with a regime that fits its own state (no
cycle); and the solver picks the same solution again if there are several. After a cycle the first quarter without data may move by another number,
because the last regime with data did not fit its state. From the second quarter on it falls by one.

**Size.** Measured against a particle filter (`obc_filter='particle'`, order 1, 1,000 particles, 3 seeds) on data simulated from Dynare's NKM test model, 120
periods, small measurement error. Errors of the log likelihood, samples with a cycle only:

| Data | Samples | Dynare: median size of the error (largest) | `last_update` |
|---|---|---|---|
| Only the policy rate observed in 7 quarters at the bound | 38 | 19.1 (189) | 2.7 (44) |
| One such quarter, then 6 without data | 57 of 1,422 | 1.8 (34) | 1.4 (34) |
| Complete | 20 of 1,498 | 0.5 (5.7) | 0.5 (5.6) |

The errors that remain are the filter's own approximation; samples without a cycle have them too.

**What to do today.**

- Find out whether a sample is affected: `OccbinEstimation(model, occbin={"filter.periodic_solution": False})`. The filter then stops in the first period whose
  search cycles. In all 38 samples above it stopped.
- This setting is a check, not a cure: it rejects the parameter vector. Relaxation and more iterations did not help.
- Measurement error does not remove the fault. It may only happen that no search cycles.
- Compare with `obc_filter='particle'`, or with a sample that ends before the quarters without data.

The smoother's real-time pass has the same fault, so `oo_.UpdatedVariables` is affected. Dynare's OccBin particle filter uses the same update for each particle; the
option changes it there too, to little effect: on 44 samples with a cycle (1,000 particles) the median error of its log likelihood against
pydyn's particle filter is 11 with `'dynare'` and 12 with `'last_update'` (nearer in 25, further in 5). It warns about periodic solutions too. Tests: `tests/test_pkf_gaps.py`.

Likewise one entry of `oo_.occbin.smoother.aK` in `occbin/filter/NKM_calib_smoother` moved in its last digit (1.8e-15 relative) when the
smoother learnt to forecast several periods ahead. The array differed from Octave's by up to 2.8e-14 before and does so now.
