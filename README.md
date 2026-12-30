# pydyn

Python front end for Dynare models with no MATLAB/Octave at run time. It runs the Dynare
preprocessor (C++) on a `.mod` file, reads the JSON it writes, and does the numerical work in Python.

## Installation

pydyn needs Python 3.11 or newer and the Dynare 7.2 preprocessor. It does not need MATLAB or Octave.
It is not on PyPI: `pip install pydyn` installs another, unrelated package. Install from this repository:

```sh
pip install .
```

**The preprocessor.** Dynare has no package of the preprocessor alone, so build it from the source (Ubuntu 24.04 or later):

```sh
sudo apt install g++ meson ninja-build pkgconf flex libfl-dev bison libboost-dev curl xz-utils
curl -fLO http://archive.ubuntu.com/ubuntu/pool/universe/d/dynare/dynare_7.2.orig.tar.xz
mkdir dynare-7.2 && tar -xf dynare_7.2.orig.tar.xz -C dynare-7.2 --strip-components=1
(cd dynare-7.2/preprocessor && meson setup build && meson compile -C build dynare-preprocessor)
export DYNARE_PREPROCESSOR=$PWD/dynare-7.2/preprocessor/build/src/dynare-preprocessor
```

A Dynare 7.2 installation has the same program; point `DYNARE_PREPROCESSOR` at it. Dynare 6 does not work.

**Optional libraries**, built once from the same source. Run these in pydyn's repository:

```sh
korder/build.sh /path/to/dynare-7.2       # order 2 and above (g++ and gfortran 13 or newer, liblapack-dev, libblas-dev;
                                          # libsuitesparse-dev for the bytecode option).  At order 1, obc_filter='enkf' and
                                          # 'particle' run without it (the same rules up to rounding)
msbvar/build.sh /path/to/dynare-7.2       # the ms_* commands (libboost-dev)
```

Both copy the library to `~/.local/share/pydyn` (`$PYDYN_LIB_DIR` sets another folder), where an installed pydyn finds it.
The compiled kernels are built on first use if there is a C compiler ([below](#compiled-kernels-optional-automatic)).

**Optional packages.** Without them pydyn refuses the feature or uses a substitute, and the tests that need them skip.

| Package | For |
|---|---|
| `matplotlib` | figures |
| `openpyxl` | reading and writing Excel files (written as `.xlsx`, also where Dynare writes `.xls`) |
| `libblas3`, `liblapack3` (the reference ones) | [Octave mode](#two-arithmetic-modes), bit for bit |
| `libslicot0` | `lik_init=4` as Octave computes it |
| `libglpk40` | `qp` from an infeasible start |

## Five lines

```python
import pydyn

res = pydyn.dynare("model.mod")   # runs the file as Dynare does and prints Dynare's tables
res.oo_.dr.ghx                    # decision rules, laid out as in MATLAB
res.oo_.irfs.y_e                  # response of y to the shock e
```

`pydyn.dynare(..., quiet=True)` prints nothing. `noprint`, `nomoments`, `nocorr`, `nofunctions` and `options_.noprint` work as in Dynare
(as in Dynare, the estimation results are printed even with `noprint`).
Results are printed as Dynare prints them: the tables of `stoch_simul`, estimation (mode, MCMC diagnostics, posterior), moments,
`method_of_moments`, `identification`, `sensitivity`, `model_diagnostics`, `model_comparison`, the BVAR commands and the OLS, SUR,
Gibbs and PAC estimators.
Progress lines are left out: iterations of the optimisers, samplers, particle samplers and the perfect-foresight solver, and timings.
In the default mode the printed t-statistics of maximum likelihood can differ from Octave's in the 4th digit: the optimiser stops at a
point that differs within its tolerance. With `octave_exact=True` they are the same.
The response to a shock of one standard deviation, by its name, from Python alone:

```python
m = pydyn.Model(pydyn.run_preprocessor("model.mod"))
resp = pydyn.irf(pydyn.first_order(m), "e", periods=40)
```

## Where pydyn differs from Dynare 7.2

pydyn corrects known bugs of Dynare and warns when a run reaches one. `replicate_dynare_bugs=True` gives Dynare's output.
All of them are in [docs/DYNARE_BUGS.md](docs/DYNARE_BUGS.md). The ones that change results most often:

| Where | Dynare 7.2 |
|---|---|
| [`stoch_simul` after `loglinear`](docs/DYNARE_BUGS.md#dynare-bug-loglinear-flag-not-cleared) | keeps the logged flag |
| [Forecast bands with a trend](docs/DYNARE_BUGS.md#dynare-bug-forecast-hpd-bands-trend) | leaves the trend out of the bands |
| [Posterior variance, several chains](docs/DYNARE_BUGS.md#dynare-bug-mh-posterior-variance-parts) | too small |
| [Nonlinear filters `nlkf`](docs/DYNARE_BUGS.md#dynare-bug-nlkf-predictive-density) and [`gf`](docs/DYNARE_BUGS.md#dynare-bug-gf-measurement-timing) | wrong likelihood |
| [Multivariate diffuse smoother](docs/DYNARE_BUGS.md#dynare-bug-smoother-multivariate-diffuse) | drops terms |
| [Partial information](docs/DYNARE_BUGS.md#dynare-bug-pinfo-added-measurement-error) | adds measurement error |
| [Autocovariances at order 3](docs/DYNARE_BUGS.md#dynare-bug-pruned-order3-autocovariances) | leaves a term out |
| [Analytic standard errors of GMM](docs/DYNARE_BUGS.md#dynare-bug-mom-analytic-se-steady-state-parameters) | wrong where the steady state sets a parameter |
| [`loglinear` with `varexo_det`](docs/DYNARE_BUGS.md#dynare-bug-loglinear-varexo-det-levels) | mixes levels and logs |
| [`dseries` `backcast`](docs/DYNARE_BUGS.md#dynare-bug-dseries-backcast-first-variable) and [`merge`](docs/DYNARE_BUGS.md#dynare-bug-dseries-merge-tags) | wrong starting values; tags swapped |

The figures' colours can be chosen (pydyn's own, `options_.palette` or `dynare(..., palette=)`): [docs/PALETTES.md](docs/PALETTES.md).

Shock decompositions can go on into a forecast with one line (pydyn's own, `options_.shock_decomp.forecast_periods = N;`):
[docs/FORECAST_DECOMPOSITIONS.md](docs/FORECAST_DECOMPOSITIONS.md).

## Status

| Piece | State |
|---|---|
| Preprocessor runner, JSON model loader | done (Dynare 7.2 JSON layout; 6.0 differs and is not supported) |
| Parameters, `initval`, `shocks`, `steady_state_model` | done |
| Changing parameters and re-solving without reloading (`set_param`, `set_params`) | done, validated |
| Steady state: analytical block, numerical, MATLAB steady-state files and `.m` helpers (interpreted or translated), Python functions; Dynare's random restarts, `maxit`, and ports of `solve_algo` 4, 9, 13, 14 | done, validated |
| MATLAB code in `.mod` files (control flow, matrices, `M_.params`, `set_param_value`, ...) | done, validated on Dynare's test suite |
| First-order solution (`ghx`, `ghu`, IRFs, simulation) | done, validated |
| OccBin piecewise-linear simulation, one or two constraints, `curb_retrench` | done, validated |
| OccBin impulse responses (`Occbin.irf`) | done, validated |
| Any order (2 and above) through Dynare's C++ k-order library (`oo_.dr.g_0..g_k`, `dr.pruning`; derivatives of every order the preprocessor writes) | done, validated (orders 3-7 against Octave and Burnside's analytical solution: `tests/test_higher_order.py`, `docs/HIGHER_ORDER.md`) |
| Simulation, GIRFs, simulated moments and forecasts at any order, with and without pruning (orders 1, 2 and pruned 3: Dynare's MATLAB recursions; unpruned 3 and above: Dynare's Fortran `k_order_simul`, compiled into the k-order library) | done, validated (higher-order paths against Octave and Burnside's solution in `tests/test_higher_order.py`; pydyn's k-order library gives the same bits in every run with one thread (the default), not with `threads=2` or more (`docs/HIGHER_ORDER.md`, "Rounding"); bit-identity with Octave at orders >= 3 holds only to about 3e-15, because Dynare's own thread pool adds in an order that changes from run to run) |
| Model-local (`#`) and auxiliary variables (leads/lags beyond one, on endogenous and exogenous) | done, validated |
| Perfect foresight: `initval`/`endval`/`histval` with or without `steady`, `shocks`, `mshocks`, homotopy, `linear_approximation`, `endogenous_terminal_period`, purely backward/forward/static and linear models | done, validated |
| Perfect foresight with complementarity conditions (`lmmcp`, `[mcp=...]` tags and the perpendicular syntax; port of Dynare's LMMCP solver) | done, validated (lower bound binding 11 periods; two-sided bound) |
| Perfect foresight with expectation errors (`learnt_in`), and a helper for sequences of unanticipated shocks | done, validated |
| Perfect foresight: controlled paths, `initval_file`/`histval_file`/`datafile` (CSV, .mat, .m), vector shock values, `robust_lin_solve`; MATLAB code reading or writing `oo_.steady_state` | done, validated (acceptance sweep, Octave mode: `deterministic_simulations`: all 72 files Dynare ran agree within the comparer's tolerance classes (rtol 1e-8 for deterministic fields, `docs/ACCEPTANCE.md`); 4 more are Dynare failures or xfail) |
| OccBin options: periodic solutions, regime guesses, check-ahead and reset settings, Dynare's error codes, Dynare-style IRFs (`irf_occbin`); in `pydyn.dynare()` `options_.occbin` is live and `occbin.solver`, `occbin.setup`, `occbin.irf`, `occbin.forecast` run from MATLAB lines | done, validated |
| `loglinear` in `stoch_simul` (rules, IRFs, simulation and moments in logs; order 1 only, as in Dynare) | done, validated |
| `dr=cycle_reduction` / `dr=logarithmic_reduction` in `stoch_simul` (`dr_cycle_reduction_tol`/`_maxiter`, `dr_logarithmic_reduction_tol`/`_maxiter`; ports of Dynare's `cycle_reduction.mex` and `logarithmic_reduction.mex`, same recursion, stopping rules and error codes 401-403, 411-413; orders 1 and 2: at order 2 the reduction replaces the QZ of Dynare's MATLAB second-order path, see the next row; `k_order_solver` is an error as in Dynare) | done, validated (`decision_rules/first_order/walsh`, `fs2000_cr`, the unit-test problems of `cyclereduction.m` / `logarithmicreduction.m`) |
| Order-2 decision rules by Dynare's default algorithm (`dyn_first_order_solver.m` + `dyn_second_order_solver.m`: pydyn's first-order solution, then Dynare's own `gensylv` and Kronecker kernels from the C++ library; stores `oo_.dr.fuu`), selectable with `pydyn.dynare(order2_solver='dynare')`; the other algorithm is the C++ k-order library (`'korder'`, what `k_order_solver` runs) | done, validated against Octave (`tests/test_second_order.py`: the second-order step reproduces Dynare's bits when given Dynare's first-order rules; `docs/SECOND_ORDER_NOTES.md`) |
| Moments: theoretical (incl. HP/band-pass filtered, pruned order 2 and pruned order 3), simulated, variance decompositions | done, validated |
| Kalman smoother, shock decomposition, initial-condition decomposition (stationary and diffuse, missing data, observation trends) | done, validated |
| Smoother and decompositions at the posterior mode/mean/median, ML mode, prior mean/mode or any parameter vector | done, validated at Dynare's own vectors |
| Shock groups, `init2shocks`, real-time decomposition, squeeze; decomposition figures (bars, detail panels, year-on-year, flip, steady state) | done, validated incl. the plotted bars against Dynare's drawing calls |
| Estimation at first order: Kalman likelihood (stationary, diffuse, missing data, univariate), Dynare's priors, posterior mode, Laplace approximation, random-walk Metropolis-Hastings (`estimated_params` bounds act during mode finding only, as the manual says: [bug](docs/DYNARE_BUGS.md#dynare-bug-mcmc-estimated-params-bounds)) | done, validated |
| Posterior samplers beyond RWMH (`pydyn.samplers`): slice (univariate, rotated, multimodal), TaRB (block optimiser: `mode_compute` 1-10 and 101, as `posterior_sampler_options`), independent MH, RWMH/independent MH with Student proposals, SMC (`hssmc`, `dsmh`), `posterior_sampler_options`; through `pydyn.dynare` SMC runs without a mode search and gives posterior statistics from the particles; DSGE-VAR `bayesian_irf`; `filter_decomposition`; `shock_decomposition_backward`; `perfect_foresight_problem`; `var_expectation` `evaluate` | done, validated: replay of Dynare's chains from its seeds (exact for slice, independent MH, Student RWMH; SMC 3e-10 from Dynare's initial particles; TaRB block by block, whole-chain statistics inconclusive) |
| Estimation at order 2 and above (`NonlinearEstimation`): Dynare's nonlinear filters `sis`, `apf`, `cpf`, `gf`, `nlkf` and `gmf` (unscented/cubature/Monte Carlo), with pruning (`sis`, `apf`) and the resampling options; the wrong likelihoods of Dynare 7.2's `gf`, `gmf`, `nlkf`, `cpf` and `apf` are corrected and missing observations (NaN) are accepted, which Dynare refuses: see `docs/NONLINEAR_FILTERS.md` (which filter to use, accuracy, mixed frequencies); common random numbers per evaluation; `mode_compute=8` (Dynare's simplex, ported); RWMH through the existing sampler; `observation_trends`, `heteroskedastic_filter` and `endogenous_prior`, which Dynare has at order 1 only ([guide](docs/NONLINEAR_FILTERS.md#options-of-the-linear-case)) | done, validated (corrected filters: equal to the exact Kalman likelihood on linear models, against an independent particle filter at order 2; with `replicate_dynare_bugs`: Dynare's likelihood to 1e-9 to 1e-11 given identical draws, via a bit-exact port of Octave's random number generator; simplex path identical); `nonlinear_filter_initialization=2` (5000-period simulation from the run's Octave stream, pruned or not) validated against Dynare to 1e-10; `gmf` likelihoods validated against Dynare to 1e-9; order 3 through Dynare's `local_state_space_iteration_3` (pruned or not: sis, apf, gf, nlkf validated bit for bit in Octave mode) and above 3 through `local_state_space_iteration_k` (Dynare 7.2's call is broken there: see `docs/HIGHER_ORDER.md`); the online (Liu-West) sampler is not ported; the likelihood at the initial values is evaluated by the checks as Dynare does, so the global random stream continues behind its `nonlinear_filter_initialization=2` draws |
| Stochastic extended path (`extended_path`; `use_first_order_solution` supported): dense and sparse (`algo=1`) tree, Tensor-Gaussian-Quadrature / Unscented / Stroud-Cubature-3 / Stroud-Cubature-5 rules, `hybrid=2` correction and `hybrid > 2` (`g_0` of the k-order rule of that order), `extended_path_mc` (order 0) | done, validated against Dynare 7.2 (oo_, M_; `ep/burnside`, `ep/hybrid/rs`) |
| `smoother_redux` (reduced-state-space smoother: static variables rebuilt from the state, with the covariances of all variables, which Dynare leaves partly at zero: [bug](docs/DYNARE_BUGS.md#dynare-bug-smoother-redux-zero-variances)) | done, validated, also with OccBin and `heteroskedastic_filter`; refused with `filter_decomposition`, or diffuse periods together with correlated measurement errors |
| The `prior` command (state-space fields of `oo_.dr`, `oo_.prior`, `options_.varlist`) | oo_ and M_ validated; the sub-commands' displays and files are reported as not produced |
| Posterior analysis (`pydyn.posterior`, `pydyn.posterior_plots`): posterior statistics and HPD intervals, modified harmonic mean, model comparison, convergence diagnostics (inefficiency factors, Geweke, Brooks-Gelman, Raftery-Lewis), jscale tuning, jumping covariances, posterior IRFs, mode_check, prior and posterior densities; csminwel ported (default optimiser when the .mod file gives no `mode_compute`); newrat (`mode_compute=5`, Dynare's default) ported with `Hessian=0`, `1` and `2`; `mode_compute` may be a user function (interpreted m-file in the .mod folder or a Python callable), `InitialInverseHessian` may be a matrix expression; the slice sampler without `slice_initialize_with_mode` runs no optimiser and takes `posterior_mode` from the chain, as Dynare | done, validated (sampler reproduces Dynare's chains exactly given Dynare's random numbers) |
| Posterior (and prior) distributions of endogenous statistics (`pydyn.posterior_moments`, `Estimation.posterior_moments` / `.posterior_smoother`): `moments_varendo` (covariances, correlations, autocorrelations, variance decompositions incl. conditional and measurement-error variants), smoothed/updated/filtered variables, shocks and measurement errors, `filter_step_ahead` | done, validated with Dynare's own sub-draws (1e-12 to 1e-15) |
| Method of moments (`method_of_moments`): GMM at orders 1-3, SMM, matching of impulse responses (frequentist and Bayesian), weighting matrices, optimiser lists, analytic standard errors and Jacobian, figures and TeX tables; guide and worked example in `docs/METHOD_OF_MOMENTS.md`, `examples/irf_matching/` | done, validated on Dynare's 24 test files: bit for bit in Octave mode except for traced rounding (`tests/test_mom.py`) |
| OccBin likelihood (piecewise Kalman filter, inversion filter), OccBin smoother and shock decomposition, estimation (`OccbinEstimation`: mode, Laplace, MH) | done, validated on Dynare's OccBin filter tests |
| Dynare's OccBin particle filter (`options_.occbin.filter.particle.status`) and `occbin.posterior_importance_sampling` | done, validated against Octave (`docs/OCCBIN_PPF.md`); refused: its `ensemble_kalman_filter` branch, where Dynare stops |
| External functions in the model block (Python callables or `.m` files via the interpreter; Dynare's numerical derivatives when none are supplied) | done, validated on Dynare's tests/external_function |
| `varexo_det` in stochastic models (decision-rule terms at orders 1-2, `simult_varexo_det` simulation) | forecast numbers and the oo_ fields of the rule terms (`dr.ghud`, `dr.ghxud`, `dr.ghudud`, `dr.ghuud`, also with `exo_det_length = 0`) validated (`tests/test_varexo_det.py`; acceptance `forecast/*varexo_det*`: 5 `match`) (perfect foresight refused; at order 3 and above, where Dynare 7.2's k-order solver cannot evaluate the model, pydyn computes the stochastic rule and refuses the forecasts as Dynare: `docs/HIGHER_ORDER.md`) |
| Estimation extras: `heteroskedastic_shocks`/`heteroskedastic_filter` (likelihood and multivariate smoother), `endogenous_prior` (with missing data every observation is used, unlike Dynare; [settings](docs/NONLINEAR_FILTERS.md#endogenous-prior) for lags and finite samples), DSGE-VAR (`dsge_var`, `dsge_varlag`, estimated weight) | heteroskedastic shocks and endogenous prior: done, validated (`tests/test_heteroskedastic.py`, `tests/test_endogenous_prior.py`). DSGE-VAR: likelihood and posterior validated in `tests/test_dsge_var.py` and acceptance `dsge-var` (`simul_hybrid` and the two forward-looking `dsgevar_forward_*` files: 3 `match`) |
| Dynare dates (yearly to daily, Dynare's arithmetic): dated shocks and `first/last_simulation_period` in perfect foresight, the `data(file=, first_obs=1992Q3, ...)` command in estimation | done, validated (dates only; `dseries` is partial: names, dates, arithmetic, the common transformations, MAT/csv/m files, see `docs/GAPS.md`) |
| Global sensitivity analysis (`sensitivity`: stability mapping, reduced-form mapping with thresholds, Morris screening, RMSE filtering, identification; [docs/GSA.md](docs/GSA.md)) and the blocks `irf_calibration`, `moment_calibration` (also in the likelihood and the `prior` command) | done, validated on Dynare's test files (Octave mode: files and figures bit-identical) |
| Skewed shocks: `skew` in `shocks` and `estimated_params`, simulations, pruned skewed Kalman filter and smoother (`kalman_algo=5`; [docs/SKEWED_SHOCKS.md](docs/SKEWED_SHOCKS.md)) | done, validated on Dynare's test files (Octave mode: bit-identical but for posterior densities); missing data too, unlike Dynare. `options_.debug=true` stops Dynare's skewed filter (`Gamma_t_t` undefined); pydyn runs |
| Bayesian VARs a la Sims (`bvar_density`, `bvar_forecast`, `bvar_irf`; [docs/BVAR.md](docs/BVAR.md)) | done, validated on Dynare's test files (Octave mode: bit-identical) |
| Balanced growth path package (`bgp.write`, the generated `bgpfun`; [docs/BGP.md](docs/BGP.md)) | done (Octave mode: bit-identical on Dynare's test models) |
| DIME ensemble sampler (`posterior_sampling_method='dime_mcmc'`; [docs/DIME.md](docs/DIME.md)) | done (Octave mode: bit-identical chains) |
| Online particle sampler of Liu and West (`posterior_sampling_method='online'`; read [docs/ONLINE.md](docs/ONLINE.md) before using it) | done (Octave mode: bit-identical at orders 1 and 2; order 3 is close, then diverges with resampling) |
| Semi-structural tools (`dyn_ols`, `sur`, `pooled_ols`, `pooled_fgls`, `olsgibbs`, `surgibbs`, `cherrypick`, `aggregate`, `equation.evaluate`, `plot_contributions`; optional part; [docs/SEMI_STRUCTURAL.md](docs/SEMI_STRUCTURAL.md)) | done, validated on Dynare's test files; 16 bugs of Dynare 7.2 corrected (`replicate_dynare_bugs=True` reproduces them) |
| Reports (`report`, `create_sur_report`): LaTeX/PDF with graphs and tables; optional part; [docs/REPORTING.md](docs/REPORTING.md) | done: the `.tex` files equal Dynare's on its example, its reporting test and option cases; 8 bugs of Dynare 7.2 corrected (`replicate_dynare_bugs=True` reproduces them) |
| Markov-switching SBVARs (`svar_identification`, `markov_switching`, `svar`, `ms_estimation`, `ms_simulation`, `ms_compute_mdd`, `ms_compute_probabilities`, `ms_irf`, `ms_forecast`, `ms_variance_decomposition`) and `sbvar`; optional part; the `ms_*` commands need Dynare's C programs, built with `msbvar/build.sh`; [docs/MS_SBVAR.md](docs/MS_SBVAR.md) | done, validated on Dynare's test files (files and figures bit-identical in both modes) |
| Heterogeneous agents (HANK models: `heterogeneity_dimension`, `heterogeneity_load_steady_state`, `heterogeneity_compute_steady_state`, `heterogeneity_solve`, `heterogeneity_simulate`; sequence-space Jacobians); optional part; [docs/HETEROGENEITY.md](docs/HETEROGENEITY.md) | done, validated on Dynare's test files and four of its six examples (Octave mode: bit-identical) and against the toolbox of Auclert et al. (2021); the default mode takes under a second where Dynare takes 20 to 80; 10 bugs of Dynare 7.2 corrected (`replicate_dynare_bugs=True` reproduces them) |
| Solution when agents observe only the variables in `varobs` (`stoch_simul(partial_information)`, Pearlman, Currie and Levine 1986; [docs/PARTIAL_INFORMATION.md](docs/PARTIAL_INFORMATION.md)) | done, validated on Dynare's test files (Octave mode, bugs reproduced: bit-identical) and on models with a known solution; unlike Dynare, [no measurement error is added](docs/DYNARE_BUGS.md#dynare-bug-pinfo-added-measurement-error) unless you ask |
| `epilogue` block (`pydyn.epilogue`, applied to simulated or smoothed paths on request, as in Dynare) | done, validated |
| Optimal policy (`pydyn.optimal_policy`): Ramsey (`ramsey_model`, old `ramsey_policy`, `planner_objective`, `planner_discount`, `instruments`, `ramsey_constraints` with perfect foresight), its steady state as `dyn_ramsey_static.m` (with or without a steady-state block/file conditional on the instruments), `evaluate_planner_objective` at orders 1 and 2 (Ramsey, discretion, simple rules, perfect foresight) and above 2 (Ramsey: Dynare's `k_order_welfare` and `k_order_mean`), `k_order_welfare` from .mod files, `discretionary_policy`, `osr` with `optim_weights` or a planner objective, with `opt_algo` 1, 3, 4, 7, 8, 9 | done, validated on Dynare's tests/optimal_policy, tests/discretionary_policy and examples/optimal_policy (see below) |

## Validation

`tests/` compares against Dynare 7.2 run under Octave 8.4 (`reference/*.mat`, produced by the
`reference/*.m` scripts):

- First order: `collard_2001_simulated_moments`, `rbc_occbin`, `schorfheide_2000_sim`.
  Decision rules agree to about 1e-13 and 28 IRFs to about 1e-15 (measured; the tests assert 1e-9).
- OccBin, two constraints: `rbc_occbin` (200 periods). Piecewise and linear paths agree to 1e-15
  and the regime history is identical in all 169 shock periods.
- OccBin, one constraint: Dynare's `borrcon` test model, default options and `curb_retrench`.
  Paths agree to 1e-16, regime history identical.
- Order 2 rules against Dynare's default second-order solver, order 3 against `k_order_solver`:
  about 1e-14.
- Simulation at orders 1, 2 and 3 against `simult_` with the same shock draws, pruned and
  unpruned: about 1e-15. IRFs at orders 2 and 3 against the `irf.m` algorithm with saved draws, and
  against Dynare's own `irf.m` run with a fixed seed whose draws are regenerated.
- Parameter loop: six (alp, rho) combinations on the Schorfheide model against
  `set_param_value` + `resol` in Dynare: steady state, rules and IRFs agree.
- Steady-state function: `nk_baseline` with a Python port of `nk_baseline_steadystate.m`
  (`examples/nk_baseline_steadystate.py`), including the parameter it overwrites (`Rbar`) after
  changing `betta`.
- Helper function inside `steady_state_model`: `collard_2001_analytical_steady_state`.
- Numerical steady states agree to Dynare's own solver tolerance (Dynare's steady state for the
  Collard model carries a residual of roughly 1e-6; ours is solved to 1e-14).
- Optimal policy (`tests/test_optimal_policy.py`, `reference/r_policy.sh`): 19 Ramsey cases from
  Dynare's tests and examples (no steady-state file, `steady_state_model` and `_steadystate.m` given
  the instruments, auxiliary variables, histval, linear models, orders 1 and 2): steady state, rules
  and the three welfare values agree to about 1e-12 or better; 5 discretionary-policy tests: rules,
  moments and welfare to about 1e-14; OSR: the loss at Dynare's optimum to 1e-14 on 5 tests and, for
  the welfare-maximising rule at order 2, the same csminwel iterations; Ramsey constraints with
  perfect foresight to Dynare's solver tolerance.

- Forecasts (`tests/test_forecast.py`, `reference/forecast/`): `forecast` after `stoch_simul` (orders 1 to 3,
  `varexo_det`, `histval`, measurement error), `estimation(forecast=N)` from the smoothed end-of-sample state
  (trends, prefilter, diffuse filter, missing data, loglinear, `varexo_det`), the posterior forecast
  distribution (`MeanForecast`, `PointForecast`, `PointForecastME`) and `conditional_forecast`: means and bands
  agree with Dynare to about 1e-14; simulated bands replay Dynare's `randn('state', s)` draws through
  `pydyn.octave_rng`. OccBin forecasts are implemented (`pydyn/occbin_forecast.py`, checked against a stored Octave result in `tests/test_occbin_gaps.py`; no acceptance file covers them).

Run: `PYDYN_REQUIRE_KORDER=1 DYNARE_PREPROCESSOR=/path/to/dynare-preprocessor python -m pytest tests`
(without `PYDYN_REQUIRE_KORDER=1` the order-2 and order-3 tests are skipped when the compiled k-order
library has not been built; the test header says which applies)
(set `PYDYN_EXAMPLES` to Dynare's `examples` folder).

## Two arithmetic modes

pydyn computes on one of two paths. The results are the same up to rounding; they differ in which rounding.

- **Default: the numpy path** (`PYDYN_OCTAVE_EXACT` unset or `0`). Linear algebra by numpy/scipy (OpenBLAS: blocked kernels
  with fused multiply-adds), numpy's vectorised `log`/`exp`, scipy's special functions. Faster; this is what users run.
  In both modes the model's equations (residuals, Jacobians, every evaluation path) and the MATLAB interpreter's elementary
  functions (`exp`, `log`, `sin`, `cos`, `tan`, `atan`, `tanh`, `erf`, `gamma`, ...) are the C library's, as in Octave (numpy's
  own float64 loops differ from them in the last bit for 0.1% to 25% of the arguments), `normcdf`/`normpdf` follow Octave's
  statistics package, and `x.^2`, `x.^3`, `x.^-1` of an array are Octave's products (`tests/test_libm_octave.py`).
  Compiled kernels also change the order of sums and products here where that saves time (Kalman filters and smoothers, simulations at
  orders 2 and 3, stacked perfect foresight systems, cycle reduction, OccBin; the extended path's trees also use numpy's `exp`, `log`
  and power). The methods, tolerances and random draws stay Dynare's; the
  last digits differ from Dynare's, by about 1e-13 in a well-conditioned problem. `PYDYN_REGROUP=0` goes back to the former order of the
  sums. Consequences: an optimiser on a flat or rough objective can stop elsewhere, as it does when its start is moved by the last
  digit, and an MCMC chain that starts from there differs; where two OccBin regime sequences are both valid, the other one can be
  reported (likelihood unchanged). See `docs/PERFORMANCE.md` and, for
  OccBin, `docs/OCCBIN_REGIMES.md`.
- **Octave mode** (`PYDYN_OCTAVE_EXACT=1`, `pydyn.dynare(..., octave_exact=True)`, `pydyn.reflapack.set_exact(True)` or
  `with pydyn.reflapack.octave_exact(): ...`). Octave 8.4's arithmetic, operation for operation: the netlib reference
  BLAS/LAPACK that Octave links (loaded by `pydyn/reflapack.py`; refused if the system library is OpenBLAS/MKL/BLIS/ATLAS),
  Octave's operator dispatch (`mtimes`, `mldivide`'s matrix-type probe, `inv`, `chol`, `schur`, ...; also the `*`, `\` and `/` of
  the MATLAB interpreter), the C library's `log`/`exp`/`lgamma`/`tgamma`, and Dynare's m-code evaluation order (`dyn_first_order_solver.m`, `lyapunov_symm.m`, the
  Kalman filters, newrat, TaRB, ...). It is the testing device for bit-for-bit comparison with Dynare 7.2 under Octave 8.4:
  `tools/accept_pydyn.py` runs in it by default (each result's json records `"octave_exact"`; `--numpy-path` turns it off)
  and the tests marked `octave_exact` switch it on. Without the reference libraries the numpy path is used (with a warning
  when Octave mode was requested). Simulated moments (`disp_moments.m`: mean, variance, skewness, kurtosis, correlations,
  autocorrelations, the variance decomposition's `var`) follow the m-code's order of operations (`mean.m`, `var.m`/`std.m`,
  `y'*y` through `dsyrk`, `.^3`, `.^4`); bit-identical to Octave, in Octave mode, for one stored test series (`tests/test_sim_moments_octave.py`; the series itself is an input there). The HP, one-sided HP
  and band-pass filters, the measurement-error draw and the decomposition's shock inversion are not covered by that check, and nothing is claimed for the
  moments of series simulated at orders >= 3: no test compares them with Octave's (`docs/HIGHER_ORDER.md`, "Rounding").
  MATLAB itself (MKL) would differ from Octave in the same way the default path does.
  Octave's sparse `\` for a rectangular sparse matrix (and for a sparse matrix it flags as singular) is `dmsolve`: CXSparse's `cs_dmperm`
  blocks, SuiteSparseQR (`SuiteSparseQR_min2norm`, default ordering and tolerance) for the over- and under-determined parts, UMFPACK for the
  square one; `[~, r] = qr (S)` of a sparse matrix is SuiteSparseQR's R. `pydyn.reflapack.sparse_dmsolve` / `sparse_qr_r` call the system
  `libspqr`, `libcholmod`, `libcxsparse` through ctypes (bit for bit against Octave 8.4, `tests/test_spqr.py`); `dyn_ramsey_static`'s
  multipliers use them.

Default-path equivalents that are documented here and raise no runtime warning (Jacob, 15 Dec; `docs/METHODS_AUDIT.md`, rows 24, 128, 132).
In Octave mode each of them is Octave's own routine, bit for bit; on the numpy path they are the same algorithm in another implementation:

- **Octave's own solvers** in Octave mode, bit for bit against Octave 8.4 (`tests/test_krylov.py`, `tests/test_sparse_exact.py`): sparse `A\b` including the
  singular case (UMFPACK, then the "matrix singular to machine precision" warning and `dmsolve`'s result), `gmres.m` and `bicgstab.m` (every
  stopping rule, flag and the printout of a one-output call; `pydyn.krylov`, also on the numpy path), `pinv` (economy SVD, Octave's tolerance;
  `reflapack.pinv`) and Dynare's `lin_solve_robust` (`robust_lin_solve`) built on them.
- **Sparse `A\b`** of the Newton steps of the stacked perfect-foresight problem (`stack_solve_algo=0`), of `lin_solve`, and of `solve1` on a
  sparse Jacobian: SuperLU (COLAMD) after UMFPACK-style singleton elimination, where Dynare/Octave use UMFPACK. The solutions agree to
  rounding. Octave mode: the Octave solver port (`reflapack.sparse_mldivide`).
- **Quantile functions** of the statistics package (`norminv`, `gaminv`, `betainv`, `chi2inv`, `wblinv`: prior bounds, HPD intervals,
  quantile tables): scipy's `ppf`, where Octave iterates to the package's tolerances. Octave mode: `pydyn/octave_specfun.py`.

Category 2 (Jacob, 15 Dec), once-per-run notice: the full `lu` preconditioner of `stack_solve_algo=2/3` is SuperLU's (COLAMD) factorisation where Octave's is UMFPACK's (the same factorisation, different pivot/ordering code), and `ilu` with `type='ilutp'` (the default, also for `options_.steady.incomplete_lu`) is scipy's `spilu` (same algorithm family, no exact port). `ilu` with `type='nofill'` is Octave's ILU(0), bit for bit (`iter_solve.ilu0`), and raises no notice; `type='crout'` and `milu` are refused ("not supported, use 'ilutp' or 'nofill'").

Equivalents that do raise a once-per-run notice: the preconditioner factors of `stack_solve_algo=2/3` and `solve_algo=7/8` (`lu` with four outputs and `ilu`: SuperLU / scipy's `spilu`, not UMFPACK / Octave's `__ilu__`; the GMRES and BiCGStab iterations themselves are Octave's, ported statement for statement in `pydyn/krylov.py`), and
the unseeded `randg`/`rande` draws (numpy's gamma/exponential generator, not Octave's stream).

Size of the differences on the default path, against Octave 8.4 (measured on the objective calls Octave's own newrat run makes,
`reference/nr_post_nk.mat`, `nr_post_schorfheide.mat`): one log-posterior evaluation agrees to a relative 3e-16 (median;
post_nk, max 2e-14) and 4e-14 (post_schorfheide; up to 4e-3 at extreme line-search trial points such as a shock standard
deviation of 533, where the filter is ill-conditioned); in Octave mode the compared values were bit-for-bit Octave's (stored Octave results in `reference/`; the count of values was not re-derived). Optimisers
and samplers amplify these differences: finite-difference gradients and Hessians, line searches and accept/reject decisions
turn last-bit differences into different iterates, so an optimiser's end point typically differs from Octave's by 1e-7 to
1e-3 relative (an earlier measurement over acceptance files gave a median of 7e-5; it is not reproducible from a script in the repo and is not claimed now; in the current Octave-mode sweep every compared file agrees within its tolerance class, `docs/ACCEPTANCE.md`), and a Metropolis-Hastings chain follows another path after the first decision that falls the
other way (posterior statistics then agree only to Monte Carlo error). In Octave mode the runs of the traced files
(newrat on post_nk, TaRB, MH_recover, particle filters) follow Octave's call for call in the tests that compare against stored Octave traces (`tests/test_newrat.py`, `tests/test_samplers.py`, `tests/test_mh_files.py`; the earlier count of 1324 newrat calls is not re-derived). Speed: Octave mode costs
about 20-35% per likelihood evaluation (fs2000 1.09 -> 1.38 ms, post_nk 0.98 -> 1.32 ms, post_schorfheide 1.11 -> 1.33 ms;
docs/WRONGS_NOTES.md, round 6) and 10-35% on whole estimation files.

## Working after the model is loaded

The model is loaded once; everything afterwards is ordinary Python, so an external loop needs no
re-run of the preprocessor:

```python
m = pydyn.Model(pydyn.run_preprocessor("model.mod"))
for rho in (0.5, 0.7, 0.9):
    m.set_param("rho", rho)                    # like set_param_value
    sol = pydyn.first_order(m)                 # steady state recomputed, then decision rules
    resp = pydyn.irf(sol, "e", periods=20)     # or a vector of shock values
```

`sol.params` holds the parameters actually used, including any the steady state updated.

### Forecasts

```python
from pydyn import forecast as fc
fc.forecast(model, ["y", "c"], periods=8, conf_sig=0.9)           # after stoch_simul (Mean, HPDinf, HPDsup)
fc.forecast_at(model, est, theta, horizon=8)                      # estimation(forecast=8) at one parameter vector
fc.posterior_forecast(est, params=draws, horizon=8)               # oo_.MeanForecast / PointForecast / PointForecastME
cf = fc.conditional_forecast(model, {"robs": [2.5, 2.5]}, ["er"], parameter_set="calibration", replic=500)
fc.conditional_forecast_plot_data(cf, ["y"]); fc.run_forecasts(model)   # plot data; the statements of the .mod file
```

Dynare's options accumulate across statements (`periods`, `conf_sig`); `run_forecasts` follows them, the functions
take explicit values. Orders 2 and 3 simulate (`forecast_replic`, default 1000); pass `rng=` for reproducible bands.
`forecast_at` adds the observation trend and the prefilter mean to the mean forecast and shifts the bands with it; Dynare 7.2
leaves the bands unshifted ([a believed bug](docs/DYNARE_BUGS.md#dynare-bug-forecast-hpd-bands-trend)). `shift_bands=True`/`False` chooses explicitly.

Recursive and rolling-window estimation run through `pydyn.dynare()`: `estimation(nobs=[76 79], ...)` estimates once per sample end,
`estimation(first_obs=[8 11], nobs=76, ...)` once per window start (`dynare_estimation.m`). Run *k* writes under
`<fname>_<value>/` (`M_.dname`, which keeps the last value), the first run's mode file starts the later ones, `oo_recursive_{value}`
holds each run's `oo_`, and with `forecast` and a vector `nobs` `oo_.RecursiveForecast.{Mean,HPDinf,HPDsup}` (plus
`HPDTotalinf`/`HPDTotalsup` with `mh_replic>0`) has one row per sample end. Vector `nobs` and vector `first_obs` together are an error,
as in Dynare. The figure Dynare draws from the forecasts (`<dname of the last run>/graphs/<fname>_RecursiveForecasts_<k>`) is drawn with `nograph=False` and compared with Dynare's drawing calls under Octave (`tests/test_figures.py`, `fig_rec1`, `fig_rec2`). `.xlsx` data files are read with `pydyn.xlsread`.

### Optimal policy

```python
from pydyn import optimal_policy as op
m = pydyn.Model(pydyn.run_preprocessor("ramsey.mod"))    # ramsey_model(...), planner_objective ...
sol = pydyn.first_order(m)                               # Ramsey steady state (dyn_ramsey_static), rules
w = op.evaluate_planner_objective(m, sol)                # w.unconditional, w.zero_initial_multiplier, ...
dp = op.discretionary_policy(m2)                         # discretionary_policy(instruments=...)
res = op.osr(m3)                                         # osr_params, optim_weights or planner_objective
```

Dynare's conditional welfare starts from the shock in `oo_.exo_simul(1,:)`: after
`stoch_simul(periods=...)` that is the first simulated shock, which pydyn does not draw (pass it as
`u=`). OSR minimises with a port of csminwel; near the optimum its numerical gradients are dominated
by rounding, so pydyn's iterations can stop at a different point of a flat region than Dynare's
(`op.osr_objective` evaluates the loss at given parameters).

### MATLAB code in `.mod` files and steady-state files

`pydyn.matlab` is an interpreter for the subset of MATLAB that `.mod` files use to set up a
calibration. It runs the MATLAB lines of a `.mod` file in order with the Dynare statements, so
control flow around parameter assignments (`if`, `for`, `switch`, ...) behaves as in Dynare.

- A `<model>_steadystate.m` file next to the `.mod` file is used automatically. Where possible it
  is translated to Python once (`pydyn.matlab.translate_steady_state(path)` returns the source)
  and reused, which costs about the same per call as a hand-written Python function.
- `.m` helper functions called from a `steady_state_model` block are found and run the same way.
- A Python `steady_state_fn` or `functions={...}` entry passed to `Model` takes precedence.
- Display, plotting and post-processing lines are skipped with one summarised warning
  (`model.matlab_skipped` lists them); `options_.x = ...` assignments are stored in
  `model.matlab_options`; see "`options_` fields set by MATLAB lines" below for what becomes of them.
- Code that could change the calibration in a way the interpreter cannot follow raises
  `ModelError` naming the line. It is deliberately strict: refusing is preferred to guessing.
- MATLAB text is parsed and evaluated by the interpreter itself and never passed to Python's
  `eval`/`exec`; file access is limited to reading `.m` and `.mat` files next to the `.mod` file.
- Comma-separated lists from cell arrays are expanded in call arguments (`save('f.mat', options_.varobs{:})`,
  `max(c{:, 2})`); `fataltest`, `diff`, `cov`, `setdiff`, `union`, `sample_hp_filter`,
  `sample_autocovariance`, `dynare_resolve`, `compute_Pinf_Pstar`, `mult_elimination`,
  `evaluate_planner_objective`, `simult_` at orders 2 and 3, `k_order_simul`, `fopen`/`fprintf(fid, ...)`/`fclose` (text
  files for writing, same sandbox rule as `save`) and `dseries('x.m')` follow Octave 8.4 (checked with `octave-cli`).

Dynare's own test suite is the end-to-end check of the interpreter: whole files that contain MATLAB code are compared with Dynare run under Octave in the acceptance sweep (`docs/ACCEPTANCE.md`; an earlier count of 212 such files with 180 identical and 31 refused came from `tools/sweep_matlab.py` and is superseded by those verdicts). An independent adversarial review of the interpreter found ways to get a different calibration without an error; each was fixed or refused and has a regression test (`tests/test_review.py`; the review's case count is not kept in the repo). In addition, 2030 small snippets checked against Octave 8.4
(`reference/matlab_octave_cases/`: counted as the `%%`-separated cases of its `*_cases.txt` files; shared with the Julia port JDyn) cover indexing, logical class,
empty arrays, deletion, `sprintf`/`num2str`, `error`/`try` and string functions: every case matches
Octave or is refused (`tests/test_matlab_octave_cases.py`). `try/catch` sees only errors that
MATLAB/Octave itself raises for the input; what the interpreter lacks (a function, a form of its
arguments, a Python exception inside a built-in) is a refusal that `try` cannot catch. Model expressions
(`steady_state_model`, generated code) run without access to Python's builtins.
References are from Octave; MATLAB-only behaviour rests on documentation.

Two consequences for models without any MATLAB code: `model.params` after loading includes the
parameters that a `steady_state_model` block or steady-state file sets when the file has a `steady`
or `stoch_simul` command (as `M_.params` does in Dynare), and `initval`/`endval` expressions that
refer to other variables are evaluated as Dynare does (values set so far, zero if unset, the
computed steady state after `steady`).

### Steady states in Python

During an estimation the steady state is recomputed at every likelihood evaluation, so its speed matters. pydyn handles the forms
Dynare accepts as follows:

| Form | How pydyn runs it |
|---|---|
| `steady_state_model` block with closed-form assignments | compiled once to Python |
| `<model>_steadystate.m` with scalar code, `if`/`for`/`while`, Dynare's `eval` loop over parameter names | translated once to Python |
| `.m` helper functions doing closed-form algebra, or solving with `fzero`/`fsolve` on an `@(x) ...` function, called from `steady_state_model` | translated once to Python |
| a `steady_state_model` block that calls `.m` helpers, or has a multi-output line `[a, b] = f(...)` | evaluated line by line at each call |
| `.m` files that call other solvers (`csolve`, `fminsearch`, `dynare_solve`, ...), read `options_`, use globals or `nargin`, or use array code the translator does not cover | run by pydyn's MATLAB interpreter |

The results are the same in every case; only the speed differs. The last two rows can be many times slower, and when one of
them applies pydyn issues an `InterpretedCodeWarning` once per file, saying why.

For maximum speed, write the steady state in Python and pass it to `pydyn.dynare()` or `pydyn.Model()`. It then takes precedence
over the `.mod` file's own steady state:

```python
import math
import numpy as np
import pydyn

def my_steady_state(model, params, exo):
    """Called as f(model, params, exo); returns ys, or (ys, params) if it also changes parameters."""
    p = dict(zip(model.param_names, params))           # parameters by name
    ys = np.full(len(model.endo_names), np.nan)
    i = {name: k for k, name in enumerate(model.endo_names)}
    ys[i["k"]] = (p["alpha"] * p["beta"]) ** (1 / (1 - p["alpha"]))      # ... one line per variable
    ys[i["c"]] = ys[i["k"]] ** p["alpha"] - p["delta"] * ys[i["k"]]
    return ys

res = pydyn.dynare("model.mod", steady_state_fn=my_steady_state)
```

- **Order of the arrays:** `ys` follows `model.endo_names` and `params` follows `model.param_names`.
- **Auxiliary variables:** a vector for the original variables only is accepted; pydyn fills in the auxiliary variables (leads,
  lags, `LOG_x`) itself.
- **A single slow helper:** to keep a `steady_state_model` block and replace only a slow `.m` helper, pass a Python function under
  the helper's name, `functions={"my_helper": fn}`. It takes and returns plain numbers, and a tuple for several outputs.
- **Failure:** where there is no steady state, return NaN or raise `pydyn.SteadyStateError("why")`. In estimation the
  parameter vector is then rejected (log posterior minus infinity). Any other exception stops the run.
- **Speed tips:** plain Python floats and the `math` module are fastest for scalar code. Avoid rebuilding dictionaries or arrays
  that do not change between calls.

### Long chains and OccBin results (pydyn extensions)

```python
est = pydyn.Estimation(model, data)                       # or pydyn.OccbinEstimation(model, data)
mc = est.sample(replic=20000, progress=True, parallel_workers=2)   # a line per chain every 1,000 draws
print(est.convergence_table(mc))                          # R-hat, effective sample size, inefficiency per parameter
# a chain's process died (memory)? the message says so; go on with the same call and recover=est.stopped_chains (docs/MH_FILES.md)
mc.to_csv("draws.csv")                                    # chain, draw, log_posterior, parameters; mc.to_dataframe()

res = occbin_est.run_filter(theta)                        # piecewise Kalman filter: a PKFResult
print(res.period_table(["zlb"]))                          # per period: log likelihood, binding, quarters at the bound
```

A keyword or `occbin=` key that is no option is an error. Options Dynare has and pydyn does not act on give a warning.

## MATLAB-style results: `pydyn.dynare()`

`pydyn.dynare("model.mod")` runs the statements of a .mod file in file order and fills `M_`, `options_` and `oo_` with Dynare's
field names and shapes (`oo_.dr.ghx` in DR order, `oo_.steady_state` a column in declaration order, `oo_.irfs.y_e` a row,
`oo_.endo_simul` n x T). MATLAB lines of the file see and may change the structs between commands, so Dynare's own self-checks and
lines such as `irf1 = oo_.irfs.y_e;` run unchanged; `set_param_value`, `steady`, `check`, `stoch_simul` (also the functional form
`[info, oo_, options_, M_] = stoch_simul(M_, options_, oo_, var_list)`), `perfect_foresight_setup` and `perfect_foresight_solver`
re-run on the live workspace. Simulated paths use Octave's `randn` stream, so they equal Dynare's run under Octave; `rand`,
`randn`, `randi`, `randperm`, `rng` and `set_dynare_seed` in the file's MATLAB code draw from that same stream (Octave 8.4's
numbers bit for bit, not MATLAB's), in file order as Dynare does. `save file.mat vars` writes a MAT-file in the .mod file's own
folder only (plain file names, no options). A `.mat` file that pydyn did not write is replaced, as in Dynare, with a warning, and the original is
kept next to it as `<name>.mat.orig`. `save_params_and_steady_state` replaces the file it names, as Dynare does (with a warning; never a link, a model source or a program).
`estimation` (mode, Metropolis-Hastings with Dynare's Octave random numbers, posterior statistics, classical smoother), `calib_smoother`, `forecast`, `occbin_setup`/`occbin_solver`, `ramsey_model`/`ramsey_policy`/`evaluate_planner_objective` and `osr` fill the matching `oo_` fields too, including the N-d ones (`oo_.conditional_variance_decomposition`,
`oo_.Smoother.Variance`/`State_uncertainty`, `oo_.FilteredVariablesKStepAhead(Variances)`, and `oo_.shock_decomposition`,
`oo_.initval_decomposition` and the realtime decompositions with `parameter_set=calibration`). A field pydyn does not compute (for example `oo_.dr.fuu` with `k_order_solver`, which Dynare does not store either) is refused when read, never given a wrong value; a statement or option pydyn does not
support stops the run with an error that names it. `pydyn.Model` is unchanged.
Dynare's command-line macro options go after the file name, as on Dynare's command line: `pydyn.dynare("sw.mod", "-DParallel=false")`
(`-D<name>[=<value>]`), `-I<path>` (a folder searched by `@#include`) and the preprocessor's `nostrict`, `stochastic`, `exclude_eqs=...`,
`include_eqs=...`; other command-line options are refused (most are keyword arguments:
`nograph=`, `nosave=`).
Figures: with `nograph` unset, `pydyn.dynare()` writes IRF, forecast, conditional forecast, shock/initial-condition decomposition, prior,
mode-check, classical-smoother, posterior-distribution, posterior-IRF, Brooks-Gelman, OccBin and `rplot` figures under `<fname>/graphs/`
with Dynare's names (eps/pdf via matplotlib, imported lazily with the Agg backend; `graph_format`, `nograph` and `nodisplay` are honoured;
a file pydyn did not write is never overwritten; before `system('pdflatex ...')` runs, pydyn also writes the `<name>-eps-converted-to.pdf` of each eps figure the binder includes, since pdflatex runs with `-no-shell-escape` and cannot make them, `docs/LATEX.md`). Validated against Dynare's own plotting calls (arrays, titles, layout, names), not images.
Graphics calls in the .mod file's own MATLAB code (`figure`, `subplot`, `plot`, `bar`, `hist`, `area`, `stairs`, `fill`, `scatter`, `title`,
`legend`, `hold`, `axis`, `xlim`, `set`/`get`, `plot` of a `dseries` as Dynare's `@dseries/plot.m` ...) are *recorded* with Octave 8.4's semantics
(line-spec decoding, `hold`, colour order, legend rules; handles are Octave's) and draw nothing while the file runs; matplotlib is imported only when
a figure is asked for: `print -depsc name`, `print('-dpng', 'name')`, `saveas(h, 'name.pdf')` (png, jpeg, svg, pdf, eps, epsc, ps, psc) write an image,
and `ws.figures()` returns `{handle: matplotlib Figure}`. Images are written only inside the .mod file's folder (subfolders allowed) and never over a
file pydyn did not write; `savefig`/`hgsave`/`export_fig` are refused; without matplotlib `print`/`saveas` are refused with a message saying so.
`xlim`/`ylim`/`axis` with an output and `get` answer where the value follows from the record (set limits, `axis tight`, the data), and are refused
where Octave's value comes from its toolkit's auto-scaling. What pydyn cannot render faithfully (`contour`, `surf`, `errorbar`, unknown properties,
`latex` text ...) still runs, but `print`/`saveas`/`figures()` of a figure that contains it are refused with the reason (`docs/GRAPHICS_NOTES.md`).
Also: `mode_compute=1` (the optim package's `fmincon` as Octave runs it: `sqp`/`qp` with the active-set solver, or `lm_feasible`), `2` (Dynare's `simulated_annealing`), `3` (Octave's `fminunc`), `7` (Octave's `fminsearch`), `8` (Dynare's
simplex), `9` (CMA-ES, drawing from the Octave-compatible normal stream exactly as Dynare's `cmaes.m`), `10` (Dynare's `simpsa`, drawing the
Octave uniform stream in Octave's order) and `101` (`solvopt`/`apprgrdn`), and `osr` with `opt_algo` 1, 3, 7, 8 and 9 (ports, see
`docs/OPTIMISERS_NOTES.md`); the estimation option `analytic_derivation` (order 1: analytic score of the likelihood by the multivariate, univariate and
correlated-measurement-error derivative Kalman filters, prior derivatives, and Dynare's use of it by `mode_compute` 1, 3, 4, 5 and 101, with the
OPG and the full Hessian; `docs/ANALYTIC_DERIVATION_NOTES.md`); `bayesian_irf`, `moments_varendo`, `discretionary_policy`, `oo_.convergence`,
`mode_check` data, `save_params_and_steady_state` (byte-identical file) and `initial_estimation_checks`. Dynare's Metropolis files (`<fname>/metropolis/*_mh*_blck*.mat`, `*_mh_history_*.mat`, `metropolis.log`, `*_posterior_draws*.mat`), `load_mh_file` and `mh_recover` (`docs/MH_FILES.md`). `load_results_after_load_mh` is implemented. Refused: `mode_compute` 11-13 and 102, calls to `trace_plot`.

`optim=('UseParallel', true)` (pydyn extension of the optimiser options: Dynare 7.2 hands `optim` to `optimoptions`, where MATLAB's Parallel Computing Toolbox evaluates the finite-difference gradient of `fmincon` in parallel). pydyn honours it for `fmincon` and `fminunc` in the posterior-mode search of `estimation` (`mode_compute` 1 and 3) and in `osr` (`opt_algo` 1 and 3): the objective values of one finite-difference gradient (the central or forward differences of `fmincon`'s `__dfdp__` or of `fminunc`'s `__fdjac__`) are computed in forked worker processes and the gradient is formed from them with the arithmetic and in the order of the serial run, so **the results (iterates, mode, Hessian, log density, everything downstream) are bit for bit those of `UseParallel=false`**; only the speed changes. For comparison, Dynare itself behaves differently on its two platforms. Under Octave (pydyn's reference), neither the optim package's `fmincon` nor Octave's `fminunc` knows the option: `optimset` warns `unrecognized option: UseParallel` and the run is serial, for every model. Under MATLAB the gradient is evaluated in parallel with no check by Dynare; each worker keeps its own persistent variables (for example the previous solution a discretionary-policy solve starts from), so for such models MATLAB's parallel results can differ from its serial ones and depend on which worker gets which point. pydyn runs in parallel only where the numbers are those of the serial run, and elsewhere falls back to serial (Octave's behaviour) with a warning. The workers are forks of the run, so the model and the objective are never pickled; the number of processes is `pydyn.dynare(..., parallel_workers=N)` (default: the available cores; one means serial). With `analytic_derivation` there is no finite-difference gradient to distribute. Where an objective carries state from one evaluation to the next (discretionary policy and Ramsey models, `lyapunov=fixed_point`, `osr` with a `planner_objective`, steady-state code, external functions or prior-restriction files whose state pydyn cannot see), or no worker process can be started (or one dies), the evaluations run serially with a warning (`pydyn._parallel.ParallelFallbackWarning`, once per run); the numbers are the same. The value must be `true`/`false` or `1`/`0` (anything else is an error, as in `optimoptions`). Every other optimiser (`mode_compute` 2, 4, 5, 7-10, 101, `opt_algo` 2, 4-9), and the other commands that forward `optim` (`prior optimize`, the block optimiser of the tailored random-block sampler, `pac.estimate.nls`, which runs `fmincon`/`fminunc` through SciPy) refuse `UseParallel=true` with a message naming the command, rather than ignoring it; `false` is accepted everywhere. `method_of_moments` is not implemented. See `tests/test_use_parallel.py`.

How far the optimiser ports are validated: each algorithm is ported and checked step for step against Octave/Dynare on the tests `tests/test_optimisers.py`, `tests/test_newrat.py`, `tests/test_newrat_hessian.py`, `tests/test_analytic_derivation.py` (`docs/WRONGS_NOTES.md`, round 6, supersedes `docs/OPTIMISERS_VERIFICATION.md`). Whole files in the acceptance sweep (Octave mode): in `optimizers/`, 14 files `match` and `fs2000_6` is a Dynare failure (timeout of the Octave reference run; `mode_compute=6` is ported and checked bit for bit against Octave on short variants, `tests/test_mc6.py`); `fs2000_102` is `match` on 3 rows only because its `estimation` call is guarded by `if ~isoctave()` and is not run (so it is no evidence for 102, which is refused). Across the whole sweep no file is `wrong` or `partial` (`docs/ACCEPTANCE.md`).
Validation: `tests/test_results.py` against `reference/oo/*.mat` (Dynare 7.2 under Octave 8.4).

### Dynare bugs pydyn corrects

The list is in [docs/DYNARE_BUGS.md](docs/DYNARE_BUGS.md); the most important entries are [above](#where-pydyn-differs-from-dynare-72).

### Two traps pydyn copies, with a warning

* `extended_path(order>0, lmmcp)` ignores `lmmcp`: the stochastic extended path reads `options_.ep.solve_algo` only. To impose the `mcp` conditions write
  `options_.ep.solve_algo = 10;` before the command (`lmmcp` alone works at order 0).
* `occbin.irf` returns nothing unless `'pos'` is among `options_.occbin.irf.shocksigns`: `irf.m` tests for `'pos'` before it stores any response. For negative shocks
  write `options_.occbin.irf.shocksigns = {'pos','neg'};` and use the fields that end in `_neg`.

### Printing and helper functions in MATLAB lines

While `pydyn.dynare()` runs a file, `disp`, `fprintf`, `printf`, `fdisp`, `dprintf`, `skipline` and `warning` print, in file order,
as Octave 8.4 prints them (`format short` and `format long`; `warning` goes to the error stream and obeys `warning off/on`).
`disp` handles real matrices, logicals, text and cell arrays of text; other values, `display` and other formats are refused.
A statement of the .mod file (or of a helper function it calls) without a semicolon shows its value as Octave does, for real
numbers, logicals and one-row text; other values, and a non-integer range such as `x = 0:0.5:2`, give one warning per run that
they are not shown.

Nothing is printed by `pydyn.Model()`, nor by steady-state files and the functions that the solvers call; one warning says so
when such a file has a display call or a statement without a semicolon.

`options_.jacobian_flag = false` is honoured as in Dynare: every `dynare_solve` algorithm then takes forward differences with
steps `max(|x|, options_.gstep(1))*eps^(1/3)` (`solve_algo` 13 and 14, and 7 and 8, are errors, as in Dynare). The bytecode
solvers (`solve_algo` 5 to 8 with `bytecode`), perfect foresight's own Newton and `model(linear)` steady states do not read it,
as in Dynare. The extended path with `ep.solve_algo = 9` refuses it (Dynare's numerical Jacobian is not ported there).

#### `options_` fields set by MATLAB lines

Under `pydyn.dynare()`, a line that gives a field of `options_` (nested ones too) another value has one of these effects:

- pydyn acts on the field: nothing is said.
- Dynare 7.2 acts on it, pydyn does not, and it can change results or saved files: the run stops with a `ResultsError`.
- It only affects printing, figures, speed or memory, or Dynare itself never reads it: one warning, and the line is ignored.
- Neither Dynare nor pydyn knows the field (a typo, or your own storage): one warning; the value can be read back.

The classes, with a reason each, are `pydyn.options.UNREAD_OPTIONS`; the fields of Dynare 7.2 (its `options_` after a run and
what its MATLAB sources read) are in `pydyn/data/dynare_option_fields.json`. A field not in `UNREAD_OPTIONS` is one pydyn reads
for at least one command. Assigning a saved copy back (`options_ = saved;`) does not count for the fields that Dynare commands
wrote in between. `pydyn.Model()` runs no commands: it only warns.

With `ramsey_model` and `options_.solve_algo` 7 or 8, pydyn solves the steady state while Octave stops with an `ilu` error
(Dynare computes that Jacobian by finite differences, a full matrix).

Callable after a run: `get_irf`, `irf`, `get_mean`, `get_param_by_name`, `set_param_value`, `get_shock_stderr_by_name`,
`set_shock_stderr_value`, `get_shock_skew_by_name`, `set_shock_skew_value`, `trace_plot`, `mh_autocorrelation_function`, `sortrows`, `iszero`,
`chi2cdf`, the `csn_*` functions and `rand_multivariate_csn`, `get_smooth`, `get_update`; `nanmean`, `nansum`, `nanmax`, `nanmin`,
`demean`, `ndim`, `isint`, `skewness`, `kurtosis`. Each behaves as the function Dynare calls under Octave. So `nanmean` of a row
vector returns the vector unchanged, as dseries' `nanmean.m` does. Not available: `get_posterior_irf`,
`get_posterior_covariance`, `get_posterior_timeseries`.

## Dynare's shipped examples

`tests/test_examples.py` loads Dynare 7.2's example `.mod` files unedited and compares with Dynare's
own results (stored in `reference/examples`). Fifteen match (decision rules, second order where the
example asks for it, the perfect-foresight path, and the welfare of the two Ramsey examples);
`rbc_irf_matching` loads and solves but has no reference; the expectation-errors example matches
too. This sweep uses the class `Model`, which does not solve the six heterogeneous-agent examples (`pydyn.dynare` runs them, `docs/HETEROGENEITY.md`) and the PAC model. `nk_baseline`
and `collard_2001_analytical_steady_state` use their MATLAB steady-state code directly.

## Compiled kernels (optional, automatic)

Filters, smoothers, simulations, stacked systems, OccBin and the OBC filters have C versions in `pydyn/_ckernels/`. They are
built on first use with the system C compiler into `~/.cache/pydyn` (`$PYDYN_CACHE`), or ahead of time by
`tools/build_ckernels.sh`. Without a C compiler, or with a numpy that does not ship OpenBLAS (macOS Accelerate builds, conda
MKL), pydyn runs the Python code. `PYDYN_CKERNEL=0` forces the Python code, `PYDYN_CKERNEL=1` makes a missing kernel an error.
Some kernels change the order of sums and products in the default mode, so results can differ from the Python code in the last
digits; `PYDYN_REGROUP=0` gives the former order, under which they agree **bit for bit** (`tests/test_ckernels.py`). See "Two
arithmetic modes" above and `docs/PERFORMANCE.md`.

## The bytecode option

`model(bytecode)` and `model(block, bytecode)` (also `model_options(bytecode)`) run Dynare's own bytecode MEX file, not a pydyn
solver. `korder/build.sh` compiles Dynare's `mex/sources/bytecode` (Interpreter, Evaluate, Mem_Mngr, BasicSymbolTable, `bytecode.cc`)
unchanged into `libpydyn_korder.so`, with only its entry point renamed, against `korder/bytecode_stub/mex.h` and the in-memory MEX API
of `korder/mex_capi.cc`, and links SuiteSparse's UMFPACK (`libumfpack`, `umfpack.h`) as Dynare's Octave build does; without
`umfpack.h` the library is built without it and pydyn refuses the bytecode option. pydyn has the preprocessor write the model's
`<name>/model/bytecode/` files in a scratch folder and calls the MEX file as Dynare's MATLAB code does:

| Dynare's call | pydyn |
|---|---|
| `perfect_foresight_solver_core.m`: `bytecode('dynamic'[, 'block_decomposed'], ...)` (`stack_solve_algo` 1 and 6: `sim1_lbj.m`, or `solve_block_decomposed_problem.m` with `block`, ported as `pydyn/lbj.py` and `pydyn/block_decomposed.py`, calling the MEX file's `evaluate`), then `compute_maxerror.m`'s `bytecode('dynamic', 'evaluate', ...)` | `stack_solve_algo` 0, 4, 5 run in the MEX file (block Newton / Markowitz elimination / UMFPACK); 7 stops with the MEX file's message (`Can't use option stack_solve_algo=7`), as in Dynare |
| `evaluate_steady_state.m`'s bytecode branch | `solve_algo` 5 and 6 in the MEX file; 1, 2, 4, 9, 12, 13, 14 through `dynare_solve` (pydyn's port) on the MEX file's residual and Jacobian, per block with `block` |
| `evaluate_static_model.m`, `dyn_ramsey_static.m`, the residual check after a steady-state file | the MEX file's `evaluate` |
| `stochastic_solvers.m`, order 1 | the Jacobian from `bytecode('dynamic', 'evaluate')`; at higher orders Dynare ignores the option and so does pydyn |
| `print_bytecode_static_model`, `print_bytecode_dynamic_model` | the MEX file's own listing |

`markowitz`, `minimal_solving_periods` (`perfect_foresight_solver`), `markowitz` (`steady`, `check`, `options_.markowitz`) and
`steady_markowitz` are passed to the MEX file. `dynatol.f` defaults to Dynare's 1e-5 for every perfect-foresight model (since 8 Dec;
pydyn's earlier default was a stricter 1e-9: set `tolf` for more accurate paths).

Checked against Dynare 7.2 under Octave 8.4 (fixtures in `tests/data`, `tests/test_lbj_block.py`, `tests/test_bytecode.py`; paths equal
bit for bit in Octave mode, `PYDYN_OCTAVE_EXACT=1`):

- `stack_solve_algo` 1 and 6 with and without `block`, with and without `bytecode` (rbc, ls2003, rbc_det5), controlled paths with 1;
  `stack_solve_algo` 0 and 4 with non-bytecode `block` (ls2003).
- `solve_algo` 1, 2, 4, 9, 12, 13, 14 with `bytecode`, with and without `block` (rbc_det5 from a far initval).
- `markowitz` and `minimal_solving_periods` on ls2003 (bytecode, block 0 and 1): no tested value changes Octave's path, pydyn reproduces
  it. `markowitz` of the static solver (`steady(solve_algo=5, markowitz=50)`) does change it (1.2e-13), and pydyn follows (it had
  dropped the option before). `steady_markowitz` on an rbc_det5 endval: no change in Octave, pydyn equal.

Not equal to Octave bit for bit: models whose initial steady state differs from Octave's at about 1e-12 (the lola models in the block
tests), because the block iterates then diverge from the first evaluation; complex numbers inside a block (in the stacked solver each
complex element is NaN, as the MEX file's `cmplxToReal` makes it; NaN stands for the complex value in the operations that follow, which
can differ where one of them would give a real number, as `abs` or a product with 0 does; elsewhere Octave goes through them and
pydyn's interpreter does not); the CHOLMOD
path of Octave's sparse `\` for hermitian matrices, and the choice between banded and full storage near the density threshold
(`reflapack.sparse_type`). Non-bytecode `block` with `stack_solve_algo` 2, 3 and 7 runs the block problem as Dynare does (2 and 3 through `lin_solve.m`
with the scipy notice below; 8 to 10 are refused as without `block`). `oo_.deterministic_simulation.block` (per-block status) is
written as Dynare writes it: `success`, `error`, an empty `iterations` and the count in `iter`; not with the bytecode option except
`stack_solve_algo` 1 and 6.

Refused, with an error that names the reason (pydyn never substitutes its own solver for the bytecode option): `stack_solve_algo=2, 3`
and `solve_algo=7, 8` (the MEX file calls MATLAB's `ilu`, `gmres`, `bicgstab`), `solve_algo` values pydyn's `dynare_solve` does not
have (0, 3, 10, 11), external functions in the model (the MEX file would call MATLAB), a library built without the bytecode MEX file.
Dynare's own errors are reproduced: `linear_approximation`, `endogenous_terminal_period`, controlled paths with `block`, and
`stack_solve_algo` 8 to 10 with bytecode. Models with `varexo_det` stop in the MEX file as in Dynare (`exogenous deterministic not
supported`). Dynare itself does not route `model_diagnostics` (print-only here), `discretionary_policy` residual checks or the `simul`
of backward models (`model_inversion.m` sets `options_.bytecode = false`) through the MEX file, so there is nothing to route. Ctrl-C is
not seen while the MEX file runs (`OCTAVE_QUIT` is empty).

## `stack_solve_algo` of the perfect-foresight solver

`perfect_foresight_solver_core.m` is ported value by value (no value is any longer replaced by Newton plus LU with a warning):

| `stack_solve_algo` | pydyn without `bytecode` | with `bytecode` |
|---|---|---|
| 0 | `sim1.m` / `sim1_linear.m`: Newton on the stacked Jacobian, sparse LU (`A\b` of Octave bit for bit in Octave mode) | the MEX file |
| 1, 6 | `sim1_lbj.m`, or the block problem with `block` | as before |
| 2, 3 | `sim1.m` with `lin_solve.m`: the ports of Octave's `gmres.m` (2) / `bicgstab.m` (3) (`pydyn.krylov`), Dynare's preconditioners (`simul.preconditioner`: `first_iter_lu`, `block_diagonal_lu`, `incomplete_lu`), `simul.iter_tol` (`get_iter_tol`), `simul.iter_maxit`, `simul.gmres_restart`, `simul.iter_solver_error_flag`. A warning is given once per run: the factors of the preconditioners (4-output `lu`, `ilu`) are SuperLU's / scipy's `spilu`, not UMFPACK's / Octave's, so the solution agrees with Dynare's to `iter_tol`, not bit for bit | refused (the MEX file calls MATLAB's `ilu`, `gmres`, `bicgstab` through `mexCallMATLAB`; pydyn's in-memory MEX API implements `svd` only, and a callback bridge would need a rebuilt `libpydyn_korder.so`) |
| 7 | `solve_stacked_problem.m` and `solve_stacked_linear_problem.m` on pydyn's `dynare_solve` (`solve_algo` 0, 1, 2, 3, 4, 9, 12, 13, 14; 10 is `lmmcp`), with Dynare's errors for unsupported combinations; controlled paths and `linear` / `linear_approximation` | stops in the MEX file as in Dynare |
| 8, 9, 10 | refused: external ParU / PARDISO libraries; the Newton steps are those of `stack_solve_algo=0`, so rerun with 0 | Dynare's error (`bytecode is not compatible`) |
| 4, 5 | `Invalid value of stack_solve_algo option!` (as Dynare without bytecode or `block`) | the MEX file |

`linear_approximation` needs 0 or 7, `endogenous_terminal_period` needs 0, controlled paths need 0, 1, 2, 3, 6, 7, 8, 9 or 10, as in
`perfect_foresight_solver_core.m`; `check_jacobian_singularity` follows `sim1.m` (compatible with 0, 2, 3, 8, 9, 10 only). The default
`dynatol.f` is Dynare's 1e-5 for every value (since 8 Dec). Evidence: `docs/reports/2026-12-08-stack-solve-algo.md`.

## The C++ k-order library

`korder/build.sh /path/to/dynare-7.2` compiles Dynare's `mex/sources/libkorder` unchanged into
`korder/libpydyn_korder.so`. Two small files make that possible:

- `korder/stub/mex.h`: a stand-in for the MATLAB header (the library only touches it in code
  paths we never call);
- `korder/korder_capi.cc`: replaces the MEX gateway. Dynare's gateway calls back into MATLAB for
  the model derivatives; this one receives them precomputed from Python.

Two more make it faster without a change to its sources: `korder/small_alloc.cc` serves its many arrays of a few integers from lists
instead of `malloc` (same bits), and `korder/blas_switch.c` puts its BLAS and LAPACK calls behind a table: Octave mode uses the
reference library linked in, the default mode scipy's OpenBLAS (last digits; `PYDYN_REGROUP=0` switches it off). A library built
before these files goes on working as it did.

The same library also holds the three kernels of Dynare's default second-order solver
(`dyn_second_order_solver.m`), used by `pydyn/second_order.py`: `gensylv` (the library's
`GeneralSylvester`, called as `mex/sources/gensylv/gensylv.cc` does), `sparse_hessian_times_B_kronecker_C`
(Dynare's `mex/sources/kronecker/sparse_hessian_times_B_kronecker_C.cc`, compiled into the library as it
is, which needs five more stubs in `korder/stub/mex.h`) and `A_times_B_kronecker_C` (the Fortran mex
re-written in C++ with the same loops and the same `DGEMM` calls), plus small wrappers of the BLAS/LAPACK
calls behind Octave's `*` and `\` (so that the rest of the m-file gives the same bits). `build.sh` links the
system `-lblas -llapack` as before; for bit-for-bit agreement with Octave these must be the libraries Octave
uses (Debian/Ubuntu: the reference BLAS/LAPACK alternatives). A library built before this change lacks the
new functions: rebuild it with `korder/build.sh` (`pydyn.second_order` says so).

`pydyn.k_order(model, order=k)` returns `ghx`, `ghu`, `ghxx`, `ghxu`, `ghuu`, `ghs2` (and the
third-order arrays) laid out as in `oo_.dr`, and the folded tensors `g_0 ... g_k` (`pruning_g_*` with pruning). Order k needs
the derivatives of order k in the JSON: the preprocessor writes them up to the highest order the `.mod` file asks for
(`stoch_simul(order=k)`, `estimation(order=k)`, `extended_path(hybrid=k)`, ...).

The library also holds Dynare's Fortran simulation code (`mex/sources/libkordersim`) and five of its Fortran MEX files,
compiled unchanged except for their entry point (`k_order_simul`, `k_order_mean`, `folded_to_unfolded_dr`,
`local_state_space_iteration_k`, `local_state_space_iteration_3`; `korder/mex_capi.cc` implements the part of the MEX API they
use, `pydyn.korder.mex_call` calls them as MATLAB would), and the welfare classes of `k_order_welfare`
(`korder/objective_precomputed.cc` hands them the planner objective's derivatives). `build.sh` needs `gfortran` for them.

## Use

```python
import pydyn
jd = pydyn.run_preprocessor("model.mod")      # needs DYNARE_PREPROCESSOR or the binary on PATH
m = pydyn.Model(jd)
sol = pydyn.first_order(m)
sol.ghx, sol.ghu                               # same layout as oo_.dr.ghx / oo_.dr.ghu
sol.irf(shock_vector, periods=40)

ob = pydyn.Occbin(m)                           # model with an occbin_constraints block
res = ob.simulate(ob.surprise_shocks(), periods=200)
res.piecewise, res.linear, res.regime_history
ob.irf([-0.05], periods=40)                    # piecewise IRF, relative to a no-shock baseline

dr2 = pydyn.k_order(m, order=2)                # needs korder/libpydyn_korder.so
path = pydyn.simulate(dr2, shocks, pruning=True)
girf = pydyn.irf(dr2, impulse, m.Sigma_e, periods=40, pruning=True, replic=50, drop=100)
```

### Order-2 algorithm

Dynare 7.2 solves order 2 in two ways: with `k_order_solver` (set in the `.mod` file, or by the preprocessor at
order 3) the C++ k-order library; by default `dyn_first_order_solver.m` (QZ, or cycle/logarithmic reduction) and
`dyn_second_order_solver.m`, which also stores `oo_.dr.fuu`. pydyn offers both: `pydyn.dynare(..., order2_solver='korder' | 'dynare')`
chooses for the `.mod` files that do not set `k_order_solver` (default `pydyn.second_order.DEFAULT_ORDER2_SOLVER`); a file
that sets it keeps the library, and `dr=cycle_reduction` / `dr=logarithmic_reduction` at order 2 always take the
Dynare path (the library cannot start from a reduction-based first-order solution). In Python:
`pydyn.second_order.second_order(model)` (the Dynare path; by matrix products from 12 states on, unless `order2_solver='dynare'` is given), `pydyn.k_order(model, order=2)` (the library), and
`pydyn.second_order.order2_rules(model, solver=None)` which picks by `model.order2_solver`. Measurements and the
reasons for the default: `docs/SECOND_ORDER_NOTES.md`.

## Options from the .mod file

A MATLAB line `options_.posterior_sampler_options.<sampler>.<field> = ...;` counts as in Dynare: each estimation command takes the fields of its sampler, and
`posterior_sampler_options=(...)` overrides them. A field that has no effect gives a warning, and one that pydyn cannot honour stops the run. This holds under
`pydyn.dynare()`; the plain `Model` / `Estimation` interface warns that it does not act on these lines.

Loading a model does not run its commands; the Python functions do the work and take their
defaults from the `.mod` file where that is meaningful: `order`, `pruning`, `qz_criterium` and
`loglinear` (`k_order`, `first_order`, `simulate`, `irf`), `steady(tolf, nocheck)`, the `stoch_simul` options
used by `moments`, the `simul_*` options of OccBin, the estimation and smoother options listed in
their modules, and `periods`, `tolf`, `maxit` for perfect foresight. Options a function does not
act on are reported once in an `UnsupportedOptionWarning`; a few that would change the problem
(for example OccBin constraints in linear estimation) raise an error instead.
`docs/GAPS.md` lists what is still missing (the earlier option-by-option audit is in git history); `docs/ACCEPTANCE.md` reports how Dynare's own test suite fares.

## Performance

- The first-order solver is a port of Dynare's reduced algorithm (static variables removed by QR, QZ
  on the dynamic block). `PYDYN_FIRST_ORDER=full` selects the original full-size solver.
  `stoch_simul(dr=cycle_reduction)` / `dr=logarithmic_reduction` replace the QZ step by `pydyn/reduction.py` (as `dyn_first_order_solver.m`
  does: no eigenvalues, no Blanchard-Kahn check); at order 2 the second-order step then runs on Dynare's MATLAB path (`pydyn/second_order.py`). Without them the default path is untouched.
- Generated model functions run on Python floats and fall back to numpy where plain floats would
  raise or turn complex, so results are numpy's in every case (`PYDYN_CODEGEN=numpy` disables this).
- A `steady_state_model` block is compiled once per model (`PYDYN_SS_COMPILE=0` disables this).
- Compiled model functions are cached in `~/.cache/pydyn` (or `$PYDYN_CACHE_DIR`), keyed by a hash
  of the preprocessor output; `PYDYN_CACHE=0` or `Model(..., cache=False)` turns the cache off. The
  cache is never read from the model's own folder.

Time for one `set_param` + steady state + first-order solve (CPU, one thread): about 0.3 ms for a
15-variable model and 0.8-1.1 ms at 28-40 variables.

## Known limits

- Struct arrays (2-D) work in `.mod` MATLAB code (indexing, cs-lists, `struct` with cells, `arrayfun`, `M_.aux_vars`); `model_inversion` handles models with leads; `oo_.dr.g_0..g_k`, `folded_to_unfolded_dr` and `local_state_space_iteration_k` exist (rf7b). Stacked perfect-foresight solves eliminate row singletons first, as UMFPACK does.

- MATLAB inside `.mod` files: complex numbers, N-d cell and char arrays, classes other than
  Dynare's `dseries` and `dates`, random-number functions other than `rand`/`randn`/`randi`/`randperm` (and any random numbers in
  steady-state files or helpers the solvers call), and file-system functions other than `load` and the
  sandboxed `save`, `fopen`/`fprintf`/`fclose` (writing), `delete`, `copyfile` are not supported; see the section above. N-d numeric and logical arrays follow
  MATLAB/Octave (indexing, growth, deletion, `end`, reductions along dimensions, `permute`, `reshape`,
  `cat`, `repmat`, implicit expansion); functions that handle matrices only refuse them.
- Not handled: dates in `initval_file`/`histval_file`/`learnt_in`/controlled paths, `varexo_det` in perfect foresight.
- LaTeX output (`pydyn.dynare()`): the files of `write_latex_*` (from the Dynare preprocessor itself), the tables of the `TeX`
  option, `collect_latex_files`, `write_latex_prior_table`, the eps-loaders of the graphics pydyn draws, and
  `system('pdflatex ...')` on a file pydyn wrote (`-no-shell-escape`); every other `system()` call is refused.  `docs/LATEX.md`.
- Optimal policy: `osr` runs `opt_algo` 1, 3, 4, 7, 8, 9, `osr_params_bounds` and `analytic_derivation` (`tests/test_optimal_policy.py`; acceptance `optimal_policy/OSR`: all 12 files `match`); `opt_algo=101` is refused. Estimation under
  `discretionary_policy` uses the rules of `discretionary_policy_1` (as `compute_decision_rules.m`);
  `identification` then resets `analytic_derivation_mode` to -1 as Dynare does.
- Linear estimation and the smoother refuse models with `occbin_constraints`; use
  `pydyn.OccbinEstimation` and `pydyn.occbin_filter.occbin_smoother`. Not implemented for OccBin: the diffuse filter.
  Dynare's OccBin particle filter and `occbin.posterior_importance_sampling`: `docs/OCCBIN_PPF.md`, with a comparison with pydyn's own. (For models with a bound solved with `obc_method='news'` pydyn has its own particle and ensemble Kalman
  filters: `docs/OBC_PARTICLE.md`, `docs/OBC_ENKF.md`.) (OccBin forecasts are implemented: see "Validation".)
- `shocks(surprise, overwrite)`: the preprocessor's JSON does not record `overwrite` for surprise
  blocks, so pydyn reads it from the macro-expanded source; where it cannot be read there, several surprise blocks are
  merged (with a warning).
- OccBin regime matrices are evaluated at the exogenous steady state; Dynare uses zero. The two
  differ only for models with a non-zero exogenous steady state ([bug `occbin-zero-exogenous`](docs/DYNARE_BUGS.md#dynare-bug-occbin-zero-exogenous)).
- The k-order library keeps process-wide state. Calls are serialised with a lock, and a call in a
  forked child process after the parent used the library raises an error: use the `spawn` start
  method for multiprocessing.
- The 7.2 preprocessor writes invalid JSON for some statements. The loader repairs `matched_irfs`
  `estimated_params_bounds` and `model_comparison`; files using `colormap=` still fail to load.
  `model_comparison` runs as `model_comparison.m` does and stores `oo_.Model_Comparison`.
  `shock_paths` blocks with `exogenize`/`endogenize` run as the controlled-paths block; the
  expression form (`values self.x(-1) + 0.01`, `prev.x`, `learnt_in(...)`) runs through
  `perfect_foresight_with_expectation_errors_setup` by calling the `shock_paths_N.m` functions
  the preprocessor writes (the JSON for that form is lossy).
- `solve_algo=2` runs Dynare's `dynare_solve` with `solve1` on the Dulmage-Mendelsohn blocks of the static model; the `block`
  option alone (without `bytecode`) is not distinguished from it (pydyn solves the same blocks in Python), so a `block` model's
  intermediate iterations are not Dynare's. Models with `bytecode` run Dynare's bytecode MEX file instead (next section).
- Complex standard deviations at the mode are stored as complex numbers in `oo_`; the acceptance comparer compares real and
  imaginary parts (absolute tolerance 1e-10, which swallows imaginary parts below it).
- `prior optimize` uses newrat with a numerical Hessian, so its end point is not bit-identical to Dynare's.
- Dynare 7.2 crashes in `prior irfs(distribution)` with auxiliary variables and in `mh_initialize_from_previous_mcmc` after a
  multi-chain run; pydyn runs both (`replicate_dynare_bugs` raises the Dynare error for the first).
- Dynare's unseeded `randg`/`rande` (gamma, beta, inverse gamma, Weibull prior draws) cannot be repeated: tests replay a recording
  made under Octave (`docs/REPLAY.md`, `PYDYN_REPLAY_FILE`; a test-only switch, never the default).

## Independent review

`tests/test_review.py` holds regression tests for the bugs an independent review found, with
Dynare's results as expected values: comparisons used as numbers, chained comparisons, derivatives
of `max`/`min`, the order in which `shocks` blocks apply variances and correlations, models with
no leads or no lags, numerical steady states with auxiliary variables, `initval` entries that
refer to each other, linear models at second order, and name clashes with temporary terms.

## Licence

GPL-3.0-or-later (see `LICENSE`). Parts are ported from Dynare; `NOTICE.md` lists which files and
their upstream terms. This project is not affiliated with the Dynare Team.

## Added in pass rf4

- `prior_function` / `posterior_function` (`execute_prior_posterior_function.m`), system priors
  (`<fname>_prior_restrictions.m`), `mh_optimal_bandwidth`, `kernel_density_estimate`.
- `pruned_SS.pruned_state_space_system` (orders 1 to 3; `compute_derivs` refused) and the mex
  `local_state_space_iteration_2` / `_3` as interpreter builtins.
- Posterior IRFs (generalised, `irf.m` draw order) and `moments_varendo` (variance, correlation) at
  order 2 after particle estimation; `selected_variables_only` with the posterior smoother;
  `identification` with `parameter_set=posterior_mode/mean/median`.
- `particle/first_spec_MCMC` (order-2 particle MCMC with `bayesian_irf`, `consider_all_endogenous`): acceptance verdict
  `match` (848 rows) in the 2026-12-08 sweep, including `PosteriorIRF` for all endogenous variables.

## Added in pass rf5

- `prior` command (`table`, `moments`, `simulate`, `optimize`, `plot`, `moments(distribution)`, `irfs(distribution)`),
  `prior_sampler` (draws files and `prior/definition.mat`), `compute_moments_varendo('prior', ...)` filling
  `oo_.PriorTheoreticalMoments`, and `mh_initialize_from_previous_mcmc`.
- `lyapunov_fp` (fixed point with Dynare's persistent warm start, shared by the estimation, smoother and planner objective).
- `solve_algo=2`; `homotopy_setup(from_initval_to_endval)` (read from the `savemacro=` source of the same preprocessor run).
- Complex standard deviations in `oo_`.
- Test notes: `pydyn.replay` (`randg`, `rande` with Dynare's call shape; `replay.using(file)` or `PYDYN_REPLAY_FILE`) replays an Octave
  recording made by `tools/replay_octave/`; it errors on exhaustion or mismatch and is off by default.  While a recording is active
  every prior draw (prior_function, slice sampler, SMC particles, identification, `prior_posterior_statistics('prior')`) goes
  through it; the acceptance references of the tests that draw from gamma/beta/inverse gamma/Weibull priors were regenerated with
  recording (`tools/accept_ref_overrides.json`).  See `docs/REPLAY.md`.

## Added in pass rf6

- OccBin smoothers: `calib_smoother` and `estimation(...)` of models with `occbin_constraints` run `occbin.DSGE_smoother` (linear and
  piecewise Kalman smoothers, conditional smoother) or the inversion filter (`occbin_setup(smoother_inversion_filter)`), filling
  `oo_.occbin.smoother`, `oo_.occbin.linear_smoother` and `oo_.Smoother.occbin`; regime histories are struct arrays.  Refused with a message:
  `filter_step_ahead` beyond 1, `filtered_vars` with the inversion filter, `filter_covariance`, `observation_trends`, `heteroskedastic_filter`, `loglinear` and the diffuse filter.
- `shocks(surprise, overwrite)`: the `overwrite` flag is read from the macro-expanded source (the 7.2 JSON drops it).
- `rand('seed', x)`, `randn('seed', x)` and the other `'seed'` forms select Octave's old RANLIB generators, bit for bit; `'state'` and `'twister'` go back.
- MATLAB v7.3 (HDF5) files are read without h5py (`pydyn.mat73`; contiguous numeric datasets only).
- `identification` with unit roots (diffuse filter), `bayestopt_` in full, `save` with `-append`, `load_results_after_load_mh`, and
  `oo_.pfwee.controlled_paths_by_period` as a periods x periods struct array.

## Added in the higher-order pass

- Every perturbation order (`docs/HIGHER_ORDER.md`: the audit of Dynare 7.2's order >= 3 features, what pydyn does for each,
  the Dynare bugs met): derivatives of any order, `stoch_simul` (rules, `dr.pruning`, simulations, GIRFs, simulated moments,
  `simul_replic`), forecasts, `evaluate_planner_objective` and `k_order_welfare` above order 2, `extended_path(hybrid > 2)`,
  particle filters and estimation at order 3 and above, posterior GIRFs / `moments_varendo` at the estimation's order.
- Dynare's Fortran MEX files `k_order_simul`, `k_order_mean`, `folded_to_unfolded_dr`, `local_state_space_iteration_k` and
  `local_state_space_iteration_3` run compiled from Dynare's sources (the earlier Python ports stay as fallbacks).
- Fixed along the way (all orders): `evaluate_planner_objective` now writes its options (`ramsey.periods`, `ramsey.drop`) into
  `options_` and reads `M_.endo_histval` as it stands; the particle checks evaluate the likelihood once (a second evaluation
  drew a second `nonlinear_filter_initialization=2` simulation); `options_.ramsey_policy` is set as the preprocessor sets it.
- The online (Liu-West) sampler (`particle/dsge_base_Liu_West`) was added later (docs/ONLINE.md).
