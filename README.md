# pydyn

Python front end for Dynare models with no MATLAB/Octave at run time. It runs the Dynare
preprocessor (C++) on a `.mod` file, reads the JSON it writes, and does the numerical work in Python.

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
| Estimation at first order: Kalman likelihood (stationary, diffuse, missing data, univariate), Dynare's priors, posterior mode, Laplace approximation, random-walk Metropolis-Hastings (proposals outside `estimated_params` bounds rejected, as Dynare's code does despite its manual) | done, validated |
| Posterior samplers beyond RWMH (`pydyn.samplers`): slice (univariate, rotated, multimodal), TaRB (block optimiser: `mode_compute` 1-10 and 101, as `posterior_sampler_options`), independent MH, RWMH/independent MH with Student proposals, SMC (`hssmc`, `dsmh`), `posterior_sampler_options`; through `pydyn.dynare` SMC runs without a mode search and gives posterior statistics from the particles; DSGE-VAR `bayesian_irf`; `filter_decomposition`; `shock_decomposition_backward`; `perfect_foresight_problem`; `var_expectation` `evaluate` | done, validated: replay of Dynare's chains from its seeds (exact for slice, independent MH, Student RWMH; SMC 3e-10 from Dynare's initial particles; TaRB block by block, whole-chain statistics inconclusive) |
| Estimation at order 2 and above (`NonlinearEstimation`): Dynare's nonlinear filters `sis`, `apf`, `cpf`, `gf`, `nlkf` and `gmf` (unscented/cubature/Monte Carlo), with pruning (`sis`, `apf`) and the resampling options; the wrong likelihoods of Dynare 7.2's `gf`, `gmf`, `nlkf`, `cpf` and `apf` are corrected and missing observations (NaN) are accepted, which Dynare refuses: see `docs/NONLINEAR_FILTERS.md` (which filter to use, accuracy, mixed frequencies); common random numbers per evaluation; `mode_compute=8` (Dynare's simplex, ported); RWMH through the existing sampler | done, validated (corrected filters: equal to the exact Kalman likelihood on linear models, against an independent particle filter at order 2; with `replicate_dynare_bugs`: Dynare's likelihood to 1e-9 to 1e-11 given identical draws, via a bit-exact port of Octave's random number generator; simplex path identical); `nonlinear_filter_initialization=2` (5000-period simulation from the run's Octave stream, pruned or not) validated against Dynare to 1e-10; `gmf` likelihoods validated against Dynare to 1e-9; order 3 through Dynare's `local_state_space_iteration_3` (pruned or not: sis, apf, gf, nlkf validated bit for bit in Octave mode) and above 3 through `local_state_space_iteration_k` (Dynare 7.2's call is broken there: see `docs/HIGHER_ORDER.md`); the online (Liu-West) sampler is not ported; the likelihood at the initial values is evaluated by the checks as Dynare does, so the global random stream continues behind its `nonlinear_filter_initialization=2` draws |
| Stochastic extended path (`extended_path`; `use_first_order_solution` supported): dense and sparse (`algo=1`) tree, Tensor-Gaussian-Quadrature / Unscented / Stroud-Cubature-3 / Stroud-Cubature-5 rules, `hybrid=2` correction and `hybrid > 2` (`g_0` of the k-order rule of that order), `extended_path_mc` (order 0) | done, validated against Dynare 7.2 (oo_, M_; `ep/burnside`, `ep/hybrid/rs`) |
| `smoother_redux` (reduced-state-space smoother: static variables rebuilt from the state, no covariances for lagged static variables) | done, validated; refused with `filter_decomposition`, diffuse periods and OccBin |
| The `prior` command (state-space fields of `oo_.dr`, `oo_.prior`, `options_.varlist`) | oo_ and M_ validated; the sub-commands' displays and files are reported as not produced |
| Posterior analysis (`pydyn.posterior`, `pydyn.posterior_plots`): posterior statistics and HPD intervals, modified harmonic mean, model comparison, convergence diagnostics (inefficiency factors, Geweke, Brooks-Gelman, Raftery-Lewis), jscale tuning, jumping covariances, posterior IRFs, mode_check, prior and posterior densities; csminwel ported (default optimiser when the .mod file gives no `mode_compute`); newrat (`mode_compute=5`, Dynare's default) ported with `Hessian=0`, `1` and `2`; `mode_compute` may be a user function (interpreted m-file in the .mod folder or a Python callable), `InitialInverseHessian` may be a matrix expression; the slice sampler without `slice_initialize_with_mode` runs no optimiser and takes `posterior_mode` from the chain, as Dynare | done, validated (sampler reproduces Dynare's chains exactly given Dynare's random numbers) |
| Posterior (and prior) distributions of endogenous statistics (`pydyn.posterior_moments`, `Estimation.posterior_moments` / `.posterior_smoother`): `moments_varendo` (covariances, correlations, autocorrelations, variance decompositions incl. conditional and measurement-error variants), smoothed/updated/filtered variables, shocks and measurement errors, `filter_step_ahead` | done, validated with Dynare's own sub-draws (1e-12 to 1e-15) |
| Method of moments (`method_of_moments`): GMM at orders 1-3, SMM, matching of impulse responses (frequentist and Bayesian), weighting matrices, optimiser lists, analytic standard errors and Jacobian, figures and TeX tables; guide and worked example in `docs/METHOD_OF_MOMENTS.md`, `examples/irf_matching/` | done, validated on Dynare's 24 test files: bit for bit in Octave mode except for traced rounding (`tests/test_mom.py`) |
| OccBin likelihood (piecewise Kalman filter, inversion filter), OccBin smoother and shock decomposition, estimation (`OccbinEstimation`: mode, Laplace, MH) | done, validated on Dynare's OccBin filter tests |
| External functions in the model block (Python callables or `.m` files via the interpreter; Dynare's numerical derivatives when none are supplied) | done, validated on Dynare's tests/external_function |
| `varexo_det` in stochastic models (decision-rule terms at orders 1-2, `simult_varexo_det` simulation) | forecast numbers and the oo_ fields of the rule terms (`dr.ghud`, `dr.ghxud`, `dr.ghudud`, `dr.ghuud`, also with `exo_det_length = 0`) validated (`tests/test_varexo_det.py`; acceptance `forecast/*varexo_det*`: 5 `match`) (perfect foresight refused; at order 3 and above, where Dynare 7.2's k-order solver cannot evaluate the model, pydyn computes the stochastic rule and refuses the forecasts as Dynare: `docs/HIGHER_ORDER.md`) |
| Estimation extras: `heteroskedastic_shocks`/`heteroskedastic_filter` (likelihood and multivariate smoother), `endogenous_prior`, DSGE-VAR (`dsge_var`, `dsge_varlag`, estimated weight) | heteroskedastic shocks and endogenous prior: done, validated (`tests/test_heteroskedastic.py`, `tests/test_endogenous_prior.py`). DSGE-VAR: likelihood and posterior validated in `tests/test_dsge_var.py` and acceptance `dsge-var` (`simul_hybrid` and the two forward-looking `dsgevar_forward_*` files: 3 `match`) |
| Dynare dates (yearly to daily, Dynare's arithmetic): dated shocks and `first/last_simulation_period` in perfect foresight, the `data(file=, first_obs=1992Q3, ...)` command in estimation | done, validated (dates only; `dseries` is partial: names, dates, arithmetic, MAT files, see `docs/GAPS.md`) |
| Global sensitivity analysis (`sensitivity`: stability mapping, reduced-form mapping with thresholds, Morris screening, RMSE filtering, identification; [docs/GSA.md](docs/GSA.md)) and the blocks `irf_calibration`, `moment_calibration` (also in the likelihood and the `prior` command) | done, validated on Dynare's test files (Octave mode: files and figures bit-identical) |
| Skewed shocks: `skew` in `shocks` and `estimated_params`, simulations, pruned skewed Kalman filter and smoother (`kalman_algo=5`; [docs/SKEWED_SHOCKS.md](docs/SKEWED_SHOCKS.md)) | done, validated on Dynare's test files (Octave mode: bit-identical but for posterior densities); missing data too, unlike Dynare. `options_.debug=true` stops Dynare's skewed filter (`Gamma_t_t` undefined); pydyn runs |
| Bayesian VARs a la Sims (`bvar_density`, `bvar_forecast`, `bvar_irf`; [docs/BVAR.md](docs/BVAR.md)) | done, validated on Dynare's test files (Octave mode: bit-identical) |
| Balanced growth path package (`bgp.write`, the generated `bgpfun`; [docs/BGP.md](docs/BGP.md)) | done (Octave mode: bit-identical on Dynare's test models) |
| DIME ensemble sampler (`posterior_sampling_method='dime_mcmc'`; [docs/DIME.md](docs/DIME.md)) | done (Octave mode: bit-identical chains) |
| Online particle sampler of Liu and West (`posterior_sampling_method='online'`; read [docs/ONLINE.md](docs/ONLINE.md) before using it) | done (Octave mode: bit-identical at orders 1 and 2; order 3 is close, then diverges with resampling) |
| Semi-structural tools (`dyn_ols`, `sur`, `pooled_ols`, `pooled_fgls`, `olsgibbs`, `surgibbs`, `cherrypick`, `aggregate`, `equation.evaluate`, `plot_contributions`; optional part; [docs/SEMI_STRUCTURAL.md](docs/SEMI_STRUCTURAL.md)) | done, validated on Dynare's test files; 16 bugs of Dynare 7.2 corrected (`replicate_dynare_bugs=True` reproduces them) |
| Reports (`report`, `create_sur_report`): LaTeX/PDF with graphs and tables; optional part; [docs/REPORTING.md](docs/REPORTING.md) | done: the `.tex` files equal Dynare's on its example, its reporting test and option cases; 8 doubtful behaviours of Dynare kept, with corrected versions |
| Markov-switching SBVARs (`svar_identification`, `markov_switching`, `svar`, `ms_estimation`, `ms_simulation`, `ms_compute_mdd`, `ms_compute_probabilities`, `ms_irf`, `ms_forecast`, `ms_variance_decomposition`) and `sbvar`; optional part; the `ms_*` commands need Dynare's C programs, built with `msbvar/build.sh`; [docs/MS_SBVAR.md](docs/MS_SBVAR.md) | done, validated on Dynare's test files (files and figures bit-identical in both modes) |
| Heterogeneous agents (HANK models: `heterogeneity_dimension`, `heterogeneity_load_steady_state`, `heterogeneity_compute_steady_state`, `heterogeneity_solve`, `heterogeneity_simulate`; sequence-space Jacobians); optional part; [docs/HETEROGENEITY.md](docs/HETEROGENEITY.md) | done, validated on Dynare's test files and four of its six examples (Octave mode: bit-identical) and against the toolbox of Auclert et al. (2021); the default mode takes under a second where Dynare takes 20 to 80; 10 doubtful behaviours of Dynare kept, with corrected versions |
| Solution when agents observe only the variables in `varobs` (`stoch_simul(partial_information)`, Pearlman, Currie and Levine 1986; [docs/PARTIAL_INFORMATION.md](docs/PARTIAL_INFORMATION.md)) | done, validated on Dynare's test files (Octave mode, bugs reproduced: bit-identical) and on models with a known solution; unlike Dynare, [no measurement error is added](#dynare-bug-pinfo-added-measurement-error) unless you ask |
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
    resp = pydyn.irf(sol, shock, periods=20)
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
leaves the bands unshifted ([a believed bug](#dynare-bug-forecast-hpd-bands-trend)). `shift_bands=True`/`False` chooses explicitly.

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
- **Speed tips:** plain Python floats and the `math` module are fastest for scalar code. Avoid rebuilding dictionaries or arrays
  that do not change between calls.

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

Where Dynare 7.2 has a known bug, pydyn gives the corrected result by default; `pydyn.dynare(..., replicate_dynare_bugs=True)`
(or the function-level argument named in the subsection, e.g. `pydyn.smoother.smooth(..., replicate_dynare_bugs=True)`) reproduces
Dynare's output instead. The acceptance runner uses the flag. Each bug has a subsection below with a stable anchor
(`#dynare-bug-<id>`); the module `pydyn/dynare_bugs.py` holds the registry.

**The warning.** Whenever a run reaches one of these bugs (the buggy and the corrected paths differ for the input at hand, not merely
because the function was called), pydyn emits a `pydyn.DynareBugWarning` (a `UserWarning`) that names the bug, links to its subsection,
and says which behaviour the run uses (the corrected default, or Dynare's with `replicate_dynare_bugs=True`) and how to get the other.
It is emitted at most once per bug per `pydyn.dynare()` run (or per top-level call of a function such as `pydyn.smoother.smooth`). To silence
it:

```python
import warnings, pydyn
warnings.filterwarnings("ignore", category=pydyn.DynareBugWarning)
```

<a id="dynare-bug-smoother-multivariate-diffuse"></a>
#### Multivariate diffuse smoother (`smoother-multivariate-diffuse`)

`kalman_algo=3`, when a period in the diffuse phase has no observation or a zero `F_inf`: Dynare drops terms of the backward recursion
(it leaves `aK` at zero for an unobserved period, takes `Lstar = 0` and `atilde = 0` for a skipped period, has `- Lstar' * r0` and `T'` twice in
the `N_2` recursion), so its output breaks the transition equation and differs from its own univariate smoother. pydyn uses the textbook
recursion (equal to Dynare's `kalman_algo=4`). Reproduce Dynare with `replicate_dynare_bugs=True` (or `pydyn.smoother.smooth(..., replicate_dynare_bugs=True)`).

<a id="dynare-bug-smoother-univariate-uncertainty"></a>
#### Univariate diffuse smoother, state uncertainty (`smoother-univariate-uncertainty`)

With `smoothed_state_uncertainty`, in the diffuse phase of the univariate smoother (`kalman_algo=2`/`4`), an observation with `F_inf = 0` and
`F_star > 0` updates `N_0` but Dynare keeps `N_1` fixed, so the smoothed variance of the diffuse-phase states is wrong. pydyn updates
`N_1 = N_1 L`; `replicate_dynare_bugs=True` keeps Dynare's value. **To be confirmed:** Dynare's source
(`missing_DiffuseKalmanSmootherH3_Z.m`) comments this step as "propagate N_0 and keep N_1 and N_2 fixed", i.e. it is deliberate there;
pydyn's update keeps `N_1` consistent with the `r_0` recursion of the same step. Whether Dynare's choice is a bug or a valid
reading of Koopman–Durbin (2000) has not yet been checked against the paper.

<a id="dynare-bug-filter-initial-state"></a>
#### `filter_initial_state` (`filter-initial-state`)

Dynare centres the smoothed period-0 state on `T a` instead of the prescribed `a` (later periods unaffected); the same holds in the diffuse
phase, where Dynare applies `T` once more to the prescribed state. pydyn centres on `a`; `replicate_dynare_bugs=True` reproduces Dynare.

<a id="dynare-bug-forecast-hpd-bands-trend"></a>
#### Forecast bands without the trend (`forecast-hpd-bands-trend`)

After estimation, `forecasts.run(..., 'smoother', ...)` adds the `observation_trends` trend (moved to the forecast periods) and, with
`prefilter`, the data mean to `oo_.forecast.Mean` of the observed variables, but not to `HPDinf`/`HPDsup` (or their `_ME` versions), so
the bands sit around the untrended forecast and need not contain the mean. pydyn shifts the bands by the same amount; with
`replicate_dynare_bugs=True` (in `pydyn.dynare` or `pydyn.forecast.forecast_at`) it leaves them where Dynare does. The warning fires only
when a trend or prefilter mean is added. JDyn found the same and treats it the same way (3 Dec).

<a id="dynare-bug-backward-initial-guess-redraw"></a>
#### Redrawing a guess that cannot be evaluated (`backward-initial-guess-redraw`)

With `solve_randomize_initial_guess` (on by default), when the residuals or the Jacobian at the starting guess are NaN, Inf or complex,
`dynare_solve.m` redraws part of the guess at random. Both its comments (lines 53 and 82) say the entries "with default initial guess
values" (0) are redrawn, and the all-zero branch redraws everything; the code takes `idx = find(x)`, the non-zero entries (NaN included).
It therefore throws away the user's starting values and keeps the zeros, which usually cause the failure (`log(0)`, division by 0);
almost certainly `find(x)` written for `find(~x)`. pydyn redraws the zero entries and any non-finite ones (a NaN entry could not be
repaired otherwise), or every entry when there are neither; `replicate_dynare_bugs=True` reproduces `find(x)`. This reaches every
`dynare_solve` call: steady states, backward models, block and perfect-foresight solves, the Ramsey steady state. The warning fires only
when the two rules pick different entries. Found by JDyn (3 Dec), same id.

<a id="dynare-bug-slice-init-state-missing-ys0"></a>
#### Slice sampler with estimated initial states: `ys0` missing in one call (`slice-init-state-missing-ys0`)

With `estimate_initial_states_endogenous_prior`, `slice_sampler.m` calls `set_init_state(theta0, ys0, ...)` after every trial point, except
in the branch that sets the left end of the interval after more than 30 evaluations (`set_init_state(theta0, varargin{3:end})`): the
arguments are shifted by one, so Octave stops with an error. pydyn passes `ys0` there; `replicate_dynare_bugs=True` stops as Dynare does.
Found in the port of the option (8 Dec; not reached by `estimation/slice/fs2000_estimate_initial_states`).

<a id="dynare-bug-slice-prior-draws-rejection-theta"></a>
#### Slice sampler, `use_prior_draws` with `fast_likelihood_evaluation_for_rejection` (`slice-prior-draws-rejection-theta`)

`slice_sampler.m` (line 146, the `use_prior_draws` loop) evaluates `rejection_objective_function(objective_function, theta, Z1-rejection_penalty, ...)`
with the current point `theta`, where the branch without the fast rejection evaluates the prior draw `candidate`; the draw is then kept
(`best_candidate = candidate`) on the strength of the current point's posterior. pydyn evaluates the candidate; `replicate_dynare_bugs=True`
evaluates the current point as Dynare does. Found in the port of the estimated initial states (16 Dec; JDyn, same id). With estimated initial
states `use_prior_draws` is refused (Dynare never finishes there), so this applies to models without them.

<a id="dynare-bug-draw-init-state-loglinear-rw-center"></a>
#### `draw_init_state_from_smoother` under `loglinear` (`draw-init-state-loglinear-rw-center`)

After an accepted draw, `draw_init_state_from_smoother.m` (line 314) sets the random-walk centre `alphahat0 = store_endo_initial_state.values -
dr.ys` with no `loglinear` branch, while lines 216-220 (and `update_parameters_filter_initial_state`) treat `alphahat0` as a log deviation
under `loglinear`: the next proposals are centred on `exp(level deviation)` times the steady state. pydyn uses `log(values) - log(dr.ys)`;
`replicate_dynare_bugs=True` uses Dynare's level deviation. Found in the port of the option (16 Dec; JDyn, same id).

<a id="dynare-bug-mode-hessian-init-states"></a>
#### Hessian at the mode with estimated initial states (`mode-hessian-init-states`)

`dynare_estimation_1.m` (line 288) reshapes the numerical Hessian at the mode with `nx = nvx+nvn+ncx+ncn+nsx+np` (line 153), which does not count
the estimated initial states (`estim_params_.nendoinit`): with `estimate_initial_states_endogenous_prior` every `mode_compute > 0` with a Hessian
stops with "reshape: can't reshape 1xN^2 array to nx x nx array". pydyn computes the Hessian over all the estimated parameters, initial states
included; `replicate_dynare_bugs=True` stops with Dynare's message. Found in the port of the option (16 Dec; JDyn, same id).

<a id="dynare-bug-initval-file-nobs-caller"></a>
#### `initval_file(nobs=...)` (`initval-file-nobs-caller`, noted only)

The driver calls `histvalf_initvalf('INITVALF', M_, options_initvalf)`; the branches of `histvalf_initvalf.m` that use `nobs` assert that the caller is `'INITVAL'`, so Dynare
stops with "assert (strcmp (caller, 'INITVAL')) failed" whatever the file holds. pydyn reads `nobs` observations from `first_obs` (or up to `last_obs`), in both modes.

<a id="dynare-bug-occbin-inversion-smoother-ml"></a>
#### Smoother of OccBin's inversion filter with parameters without a prior (`occbin-inversion-smoother-ml`, noted only)

With `smoother_inversion_filter` and an `estimated_params` block without priors, `calib_smoother` stops with "prior_bounds: unknown distribution shape (index 1, type 0)":
`evaluate_smoother.m` (line 106) passes `prior_bounds(bayestopt_, options_.prior_trunc)` whether or not there are priors. pydyn runs the smoother in both modes.
<a id="dynare-bug-k-order-zero-exogenous"></a>
#### k-order solver: derivatives at zero exogenous variables (`k-order-zero-exogenous`)

The MEX files `k_order_perturbation` and `k_order_welfare` (order 3 and above, `k_order_solver`) take the derivatives of the dynamic model at zero exogenous
variables, `dyn_first_order_solver.m` and `dyn_second_order_solver.m` at their steady state. With `y = x*exp(a)*k(-1)^alpha` and `x` at 1.2 the order-2 rules of the
two solvers differ, and Dynare's order-3 rules have a zero response to `k(-1)`. pydyn takes the steady state: its rules are those Dynare gives for the same model
written with `1.2 + xx`, `xx` a shock of mean 0 (`tests/data/review/solution/b_zx1`, `b_zx2`). `replicate_dynare_bugs=True` takes zero. The warning fires only
where the derivatives depend on the exogenous values.

<a id="dynare-bug-forecast-exo-det-order2-rows"></a>
#### `forecast` with `varexo_det` at order 2 (`forecast-exo-det-order2-rows`)

`simult_varexo_det.m` selects the variables of the list (`y_ = y_(ivar,:)`) at order 1 only; at order 2 it returns all of them, and `forecasts.run` reads the rows
1, 2, ... as the variables of the list. `forecast c k;` stores the paths of the first two declared variables in `oo_.forecast.Mean.c` and `.k`; the bands are right.
pydyn stores the right paths; `replicate_dynare_bugs=True` reproduces Dynare's.

<a id="dynare-bug-simulated-moments-me-columns"></a>
#### Simulated variance decomposition with measurement error (`simulated-moments-me-columns`)

`disp_moments.m` tests `if ~all(M_.H==0)`; `M_.H` is a matrix, so the test holds only if every observed variable has a measurement error. With a measurement error on
some of them `oo_.variance_decomposition_ME` is missing (and its random numbers are not drawn). `disp_th_moments.m` tests `diag(M_.H)`. pydyn computes it;
`replicate_dynare_bugs=True` leaves it out.

<a id="dynare-bug-loglinear-korder-aux-nan"></a>
#### `loglinear` with `k_order_solver` (`loglinear-korder-aux-nan`)

`k_order_pert.m` divides the rows of `ghx` and `ghu` by the steady state of every variable, the auxiliary variables of exogenous leads and lags included, which stay in
levels (`stoch_simul.m`, `dr1.m`): NaN or Inf in the rules and all moments where that steady state is zero. pydyn leaves these variables in levels, as the default solver
does; `replicate_dynare_bugs=True` reproduces Dynare's rules.

<a id="dynare-bug-loglinear-flag-not-cleared"></a>
#### `stoch_simul` after `stoch_simul(loglinear)` (`loglinear-flag-not-cleared`)

`stoch_simul.m` restores its options at the end from a copy that keeps `options_.logged_steady_state = 1`, and `steady.m` does not reset the flag, although both put
levels in `oo_.steady_state`. The next `stoch_simul` "undoes" the logs of levels: `oo_.steady_state` becomes `exp(28.3)` for a capital stock of 28.3, which is also the
starting point of the next steady state. pydyn clears the flag; `replicate_dynare_bugs=True` reproduces Dynare.

The undoing itself takes `exp` of every variable, although the auxiliary variables of exogenous leads and lags are never logged: after two `loglinear` commands the one
of a lagged `z` with steady state 1 is 2.718. pydyn takes `exp` of the logged variables only; `replicate_dynare_bugs=True` reproduces Dynare.

<a id="dynare-bug-stale-sigma-e-diagonal"></a>
#### Conditional variance decomposition after a change of `M_.Sigma_e` (`stale-sigma-e-diagonal`)

`conditional_variance_decomposition.m` goes by `M_.sigma_e_is_diagonal`, which only `shocks` blocks and `estimation` set. After `M_.Sigma_e(1,2) = ...;` the covariance is
ignored. pydyn looks at the matrix; `replicate_dynare_bugs=True` goes by the flag.

<a id="dynare-bug-planner-welfare-filtered"></a>
#### Planner objective after a filtered `stoch_simul` (`planner-welfare-filtered`)

`evaluate_planner_objective.m` computes the unconditional welfare from the variances `disp_th_moments` returns, which are those of the filtered variables if
`hp_filter` or `bandpass_filter` was given to an earlier `stoch_simul` (for a nonlinear model at order 2 it stops: "Theoretical filtered moments not implemented above 1st
order"). pydyn uses the unfiltered variances; `replicate_dynare_bugs=True` reproduces Dynare.

<a id="dynare-bug-logarithmic-reduction-unchecked"></a>
#### `dr=logarithmic_reduction` without a solution (`logarithmic-reduction-unchecked`)

`dyn_first_order_solver.m` calls the `logarithmic_reduction` MEX file without its residual check. Where the iteration stops at a matrix that does not solve the matrix
equation (a singular matrix of current coefficients is enough, although the model has a solution), Dynare returns wrong decision rules without an error. pydyn checks the
residual and stops (info 413); use the default solver. `replicate_dynare_bugs=True` returns what Dynare returns.

<a id="dynare-bug-observation-trends-not-reset"></a>
#### Two `observation_trends` blocks (`observation-trends-not-reset`)

The driver line for a block empties `options_.trend_coeff`, not `options_.trend_coeffs` (a typo in `ComputingTasks.cc`), so a second block adds to the first: a variable
that only the earlier block lists keeps its trend. In pydyn the last block counts; `replicate_dynare_bugs=True` adds the blocks up as Dynare does.

<a id="dynare-bug-raftery-lewis-last-file"></a>
#### Raftery-Lewis diagnostic of a chain in several files (`raftery-lewis-last-file`)

`mcmc_diagnostics.m` passes to `raftery_lewis` the draws it loaded last: with a chain in several files (`options_.MaxNumberOfBytes`), those of the last file only. pydyn
uses the whole chain; `replicate_dynare_bugs=True` reproduces Dynare.

<a id="dynare-bug-cvd-unsorted-periods"></a>
#### Conditional variance decomposition with unsorted periods (`cvd-unsorted-periods`)

`conditional_variance_decomposition.m` waits for the periods in the order given, so from the first one that is not larger than the one before it nothing is filled:
`[8,1,4]` gives period 8 and NaN for 1 and 4, `[4,4,8]` gives 4 once. With a measurement error the unfilled entries are 0 for the shocks and 1 for the error. The
posterior and prior moments use the same function. pydyn computes every period, in the order asked; `replicate_dynare_bugs=True` reproduces Dynare.

<a id="dynare-bug-homotopy-mode-persists"></a>
#### A plain `steady` after `steady(homotopy_mode=...)` (`homotopy-mode-persists`)

`steady` never resets `options_.homotopy_mode`, so every later `steady;` walks the homotopy again and overwrites a parameter or exogenous value set in between with the
final value of `homotopy_setup`. In pydyn a plain `steady;` uses the present values; `replicate_dynare_bugs=True` repeats the homotopy as Dynare does.

<a id="dynare-bug-change-type-parameter-value"></a>
#### A parameter's value given before `change_type` (`change-type-parameter-value`)

In `parameters r t q; t=0.4; change_type(var) t;` the driver writes `M_.params(k) = 0.4` with `k` the number of `t` among its new type, here the second endogenous
variable: the second parameter is overwritten, silently. pydyn only defines the workspace variable `t`; `replicate_dynare_bugs=True` overwrites the parameter too.
No warning where the parameter is set again before anything reads it.
Where the variable's new number exceeds the number of parameters, Dynare lengthens `M_.params`; pydyn does not.

<a id="dynare-bug-ivf-shock-mapping-names"></a>
#### Smoothed shocks of OccBin's inversion filter with a permuted mapping (`ivf-shock-mapping-names`)

The filtered shocks are in the order of `IVF_shock_observable_mapping`; `IVF_posterior.m` stores them in declaration order, so with `[3 2]` shocks 2 and 3 appear under
each other's names in `oo_.SmoothedShocks`. pydyn gives each shock its own series; `replicate_dynare_bugs=True` reproduces Dynare.

<a id="dynare-bug-pinfo-added-measurement-error"></a>
#### The added measurement error under partial information (`pinfo-added-measurement-error`)

When a model declares no measurement error, Dynare adds one of variance 1e-6 to every variable, whatever the size of the shocks. With shocks of 0.1% the responses
of a model solved by hand are 20 to 40% off; in Dynare's own test `Partial_steady_state_model` the output gap is 11% off. pydyn adds **none** and says so once
per run. Observed variables that carry no information of their own (copies, combinations, constants, what is already known) are left out of the inversion.

To add one, give its **variance** (default 0): `partial_information_measurement_error` is pydyn's own option, a scalar or one number for each name of `varobs`,
added to the observed variables that declare no measurement error.

```
options_.partial_information_measurement_error = 1e-6;            // in the .mod file, a line before stoch_simul
```
```python
res.stoch_simul(["pi"], partial_information=True, partial_information_measurement_error=1e-6)
```

Like any field of `options_` it keeps its value for later commands. `replicate_dynare_bugs=True` adds Dynare's 1e-6 to every variable where the model has no measurement
error; a value you set is used in both modes.

<a id="dynare-bug-pinfo-singular-block"></a>
#### A singular block in the partial information filter (`pinfo-singular-block`)

The filter divides by the block `A22` of the reduced form (how expectations of the forward-looking variables depend on those variables today). It is singular in some ordinary
models, and Dynare then returns rounding errors of any size (responses of 1e21 where the true ones are 1). pydyn stops with a clear error, or gives the ordinary solution
where every variable is observed without error. `replicate_dynare_bugs=True` divides.

<a id="dynare-bug-pinfo-responses-correlated-shocks"></a>
#### Correlated shocks under partial information (`pinfo-responses-correlated-shocks`)

The impulse is the diagonal of `Sigma_e^0.5` with the other shocks at zero: neither one standard deviation nor the Cholesky impulse of `stoch_simul` (0.989 for 1 in a test).
pydyn takes the column of the Cholesky factor; `replicate_dynare_bugs=True` reproduces Dynare.

<a id="dynare-bug-pinfo-loglinear"></a>
#### `loglinear` under partial information (`pinfo-loglinear`)

Dynare logs `oo_.steady_state` and leaves responses and moments in levels (the response of capital in a test is off by a factor of 28). pydyn gives log deviations;
`replicate_dynare_bugs=True` reproduces Dynare.

<a id="dynare-bug-pinfo-measurement-error-rows"></a>
#### Measurement errors in the wrong places (`pinfo-measurement-error-rows`)

`M_.H` has one row for each observed variable and is added to a matrix with one row for each endogenous variable: `nonconformant arguments` unless every variable is observed,
and with one observed variable its variance goes to every element. pydyn puts it in the observed variables' rows; `replicate_dynare_bugs=True` reproduces Dynare.

<a id="dynare-bug-pinfo-responses-no-measurement-error"></a>
#### Responses without the measurement errors (`pinfo-responses-no-measurement-error`)

The moments use the measurement errors, the responses do not. pydyn uses them in both; `replicate_dynare_bugs=True` reproduces Dynare.

<a id="dynare-bug-pinfo-unit-root-moments"></a>
#### Moments of unit root variables under partial information (`pinfo-unit-root-moments`)

Variables with a unit root get finite variances and correlations. pydyn gives NaN, as `stoch_simul` does; `replicate_dynare_bugs=True` reproduces Dynare.

<a id="dynare-bug-pinfo-explosive-info"></a>
#### No stable solution reported as indeterminacy (`pinfo-explosive-info`)

Every failure of the Blanchard-Kahn conditions is reported as indeterminacy (info 4). With too many unstable roots pydyn reports info 3, no stable equilibrium;
`replicate_dynare_bugs=True` reports 4.

<a id="dynare-bug-pinfo-steady-state-parameters"></a>
#### Parameters of the steady state file under partial information (`pinfo-steady-state-parameters`)

Parameters that the steady state file sets are used in the solution but not stored in `M_.params`. pydyn stores them; `replicate_dynare_bugs=True` does not.

<a id="dynare-bug-pinfo-varobs-row"></a>
#### `options_.varobs` set as a row (`pinfo-varobs-row`)

After a MATLAB line `options_.varobs = {'s','w'};` only `s` counts as observed, although the printed table lists both. pydyn uses every name; `replicate_dynare_bugs=True` uses the first.

<a id="dynare-bug-pinfo-near-singular"></a>
#### A badly conditioned but regular matrix (`pinfo-near-singular`)

A matrix with `rcond` below 1e-8 that has full rank is "reduced" 100 times without change, and Dynare stops (`'UAVinv' undefined`) on a model that has a solution. pydyn inverts it;
`replicate_dynare_bugs=True` stops.

<a id="dynare-bug-pinfo-noprint"></a>
#### `noprint` under partial information (`pinfo-noprint`)

Dynare stops (`'PCL_varobs' undefined`). pydyn runs; `replicate_dynare_bugs=True` stops.

<a id="dynare-bug-pinfo-nocorr"></a>
#### `nocorr` under partial information (`pinfo-nocorr`)

Dynare stops unless `ar = 0` (`'DELTA' undefined`). pydyn runs; `replicate_dynare_bugs=True` stops.

<a id="dynare-bug-skew-missing-data"></a>
#### Skewed shocks and missing observations (`skew-missing-data`)

With missing observations and `kalman_algo=5` Dynare computes the likelihood with the ordinary filter, which ignores the skewness, without a word; its skewed
smoother returns NaN. **pydyn differs from Dynare here on purpose**, and says so once in each run: its filter and smoother take account of skewness and missing data together. Each
period uses the variables observed in it (a closed skew normal vector without some of its elements is still closed skew normal, so this adds no approximation), and a
period without observations is a prediction only. In Ireland's (2004) model with a fifth of the data missing the log likelihood is 945.22 against Dynare's 939.13. Checked against
numerical integration, against the likelihood of complete data integrated over the missing value and, with normal shocks, against the ordinary filter and smoother.
`replicate_dynare_bugs=True` gives Dynare's likelihood and NaN. See [docs/SKEWED_SHOCKS.md](docs/SKEWED_SHOCKS.md).

<a id="dynare-bug-skew-filter-initial-state"></a>
#### `filter_initial_state` with the skewed filter (`skew-filter-initial-state`)

The likelihood puts the initial values at the positions of the restricted state vector, but this filter uses the full one, so other variables get them. With normal shocks
the two filters must agree: ordinary filter 479.13, skewed filter -189.4, corrected 479.13. `replicate_dynare_bugs=True` reproduces Dynare.

<a id="dynare-bug-skew-lik-init-double-prediction"></a>
#### `lik_init` 2, 4 and 5 with the skewed filter (`skew-lik-init-double-prediction`)

For these options the initial covariance matrix belongs to the prediction for period 1. The skewed filter and smoother begin with a prediction, so Dynare makes it
twice, and without any skewness the likelihood is not the ordinary filter's (`lik_init=2`: 183.16 and 187.18; `lik_init=4`: 151.90 and 186.69). pydyn predicts once, and the two agree. With
`lik_init=4`, and with `lik_init=2` and `options_.Harvey_scale_factor=0`, the shocks of period 1 keep their skewness; with a large initial variance (`lik_init=2`, and `lik_init=5` in a
model with a unit root) the first state is normal with the covariance matrix of the option. `lik_init=5` without a unit root is not affected. `replicate_dynare_bugs=True` reproduces Dynare.

<a id="dynare-bug-skew-smoother-rounding"></a>
#### Rounding in the skewed smoother (`skew-smoother-rounding`)

The smoother inverts singular matrices with a tolerance at rounding level, and so inverts rounding errors: the smoothed shocks depend on the computer, by up to 0.02 in 10 of
93 periods of Ireland's model. pydyn takes singular values and variances below 1e-10 of their scale as zero; two ways of computing then agree to 2e-13, and the smoother is faster.
`replicate_dynare_bugs=True` reproduces Dynare (in Octave mode bit for bit).

<a id="dynare-bug-skew-calib-smoother-stale"></a>
#### `calib_smoother` with skewed shocks (`skew-calib-smoother-stale`)

`calib_smoother(kalman_algo=5)` does not compute `M_.csn`, the distribution of the shocks: it uses the one of an earlier command, or stops if there was none. pydyn uses the
current calibration; `replicate_dynare_bugs=True` reproduces Dynare.

<a id="dynare-bug-skew-overwrite-keeps-skewness"></a>
#### `shocks(overwrite)` keeps the skewness (`skew-overwrite-keeps-skewness`)

`shocks(overwrite)` resets the variances, correlations and deterministic shocks, but not the skewness coefficients (`M_.Skew_e`). pydyn resets them too;
`replicate_dynare_bugs=True` keeps them.

<a id="dynare-bug-skew-mvncdf-columns"></a>
#### `skewed_kalman_mvnlogcdf='mvncdf'` (`skew-mvncdf-columns`)

The filter passes column vectors, which `mvncdf` of Octave's package takes for a sample of univariate points: it stops with two or more skewness dimensions, and every draw is
rejected. In pydyn the option works; `replicate_dynare_bugs=True` rejects the draws.

<a id="dynare-bug-skew-mvncdf-scaling"></a>
#### `mvncdf` with three and more dimensions (`skew-mvncdf-scaling`)

A bug of Octave's package statistics 1.6.3, not of Dynare: `mvncdf` divides the covariance matrix by its trace instead of the products of standard deviations. Four independent
standard normal variables below 1 have the probability 0.501; the package says 0.912. This concerns the `csn_*` functions and the skewed filter with `'mvncdf'`.
`replicate_dynare_bugs=True` reproduces it.

<a id="dynare-bug-nanmean-row-vector"></a>
#### `nanmean` of a row vector (`nanmean-row-vector`)

Under Octave Dynare's `nanmean` without a dimension always averages down the columns, so a row vector comes back unchanged (`nanmean([1 NaN 3])` gives `[1 NaN 3]`;
`demean` of a row gives zeros). pydyn averages along a row vector (2); `replicate_dynare_bugs=True` reproduces Dynare.

<a id="dynare-bug-get-irf-without-list"></a>
#### `get_irf` without a list of variables (`get-irf-without-list`)

`get_irf('eps_b')` cuts the variables' names from the first fields of `oo_.irfs`, which belong to the first shock: for another shock it stops, or takes the wrong
variables. pydyn returns the variables that have a response to the shock asked for; `replicate_dynare_bugs=True` does as Dynare.

<a id="dynare-bug-ep-lmmcp-equation-order"></a>
#### Stochastic extended path with LMMCP and the full tree (`ep-lmmcp-equation-order`)

With `options_.ep.solve_algo=10` each `mcp` condition belongs to one equation, and the equations have to be put in the order of the variables. `ep_problem_1.m` (sparse
tree) does this, `ep_problem_0.m` (full tree, `options_.ep.stochastic.algo=0`, the default) does not: LMMCP bounds the wrong equations, and the path is wrong where a
bound binds. pydyn reorders them; `replicate_dynare_bugs=True` reproduces Dynare.

<a id="dynare-bug-lin-solve-zero-step"></a>
#### A tight `dynatol.f` in perfect foresight (`lin-solve-zero-step`)

`lin_solve.m` takes zero as the Newton step once the norm of the residual is below `sqrt(eps)` = 1.5e-8. With `options_.dynatol.f` below that the solver can then stand
still until `maxit` and report a failure (homotopy follows). pydyn goes on with Newton's method, whatever the `stack_solve_algo`; `replicate_dynare_bugs=True`
reproduces Dynare.
With `linear_approximation` or `model(linear)` there is one solve only: for a tiny shock (1e-9, say) Dynare reports success and returns the path unchanged, whatever
`dynatol.f`. pydyn solves it.

<a id="dynare-bug-xls-options-ignored"></a>
#### `xls_sheet` and `xls_range` of the `data` command (`xls-options-ignored`)

The preprocessor writes them to `options_.dataset`, and `load_data.m` reads `options_.xls_sheet` and `options_.xls_range`, which only the estimation options set: the
first sheet is read, whole. pydyn honours them (and stops if the estimation command gives different ones); `replicate_dynare_bugs=True` ignores them as Dynare does.

<a id="dynare-bug-analytic-derivation-lik-init-4"></a>
#### `analytic_derivation` with `lik_init=4` (`analytic-derivation-lik-init-4`) - noted, not supported

The initial covariance solves a Riccati equation and depends on the parameters, but Dynare's score takes it as constant. On a three-parameter model with
measurement errors Dynare's score for a shock standard deviation is 107.5 where its own likelihood has the slope 116.7 (with `lik_init=1` the two agree). pydyn refuses the combination in both modes:
use `lik_init=1`, or leave `analytic_derivation` out.

<a id="dynare-bug-allow-nonfinite-after-failed-step"></a>
#### A failed step with `allow_nonfinite_values` (`allow-nonfinite-after-failed-step`) - noted, not corrected

When a simulation with `allow_nonfinite_values` fails, `sim1.m` passes `display_critical_variables.m` a matrix of periods by variables where it expects variables by
periods: period numbers are read as variable numbers. Dynare stops (more periods than variables), or prints wrong names (no more periods than variables). pydyn reports
the failed simulation and goes on, in both modes.

<a id="dynare-bug-tune-jscale-student"></a>
#### `mh_tune_jscale` with a Student proposal (`tune-jscale-student`) - noted, not supported

`calibrate_mh_scale_parameter.m` compares the name of the proposal with `==`, which stops for two names of different length. It reads
`options_.posterior_sampler_options.rwmh.proposal_distribution`: with that set to `'rand_multivariate_student'` by a MATLAB line, Dynare stops, and pydyn refuses in
both modes. With `posterior_sampler_options=('proposal_distribution','rand_multivariate_student')` Dynare runs: it tunes the scale with the Gaussian proposal and
samples with the Student one. pydyn does the same, and warns.

<a id="dynare-bug-check-after-order3"></a>
#### `check` after an order-3 `stoch_simul` (`check-after-order3`) - noted, not corrected

`oo_.dr` of the k-order solver has no `eigval`: `check` after `stoch_simul(order=3)`, `k_order_solver` or `discretionary_policy` stops while it displays its results. pydyn goes on, in both modes.

<a id="dynare-bug-steady-after-loglinear"></a>
#### `steady` after `stoch_simul(loglinear)` (`steady-after-loglinear`) - noted, not corrected

`steady` and `check` start from the logged `oo_.steady_state` and can stop ("The steady state has NaNs or Inf."). pydyn starts from the levels, in both modes.

<a id="dynare-bug-forecast-missing-state-var"></a>
#### `forecast` without `oo_.dr.state_var` (`forecast-missing-state-var`) - noted, not corrected

The rules of AIM, of the k-order solver and of `discretionary_policy` have no `state_var`, which `stochastic_classical.m` reads: `forecast` stops. pydyn goes on, in both modes.

<a id="dynare-bug-forecast-linear-order2"></a>
#### `forecast` of a linear model after order 2 (`forecast-linear-order2`) - noted, not corrected

`stoch_simul(order=2)` of a linear model computes order-1 rules and leaves `options_.order` at 2: `forecast` stops (`ghs2`). pydyn forecasts at order 1, in both modes.

<a id="dynare-bug-cvd-nonstationary-only"></a>
#### Conditional variance decomposition of nonstationary variables (`cvd-nonstationary-only`) - noted, not corrected

`disp_th_moments.m` defines `ME_present` only if a variable of the list is stationary, and stops otherwise. pydyn goes on, in both modes.

<a id="dynare-bug-osr-analytic-no-hessian"></a>
#### `osr(analytic_derivation)` alone (`osr-analytic-no-hessian`) - noted, not corrected

For a nonlinear model at order 1 the preprocessor does not write the second derivatives that the analytic gradient needs, and `osr` stops. pydyn goes on, in both modes.

<a id="dynare-bug-discretionary-varexo-det"></a>
#### `discretionary_policy` with `varexo_det` (`discretionary-varexo-det`) - noted, not corrected

`discretionary_policy_1.m` stops with a dimension error. pydyn computes the rules of the stochastic part, in both modes; `forecast` is then refused (no rule for the deterministic variables).

<a id="dynare-bug-shock-decomposition-first-order2"></a>
#### `shock_decomposition` as the first command (`shock-decomposition-first-order2`) - noted, not corrected

`options_.order` still has its default 2 when no earlier command has set it: for a nonlinear purely backward or forward model the smoother stops ("2nd and 3rd order approximation not implemented ..."). pydyn smooths at order 1, in both modes.

<a id="dynare-bug-korder-thread-pool-pointer-order"></a>
#### k-order solver: thread pool ordered by pointer (`korder-thread-pool-pointer-order`) - noted, not corrected

Dynare's `libkorder` thread pool (`mex/sources/libkorder/utils/thread_pool.cc`, near line 44) keeps its jobs in a `std::map` ordered by pointer, so
the order of summation, and the last bits of `g_k` (up to about 3e-15), depend on the allocator. `korder/build.sh` compiles the same code with the jobs
run in the order they were made, so pydyn gives the same bits in every run with one thread (the default; `tests/test_korder_repeatable.py`). With
`threads=2` or more the jobs finish in any order and the last bits still vary. There is no `replicate_dynare_bugs` switch and no warning. Bit-identity
with Octave of the higher-order decision rules holds to about 3e-15 only, because Dynare's own results vary.

<a id="dynare-bug-korder-fortran-memory-leak"></a>
#### Fortran MEX files that never free their memory (`korder-fortran-memory-leak`) - noted, results not affected

`k_order_simul`, `k_order_mean`, `folded_to_unfolded_dr`, `local_state_space_iteration_3` and `local_state_space_iteration_k` keep the memory of
their working arrays after every call. The results are right, but a long run at order 3 or above grows until the machine has no memory left.
Measured with a model of 14 equations, 8 states and 5 shocks (`FV2011`, 100 periods of data): 7 MB per likelihood at order 3 with the `sis` or
`nlkf` filter, 70 MB with `gmf`, 670 MB at order 4. In the sources the arrays belong to pointers that are never deallocated
(`type(tensor)%m`, `td3%ghx`, ...). pydyn compiles the same files with the missing `deallocate` statements (`korder/build.sh`): memory stays
level and every bit of the results is the same. There is no `replicate_dynare_bugs` switch and no warning. A library built before 24 December
2026 has to be rebuilt; `tests/test_korder_memory.py` shows whether it was.

<a id="dynare-bug-pac-evaluate-growth-sign"></a>
#### PAC evaluator: sign of growth terms (`pac-evaluate-growth-sign`) - noted, not applicable

`pac.print` also generates `+<model>/+pac_expectations/+<name>/evaluate.m`, which evaluates the expectation on a dseries. In its growth neutrality
terms, `print_expectations.m` prints a negative coefficient with its sign and then subtracts it (`0.5*gg(-1)-0.3*x1(-1)` becomes `...--0.3*...`),
and a first coefficient of -1 loses its sign. The `.inc` files and the solution of the model are right. pydyn does not write `evaluate.m`, so
nothing is corrected or reproduced and no run warns. Found by JDyn (22 Dec), same id.

<a id="dynare-bug-pac-evaluate-growth-lag"></a>
#### PAC evaluator: lag of growth terms (`pac-evaluate-growth-lag`) - noted, not applicable

In the same generated file, a lagged growth variable that has an auxiliary variable is shifted one period too far: `x1(-1)` is written
`x1.lag(2)`, because `rewrite_aux_variable.m` assumes that the auxiliary variable itself is used with a lag. Not applicable to pydyn for the same
reason. Found by JDyn (22 Dec), same id.

<a id="dynare-bug-prior-order-not-restored"></a>
#### `prior moments` leaves `order` at 1 (`prior-order-not-restored`)

`cli/prior.m` sets `options_.order = 1` for the command and restores it at the end, but `prior moments` returns early when the model
cannot be solved at the prior mode ("Cannot solve the model on the prior mode"), so the `.mod` file's later statements see order 1.
pydyn leaves `order` unchanged; `replicate_dynare_bugs=True` sets it to 1 there, as Dynare does. Found by JDyn (8 Dec), same id.

<a id="dynare-bug-prior-moments-failed-draws"></a>
#### Prior moments stop at a draw that does not solve (`prior-moments-failed-draws`)

`compute_moments_varendo('prior')` reads `dr = pdraws{j,2}` for every prior draw (`dsge_simulated_theoretical_covariance.m`); the rule of
a draw that did not solve (indeterminacy, no steady state) is empty and `th_autocovariances` stops ("matrix cannot be indexed with
."). pydyn computes the moments over the draws that solve; `replicate_dynare_bugs=True` stops as Dynare does. Found by JDyn, same id.

<a id="dynare-bug-prior-moments-no-saved-dr"></a>
#### Prior moments stop without saved decision rules (`prior-moments-no-saved-dr`)

`prior_analysis.m` saves the decision rules of the draws only when `size_of_the_reduced_form_model * prior_mc <=
MaximumNumberOfMegaBytes` (111 by default); otherwise `pdraws` is numeric and `pdraws{j,1}` stops ("matrix cannot be indexed with {"),
whether or not any draw failed. pydyn re-solves each draw; `replicate_dynare_bugs=True` stops as Dynare does. Found by JDyn, same id.

<a id="dynare-bug-mh-init-previous-mcmc-multichain-seeds"></a>
#### `mh_initialize_from_previous_mcmc` with several chains (`mh-init-previous-mcmc-multichain-seeds`)

In `estimation/posterior_sampler_initialization.m` (lines 314-320), a run that starts from an earlier MCMC copies the earlier run's
`record.LastSeeds` (a 1 x `Nblck` struct array, one element per chain) and then assigns `record.InitialSeeds.algo` and
`.global_stream` without an index, reading `record0.InitialSeeds.algo` from a struct array. With one chain this works; with
`mh_nblocks > 1` Octave 8.4 stops with "invalid dot name structure assignment because the structure array is empty". The `else`
branch just below indexes `record.InitialSeeds(j)` per chain, so the intent is clear. pydyn runs every chain from the earlier run's
last parameters and its own generator states; `replicate_dynare_bugs=True` stops as Dynare does. Found by JDyn (same id).

<a id="dynare-bug-cvd-me-nodecomposition"></a>
#### Conditional decomposition with measurement error under `nodecomposition` (`cvd-me-nodecomposition`)

In `moments/compute_moments_varendo.m`, `observable_name_requested_vars` (the listed observed variables) is defined at line 168, inside
`if ~NoDecomposition` (the unconditional decomposition), but the conditional variance decomposition with measurement error uses it at
line 260. With `nodecomposition`, `conditional_variance_decomposition` and a non-zero measurement error on a listed observed variable,
Dynare 7.2 stops with "'observable_name_requested_vars' undefined" after the posterior or prior draws. pydyn computes the decomposition
with measurement error as the other branches define it; `replicate_dynare_bugs=True` stops as Dynare does.

<a id="dynare-bug-mcmc-estimated-params-bounds"></a>
#### MCMC proposals rejected outside the `estimated_params` bounds (`mcmc-estimated-params-bounds`)

The manual says the lower and upper bounds of `estimated_params` are "only effective while maximizing the posterior kernel" and have
"no consequences for the MCMC", and `estimation/dynare_estimation_1.m` (lines 433-435) resets the bounds to the prior's support
(`set_mcmc_prior_bounds`) before the MCMC with the comment "lb and ub must only be operational during mode-finding". But
`check_posterior_sampler_options` stored the bounds at initialisation (`dynare_estimation_init.m` lines 277-279 and 576: the prior
support intersected with the `estimated_params` bounds) and does not refresh them, so `posterior_sampler_iteration.m` (RWMH, TaRB,
independent MH, the slice sampler's interval) still rejects proposals outside the `estimated_params` bounds. pydyn's samplers use the
prior's support; `replicate_dynare_bugs=True` reproduces the intersected bounds. The warning fires only when the `estimated_params`
bounds are narrower than the prior's support. Found in JDyn's review (8 Dec); Jacob: a bug in both ports.

<a id="dynare-bug-gf-weight-floor"></a>
#### Gaussian filter weight floor (`gf-weight-floor`)

`nonlinear-filters/gaussian_filter.m` (line 118) adds `1e-6` to every weight before `lik(t) = log(sum(SampleWeights))`, so the reported
log-likelihood is `log(sum(w) + n*1e-6)` (n nodes or particles): a systematic shift that dominates where the predictive density of the
observations is small, making the likelihood stop depending on the data. Dynare's other zero-weight guards (`probability.m`,
`probability3.m`, `auxiliary_particle_filter.m`) use `1e-99`, which is numerically invisible. pydyn uses `1e-99`;
`replicate_dynare_bugs=True` reproduces `1e-6`. Found in JDyn's review (8 Dec); Jacob: a bug in both ports.

<a id="dynare-bug-cycle-reduction-check"></a>
#### `dr=cycle_reduction` residual check (`cycle-reduction-check`)

Dynare's `cycle_reduction.mex` reads its fifth argument twice, as the iteration limit and as the object `ch` whose presence switches the
residual check on, so `dyn_first_order_solver.m`'s call (which passes no `ch`) always checks `norm(A0 + A1 X + A2 X^2, 1) <= dr_cycle_reduction_tol`
and fails with error 403 ("converged to a solution that does not solve the matrix equation") on a badly scaled model although the iteration
converged; an exhausted iteration limit (401) is also reported as 403. pydyn does not check the residual (the m-file's behaviour, which the
documentation describes); with `replicate_dynare_bugs=True` it does, with the mex's flow. The warning fires only when the residual exceeds the tolerance.

<a id="dynare-bug-dseries-plot-xticks"></a>
#### `plot` of a `dseries` (`dseries-plot-xticks`)

`@dseries/plot.m` labels the integer x ticks with the first k dates whatever their positions (ticks at 4, 8, 12 read 2000Q1, 2000Q2, 2000Q3).
pydyn labels tick v with observation v; `replicate_dynare_bugs=True` reproduces Dynare. The warning fires when the two labellings differ.

<a id="dynare-bug-ep-first-order-guess-empty-qz-criterium"></a>
#### `extended_path` with `use_first_order_solution`, `options_.qz_criterium` empty (`ep-first-order-guess-empty-qz-criterium`)

`extended_path_initialization.m` calls `resol` on a model whose `options_.qz_criterium` is still `[]` unless `stoch_simul` or `check` ran before
(they fill it with `1+1e-6`). When the Blanchard-Kahn counts fail, `dyn_first_order_solver.m` builds `info(2) = temp'*temp` from
`temp - options_.qz_criterium`, an empty array, and Octave stops with `=: nonconformant arguments (op1 is 1x1, op2 is 0x0)` instead of
reporting `Blanchard & Kahn conditions are not satisfied: indeterminacy.` (or `no stable equilibrium.`). pydyn gives the Blanchard-Kahn message;
`replicate_dynare_bugs=True` reproduces the Octave error. The warning fires when the failure occurs with the option empty.

<a id="dynare-bug-ep-first-order-guess-noprint"></a>
#### `extended_path` with `use_first_order_solution` and `noprint` (`ep-first-order-guess-noprint`)

`print_info(info, options_.noprint, options_)` is silent under `noprint` (it is meant for `stoch_simul`, which then returns), but
`extended_path_initialization.m` does not look at `info` again: the run continues with the incomplete `oo_.dr`, and `simult_.m` stops at
`y_(order_var,:) = dr.ghu*...` with `=: nonconformant arguments (op1 is 1x1, op2 is 0x0)`. pydyn reports the Blanchard-Kahn message;
`replicate_dynare_bugs=True` reproduces the Octave error. The warning fires when the failure occurs under `noprint`.

<a id="dynare-bug-tarb-gmhmaxlik-full-prior-vector"></a>
#### `mode_compute=6` as the TaRB block optimiser (`tarb-gmhmaxlik-full-prior-vector`)

`posterior_sampler_iteration.m` calls `dynare_minimize_objective` for a block with the full `bayestopt_` structure, so `gmhmaxlik` receives `bayestopt_.p2`
of ALL the parameters and builds its initial covariance (`identity`, the default, or `prior`) with that length: for a block of fewer parameters than the
model the first product with the block's start vector stops with `operator *: nonconformant arguments (op1 is 9x9, op2 is 2x1)`. pydyn gives it the
prior standard deviations of the block's own parameters; `replicate_dynare_bugs=True` reproduces Dynare's error. (`newrat` reads only the first `n_block`
entries of the same vector, which does not fail, and pydyn keeps that as Dynare does. `InitialCovarianceMatrix='previous'` still fails as in Dynare: a
TaRB block has no previous Hessian, the message is Dynare's own.) The warning fires when a block is smaller than the parameter vector.

<a id="dynare-bug-numgrad5-unrestored-x"></a>
#### `NumgradAlgorithm` 15 does not restore `x(i)` (`numgrad5-unrestored-x`)

`optimization/numgrad5_.m` (the five-point gradient of `csminwel` with `NumgradAlgorithm=15`) never executes `x(i) = xiold` at the end of each
coordinate, which `numgrad5.m` (line 57) does: after coordinate `i` the point is left at `x_i - 2h`, so every later coordinate is differentiated at a
point shifted by `-2h` in all the earlier ones (and the gradient is wrong by O(h) times the cross-curvature). pydyn restores `x(i)`;
`replicate_dynare_bugs=True` (or `pydyn.estimation.csminwel(..., replicate_dynare_bugs=True)`) reproduces Dynare. The warning fires when `NumgradAlgorithm=15` is used.

<a id="dynare-bug-lik-init-5-pstar-nunit"></a>
#### `lik_init=5`: size of the initial covariance (`lik-init-5-pstar-nunit`)

`dsge_likelihood.m` case 5 builds `Pstar = Harvey_scale_factor*eye(nunit)`, `nunit` being the number of unit roots, and then assigns
`Pstar(stable,stable)` by a growing indexed assignment, so the size of `Pstar` and the Harvey diagonal depend on the unit-root count (and where the result
is not np x np Dynare stops with a nonconformant-arguments error). `DsgeSmoother.m` (about line 248) uses `Harvey_scale_factor*eye(np)`. pydyn uses the
smoother's `eye(np)` in the likelihood too; `replicate_dynare_bugs=True` reproduces Dynare's matrix and error. The warning fires when the two matrices differ.

<a id="dynare-bug-diffuse-corr-me-double-h"></a>
#### Diffuse filter with correlated measurement errors (`diffuse-corr-me-double-h`)

With `diffuse_filter` and `kalman_algo` 0 or 3, `dsge_likelihood.m` runs the diffuse periods observation by observation when `F_inf` is singular (more observed
variables than unit roots). With correlated measurement errors that stage works on a state vector augmented with the errors (Durbin and Koopman 2012, section 6.4.3):
`Z = [Z, I]`, `Q = blkdiag(Q, H)`, no measurement error left. The multivariate filter for the remaining periods then gets the augmented `T`, `R`, `Q`, `Z` and, again,
`H`: `F = Z*P*Z' + H` holds the covariance of the errors twice. `kalman_algo=4`, which stays with the univariate filter, is right. pydyn continues with the state vector
without the errors, so `H` enters once, and `kalman_algo` 0, 3 and 4 give the same likelihood (`tests/test_diffuse_corr_me.py`); `replicate_dynare_bugs=True`
reproduces Dynare. The warning fires when periods remain after such a diffuse stage.

<a id="dynare-bug-inv-gamma2-shifted"></a>
#### `inv_gamma2_pdf` with a lower bound (`inv-gamma2-shifted`)

`inverse_gamma_specification.m` computes the hyper-parameters of `lb + X`, `X` inverse gamma of type 2, from the mean `mu` and the standard deviation `sigma` of the
prior: `nu = 2*(2+(mu-lb)^2/sigma^2)` and `s = 2*mu*(1+(mu-lb)^2/sigma^2)`. The mean of `X` is `s/(nu-2)` and must be `mu-lb`, so `s = 2*(mu-lb)*(...)`; with Dynare's `s`
the prior has mean `lb + mu` and a standard deviation too large by the factor `mu/(mu-lb)`. Type 1 is right. pydyn uses `mu-lb`; `replicate_dynare_bugs=True` (or
`pydyn.priors.Prior(..., replicate_dynare_bugs=True)`) reproduces Dynare. The warning fires for a type 2 prior with a third parameter other than 0.

<a id="dynare-bug-reloaded-moments-old-drop"></a>
#### Posterior moments of a reloaded chain (`reloaded-moments-old-drop`)

`moments_varendo` works on sub-draws stored in `<fname>_posterior_draws<k>.mat`. `check_posterior_analysis_data.m` decides from the dates of the files whether they are up to
date: after `estimation(load_mh_file, mh_replic=0, mh_drop=...)` the chain files have not changed, so Dynare returns the moments of the earlier run, whose sub-draws come from
the draws kept with the earlier `mh_drop` (and with the earlier `sub_draws`), while every other posterior statistic uses the new one. pydyn takes new sub-draws from the
draws now kept; with the same `mh_drop` and `sub_draws` it uses the stored ones, as Dynare. `replicate_dynare_bugs=True` always uses the stored ones. The warning fires when stored
sub-draws are found that do not belong to the draws kept.

<a id="dynare-bug-solvopt-one-parameter"></a>
#### `solvopt` with one parameter (`solvopt-one-parameter`)

`mode_compute=101`: `solvopt.m` requires `max(size(x)) > 1` and otherwise prints `Argument X has to be a row or column vector of dimension > 1.` and
returns with `exitflag=-2` before it assigns its output `f`, so `dynare_minimize_objective` stops with `'f' undefined near line 1, column 13`. This is
reached by a TaRB block of one parameter (any block of a random partition can be one) and by an `estimation` of a single parameter. The rest of the
algorithm has no dependence on n > 1 (a one-parameter quadratic converges in 7 iterations to the minimum); pydyn removes the guard and runs it;
`replicate_dynare_bugs=True` reproduces Dynare's error. The warning fires when the problem has one parameter.

<a id="dynare-bug-simpsa-contraction"></a>
#### `simpsa` multiple contraction (`simpsa-contraction`)

`mode_compute=10`: after a multiple contraction (all vertices `P(2:end,:)` moved) Dynare recomputes the costs of the first NDIM vertices only
(`for k = 2:NDIM`, a loop one short), so the last vertex keeps the cost of the point it had before it moved and the next acceptance tests use a
value that does not belong to it. pydyn recomputes all of them; `replicate_dynare_bugs=True` (or `pydyn.simpsa.simpsa(..., replicate_dynare_bugs=True)`)
keeps Dynare's loop (the run then agrees with Dynare's to the last bit on a test function: 842 evaluations, the same end point).

#### `analytic_derivation` (estimation)

Details in `docs/ANALYTIC_DERIVATION_NOTES.md`. pydyn corrects, and `replicate_dynare_bugs=True` reproduces, six mistakes, each with its own registered
bug and warning, listed here. They concern the derivative inputs and filters, so they apply to the score and to the full analytic Hessian alike
(`analytic_Hessian='full'`, computed at the mode with `analytic_derivation`: the second derivatives of the calibrated covariances, of the initial covariance
and the presample periods of the steady-state filters are corrected in the same way).

<a id="dynare-bug-csminwel-analytic-gradient"></a>
#### `csminwel` with an analytic gradient (`csminwel-analytic-gradient`)

`csminwel1.m` re-evaluates the gradient at `x1` instead of the point it just tried (`x2`, `x3`, `xh`). pydyn evaluates it at the tried point;
`replicate_dynare_bugs=True` (or `pydyn.estimation.csminwel(..., replicate_dynare_bugs=True)`) reproduces Dynare.

<a id="dynare-bug-ad-presample-score"></a>
#### Presample score in the steady-state filters (`ad-presample-score`)

The steady-state part of the derivative Kalman filters accumulates the score of the presample periods. pydyn skips them (as the non-derivative likelihood does).

<a id="dynare-bug-ad-initial-covariance"></a>
#### `lik_init=2` with `Harvey_scale_factor=0` (`ad-initial-covariance`)

Dynare drops the derivative of the initial covariance (`DP`). pydyn includes it (`DP = DOm`).

<a id="dynare-bug-ad-measurement-error-score"></a>
#### Score of a measurement-error standard deviation (`ad-measurement-error-score`)

When the covariance of the measurement errors is calibrated (not estimated), the derivative with respect to a measurement-error standard
deviation counts a covariance that does not move, so the score is wrong. pydyn keeps calibrated covariances constant.

<a id="dynare-bug-ad-calibrated-shock-covariance"></a>
#### Shock standard deviations with calibrated covariances (`ad-calibrated-shock-covariance`)

With estimated correlations, `set_all_parameters` keeps calibrated shock covariances constant while `get_perturbation_params_derivs`
differentiates the covariance matrix at constant correlations, so the derivative with respect to a shock standard deviation counts a covariance
that does not move. pydyn removes that term.

<a id="dynare-bug-ad-univariate-correlation"></a>
#### Univariate filter, measurement-error correlation at 0 (`ad-univariate-correlation`)

Dynare takes the diagonal-`H` branch whenever the covariance matrix is diagonal at the evaluation point, which drops the derivative with respect to an
estimated correlation of the errors that happens to be exactly 0 (its score is then 0 instead of the true value). pydyn uses the augmented state.

One deviation in this area is not a Dynare bug: pydyn does not produce the complex `Variance`/`std` values Dynare reports when the Hessian is not positive
definite beyond its `inv_hessian_complex` branch.

<a id="dynare-bug-mh-posterior-mean-variance"></a>
#### `GetPosteriorMeanVariance.m` (`mh-posterior-mean-variance`)

`oo_.posterior.metropolis.mean` and `.Variance`: a Metropolis file whose kept part is a single draw (the last file of a run with
`mh_replic = k * MAX_nruns + 1`, e.g. after `mh_recover`) makes `sum(x2)'` the sum over the parameters, a scalar added to every element of the
mean (and the variance recursion then uses that mean). pydyn gives the mean of the kept draws; `replicate_dynare_bugs=True` reproduces Dynare's value.

<a id="dynare-bug-mh-posterior-variance-parts"></a>
#### Posterior variance with several chains (`mh-posterior-variance-parts`)

`oo_.posterior.metropolis.Variance`: `GetPosteriorMeanVariance.m` adds up the chains, and the files of each chain, one after another. Each part is
demeaned with the mean of the draws so far, and the change of that mean is not allowed for, so the variance is too small whenever the parts have
different means: with two or more chains, or a chain in several files. The difference is small for chains that have mixed well. pydyn takes the
variance around the mean of all kept draws; `replicate_dynare_bugs=True` reproduces Dynare's value. The mean is not affected.

<a id="dynare-bug-mh-recover-function-evals"></a>
#### `mh_recover` function evaluations (`mh-recover-function-evals`)

Dynare stores `record.FunctionEvalPerIteration` of a recovered chain as the acceptance ratio instead of the number of function evaluations per
iteration. pydyn writes the latter; `replicate_dynare_bugs=True` the former.

<a id="dynare-bug-mh-recover-several-saved-files"></a>
#### `mh_recover` after two or more saved files (`mh-recover-several-saved-files`)

`posterior_sampler_initialization.m` moves on to the next file to write only if the number of files a crashed chain had saved *equals* that
file's number. If the crashed run had saved two or more files, the recovered chain therefore overwrites the first of them and the last files are
never written; the estimation then stops because files are missing, and running `mh_recover` again does not help. pydyn goes on after the last
file saved, which gives the draws of the uninterrupted run; `replicate_dynare_bugs=True` reproduces Dynare's files and the stop. Found by JDyn
(22 Dec), same id.

<a id="dynare-bug-mh-posterior-draws-index"></a>
#### `select_posterior_draws` index (`mh-posterior-draws-index`)

The `_posterior_draws<k>.mat` files: with more than one file Dynare writes `pdraws(i,1)` (the draw's number in the whole sample) where it means
`pdraws(linee,1)`, which grows the cell array of the second file and leaves the draws of the first rows empty. With the decision rules saved Dynare
then stops (`xparam1(1): out of bound 0`). pydyn writes each draw in its row; `replicate_dynare_bugs=True` reproduces the layout and, with the decision rules, the stop.
See also `docs/MH_FILES.md`.

<a id="dynare-bug-prior-irfs-auxiliary-variables"></a>
#### `prior irfs(distribution)` with auxiliary variables (`prior-irfs-auxiliary-variables`)

Dynare 7.2 stores the responses of all the endogenous variables, auxiliary ones included, in arrays of the original ones and stops with
`=: nonconformant arguments`. pydyn computes the responses; `replicate_dynare_bugs=True` raises Dynare's error. (Dynare also crashes in
`mh_initialize_from_previous_mcmc` when the previous run had two or more chains; pydyn does the sensible thing and has no switch for that one,
see `docs/REFUSALS.md`, rf5.)

<a id="dynare-bug-korder-varexo-det"></a>
#### `k_order_perturbation` with `varexo_det` (`korder-varexo-det`)

Order 3 and above, or `k_order_solver`: the MEX file evaluates the dynamic model with the `exo_nbr` stochastic exogenous values only, so the M-file stops
at the first deterministic exogenous variable ("x(2): out of bound 1"), which `k_order_pert.m` turns into info 9: `stoch_simul` then computes nothing
(silently with `noprint`). pydyn solves the model with the deterministic exogenous variables at their steady state (the decision rule of the stochastic
part; Dynare's simulations at these orders ignore `varexo_det` anyway); `replicate_dynare_bugs=True` stops with the error. See `docs/HIGHER_ORDER.md`.

<a id="dynare-bug-particle-iterate-law-of-motion"></a>
#### Particle filters above order 3 (`particle-iterate-law-of-motion`)

`iterate_law_of_motion.m` (order > 3, `use_k_order_solver`) calls `local_state_space_iteration_k(yhat, zeros(exo_nbr, 1), ...)`: the MEX file stops
("epsilon and yhat don't have the same number of columns") as soon as there is more than one particle, and with one particle ignores the shocks. Particle
filters above order 3 therefore never run in Dynare 7.2. pydyn passes the shocks; `replicate_dynare_bugs=True` reproduces Dynare's call.

<a id="dynare-bug-particle-auxiliary-pruning"></a>
#### `auxiliary_particle_filter.m` at order 3 with pruning (`particle-auxiliary-pruning`)

`mf0_(mask2) = mf0_(mask2)+size(ghx,1)` with no variable `ghx` in the function: Octave stops ("'ghx' undefined"). pydyn uses the rows of `ReducedForm.ghx`, as
`sequential_importance_particle_filter.m` does; `replicate_dynare_bugs=True` stops with Dynare's error.

<a id="dynare-bug-korder-welfare-index-order"></a>
#### `k_order_welfare` derivative index (`korder-welfare-index-order`)

`objective_m.cc` asserts that the index of every planner-objective derivative, mapped to the decision-rule order, is sorted: with several variables in
the objective whose decision-rule order differs from their declaration order, Octave aborts. pydyn sorts the (symmetric) index; `replicate_dynare_bugs=True`
(or `pydyn.korder.k_order_welfare(..., replicate_bugs=True)`) reproduces the abort. The warning fires only for such a model.

<a id="dynare-bug-epilogue-six-decimal-rounding"></a>
#### Epilogue block rounding (`epilogue-six-decimal-rounding`)

`epilogue_dynamic.m` is a dseries `from ... to ... do` loop that writes every assigned series back through `sprintf('%f')`: every epilogue variable is
rounded to 6 decimals and the rounded values feed the later definitions. In the vector case (the assigned variable is not on the right-hand side) the
loop also reads a lead as `t-lead`. pydyn keeps full precision and reads leads forward; `replicate_dynare_bugs=True` (or
`pydyn.epilogue.Epilogue.dynamic(..., dynare_rounding=True)`, an explicit override that never warns) reproduces both. The warning fires when the rounding
or the lead changes a value.

<a id="dynare-bug-occbin-write-regimes-rows"></a>
#### `occbin_write_regimes(periods=...)` rows (`occbin-write-regimes-rows`)

`write_regimes_to_xls.m` labels the rows with the requested periods but indexes `regime_history(tp)` with the row number, so the rows hold the first
regimes, not those of the labelled periods. pydyn writes the regimes of the labelled periods (`pydyn.occbin_filter.regime_table`);
`replicate_dynare_bugs=True` (or `dynare_indexing=True`, an explicit override that never warns) reproduces Dynare's rows. The warning fires only when a
requested period's regime differs from the row-number regime.

<a id="dynare-bug-occbin-inversion-filter-rng"></a>
#### OccBin inversion filter: `csolve`'s random search (`occbin-inversion-filter-rng`)

When Newton makes no progress, `csolve.m` (called by the inversion filter) searches along `norm(x)./randn(size(x))`, drawing from the global random stream. Whether a
likelihood evaluation succeeds then depends on how far the stream has advanced: the same parameter vector can give a likelihood on one call and code 304 on the
next, so the posterior is not a function of the parameters. pydyn draws from a fresh generator in each period, so the likelihood is a function of the parameters;
`replicate_dynare_bugs=True` draws from the run's Octave stream (as Dynare does, so the draws continue where the optimiser's calls left the stream). The warning
fires only when the random search is reached.

<a id="dynare-bug-occbin-check-ahead-periods"></a>
#### OccBin `check_ahead_periods` above its maximum (`occbin-check-ahead-periods`)

`+occbin/solver.m` (lines 77-80) re-sets `simul.check_ahead_periods` to `simul.max_check_ahead_periods` when it exceeds it, but the message it prints
concatenates the undefined variable `simul`, so Dynare stops with an error. pydyn lowers the value to the maximum, as the message says;
`replicate_dynare_bugs=True` stops. The warning fires only when the value exceeds the maximum.

<a id="dynare-bug-occbin-zero-exogenous"></a>
#### OccBin with an exogenous variable whose steady state is not zero (`occbin-zero-exogenous`)

`+occbin/get_deriv.m` evaluates `dynamic_resid` and `dynamic_g1` at the steady state of the endogenous variables but with `x = zeros(M_.exo_nbr)` for the exogenous
ones, while the reference rules (`resol`) are computed at `oo_.exo_steady_state`. With `initval; g=0.2; end;` the matrices of every regime and the constant of the
binding ones are those of another point, and the path is wrong from the first binding period on. pydyn uses `oo_.exo_steady_state` (checked against Dynare on the same model
with the steady state of the exogenous variable written as a parameter, where Dynare is right); `replicate_dynare_bugs=True` reproduces Dynare. The warning
fires only when the derivatives or residuals at zero differ from those at the steady state.

<a id="dynare-bug-occbin-persistent-steady-state"></a>
#### `occbin_solver` after a change of the steady state only (`occbin-persistent-steady-state`)

`+occbin/solver.m` keeps `sto_dr` and `sto_M` in persistent variables and calls `resol` again only if `M_.params` has changed. When only the steady state has moved (a new
`initval` value of an exogenous variable, then `steady`), the second `occbin_solver` returns the rules, the steady state (`oo_.occbin.simul.ys`, `oo_.dr`) and the paths of the
first. pydyn solves the model again; `replicate_dynare_bugs=True` reproduces Dynare. The warning fires only when the new rules or steady state differ from
the kept ones.

<a id="dynare-bug-forecast-prefilter-var-list"></a>
#### Forecast with `prefilter` and a `var_list` (`forecast-prefilter-var-list`)

With `prefilter`, `+forecasts/run.m` (lines 196-203) replaces the steady state by the data mean in the mean forecast of the observed variables, subtracting
`oo_.dr.ys(i_var_obs)`; `i_var_obs` is the observed variable's position in `var_list`, not in the declaration order that `oo_.dr.ys` has. The subtraction is
wrong unless `var_list` lists the observed variables in declaration order (it uses another variable's steady state), and it fails (nonconformant
arguments) when an observed variable is missing from `var_list`. pydyn subtracts the observed variable's own steady state and does not need the observed variables in
`var_list`; `replicate_dynare_bugs=True` reproduces both. The warning fires only when the steady state at the position differs from the variable's own, or a variable is missing.

<a id="dynare-bug-posterior-smoother-auxiliary-loglinear"></a>
#### Posterior smoother statistics under `loglinear` (`posterior-smoother-auxiliary-loglinear`)

`prior_posterior_statistics_core.m` adds `log(SteadyState)` to the smoothed, updated and filtered series of every variable under `loglinear`, but the
auxiliary variables of lagged and led exogenous variables stay in levels in the smoother (as `store_smoother_results.m` writes them) and have steady state 0, so
their posterior draws are `-Inf` (and the statistics of the draws `-Inf` or `NaN`). pydyn keeps the smoother's levels for those variables (the smoothed
shock, as the frequentist smoother gives); `replicate_dynare_bugs=True` adds `log(SteadyState)` and reproduces the `-Inf`. The warning fires only for a model
with such a variable.

<a id="dynare-bug-backward-lagged-exogenous-history"></a>
#### `backward_model.initialize` history of a lagged exogenous variable (`backward-lagged-exogenous-history`)

With empty initial conditions, `+backward_model/initialize.m` builds the history of the auxiliary variable of a lagged exogenous variable (type 3) from
`M_.exo_histval(M_.orig_endo_nbr+i)`, a linear index that has nothing to do with the exogenous variable (it is another variable's value, or out of bound). pydyn uses
the exogenous variable's own `histval` value; `replicate_dynare_bugs=True` reproduces the read (and its out-of-bound stop). The warning fires only when
the two values differ.

<a id="dynare-bug-pm3-filtered-variables-step"></a>
#### Posterior `FilteredVariables` with `filter_step_ahead` (`pm3-filtered-variables-step`)

`prior_posterior_statistics.m` asks `pm3.m` for the "one step ahead forecast (filtered variables)", and `pm3.m` (line 108, `stock = squeeze(stock(1,:,1+1:1+n2,:))`) takes
the first listed element of `filter_step_ahead`, whatever it is, shifted by one period. `oo_.FilteredVariables` is therefore the one-step-ahead forecast only when
`filter_step_ahead(1)` is 1. pydyn builds it from the one-step-ahead forecast (computed on the side when 1 is not listed); `replicate_dynare_bugs=True` reproduces the
first-element read. The warning fires when the first listed element is not 1.

<a id="dynare-bug-pm3-k-step-ahead-variances"></a>
#### Posterior `FilteredVariablesKStepAheadVariances` (`pm3-k-step-ahead-variances`)

`pm3.m` (line 324) fills `oo_.FilteredVariablesKStepAheadVariances` from `Mean_filter_step_ahead`, so it holds the means; `Var_filter_step_ahead`, computed a few lines earlier, is
unused. pydyn stores the variances over the draws; `replicate_dynare_bugs=True` stores the means. The warning fires whenever the k-step-ahead statistics are requested.

<a id="dynare-bug-check-calibrated-covariances-no-correlation"></a>
#### Calibrated shock covariances when no correlation is estimated (`check-calibrated-covariances-no-correlation`)

`check_for_calibrated_covariances.m` looks for the calibrated off-diagonal entries of `M_.Sigma_e` inside `if estim_params_.ncx` (the block that removes the estimated
correlations), whereas the measurement-error entries are looked for after the matching `if estim_params_.ncn` block, whatever `ncn` is. With only standard deviations
estimated, `set_all_parameters.m` therefore rebuilds `Sigma_e` from the standard deviations and `M_.Correlation_matrix` (which only `corr` statements set) and drops
the covariances that were calibrated another way (`var e, u = 0.06;`). pydyn keeps their value; `replicate_dynare_bugs=True` drops them. The warning fires only when such a
covariance exists.

<a id="dynare-bug-mcmc-jumping-covariance-file"></a>
#### `mcmc_jumping_covariance` file (`mcmc-jumping-covariance-file`)

The manual says that `mcmc_jumping_covariance = FILENAME` loads "an arbitrary user-specified covariance matrix" saved as `jumping_covariance`. `set_mcmc_jumping_covariance.m` stores
it in a variable called `hess` and returns `inv(hess./(hsd*hsd'))./(hsd*hsd')`, the inverse, as the covariance of the proposal. pydyn uses the matrix as the covariance (as the manual
says); `replicate_dynare_bugs=True` (or `pydyn.posterior.jumping_covariance(..., replicate_dynare_bugs=True)`; `as_dynare=True` is an explicit override that never warns)
inverts it. The warning fires when the inversion changes the matrix.

<a id="dynare-bug-dsge-var-sample-size"></a>
#### DSGE-VAR sample size (`dsge-var-sample-size`)

`dsge_var_likelihood.m` takes `NumberOfObservations = dataset_.nobs`, but `makedataset` has added the `dsge_varlag` initial conditions to the dataset it hands over, while
`var_sample_moments.m` fits the VAR on the observations after them (`FirstObservation = dataset_.dates(1)+nlag`, so `Y` has `nobs - nlag` rows of that dataset). The prior sample size
`dsge_prior_weight*T`, the degrees of freedom and the divisor of `SIGMA_u_tilde` therefore count `nlag` observations the sums of cross products do not contain. pydyn uses the
number of observations the VAR is fitted on; `replicate_dynare_bugs=True` adds the `dsge_varlag` initial observations.

<a id="dynare-bug-posterior-measurement-error-cholesky"></a>
#### Posterior forecast measurement errors (`posterior-measurement-error-cholesky`)

`prior_posterior_statistics_core.m` (lines 475-477) draws the measurement errors of the posterior forecast as `chol(M_.H)*randn(nxs,horizon)`; `chol` is the upper factor
`U` with `U'U = H`, so the draws have covariance `U*U'`, which is not `H` when the measurement errors are correlated (its structural-shock twin at line 714 uses
`chol_S'`, and `+forecasts/stochastic_classical.m` draws `randn'*chol(H)`, both right). pydyn uses `U'`; `replicate_dynare_bugs=True` reproduces Dynare's draw. The warning
fires only when the measurement errors are correlated.

<a id="dynare-bug-particle-resampling-threshold"></a>
#### Particle filters: `resampling_threshold` (`particle-resampling-threshold`)

The manual says that, with `resampling=generic`, resampling is triggered when the effective number of particles is less than `resampling_threshold` times the total number of
particles. `sequential_importance_particle_filter.m` (line 113), `auxiliary_particle_filter.m`, `conditional_particle_filter.m` (`T`) and `gaussian_filter.m` compare it with
`resampling_threshold*sample_size`, the number of periods of the sample. pydyn uses the number of particles; `replicate_dynare_bugs=True` reproduces Dynare. The warning
fires when the two thresholds give a different decision.

<a id="dynare-bug-particle-sis-generic-no-resampling"></a>
#### `sis` with `resampling=generic` (`particle-sis-generic-no-resampling`)

`sequential_importance_particle_filter.m` moves the particles to `tmp(mf0,:)` only in the branch `elseif ParticleOptions.resampling.status.none`: with `resampling=generic`
and no resampling in a period (the effective number of particles above the threshold) the state vectors stay those of the previous period, so the next period's prediction
starts from the old states. pydyn moves them; `replicate_dynare_bugs=True` reproduces Dynare. The warning fires in a period without resampling.

<a id="dynare-bug-particle-stratified-resampling"></a>
#### `resampling_method=stratified` (`particle-stratified-resampling`)

`resample.m` calls `traditional_resampling(particles, weights, rand(size(weights)))` with `weights` a column, and `traditional_resampling.m` computes
`fliplr(cumprod(noise.^(1./(number_of_particles:-1:1))))`: a column to the power of a row is an N x N matrix, so the sorted uniforms are the cumulative products of the uniforms
and nearly all particles receive index 1. pydyn takes the power element by element (the order statistics of N uniforms); `replicate_dynare_bugs=True` reproduces Dynare. The
warning fires at every use of the stratified method.

<a id="dynare-bug-particle-apf-student-weights"></a>
#### `apf` first-stage weights (`particle-apf-student-weights`)

`auxiliary_particle_filter.m` computes `z = sum(PredictionError.*(H\PredictionError),1)`, a squared Mahalanobis distance, and then uses `(z.^2)./ddl` in a Student-t density: the
distance enters to the fourth power. The density is that of one variable although there are several, and its scale is the measurement-error covariance `H` alone, although the prediction errors at zero
innovations also contain the effect of the shocks. The first stage then gives all the weight to a few particles. This does not bias the estimator of the likelihood, but raises its variance (its logarithm is then
far too low). pydyn uses the multivariate Student density with 3 degrees of freedom and scale `ghu*Q*ghu' + H`, in logarithms; `replicate_dynare_bugs=True` reproduces Dynare. Reported in Stéphane Adjemian's draft merge request [!2672](https://git.dynare.org/Dynare/dynare/-/merge_requests/2672); checked in pydyn (`docs/NONLINEAR_FILTERS.md`).

<a id="dynare-bug-nlkf-predictive-density"></a>
#### `nlkf`: density of the observations (`nlkf-predictive-density`)

`nonlinear_kalman_filter.m` updates the state with the predictive variance of the observations but takes as density of period t the weighted sum over the sigma points of `N(y; y_i, H)`, with the measurement-error
covariance only. The likelihood is wrong for every model, a linear one included: -997 log points on a model with 2 states, 2 shocks, 2 observables, 120 periods and measurement errors of 10% of the standard
deviation of the series (-5 with 50%). pydyn uses the predictive density `N(y; E[y], V[y])` of the update, and equals the Kalman filter on linear models; `replicate_dynare_bugs=True` reproduces Dynare. Reported in Stéphane Adjemian's draft merge request [!2672](https://git.dynare.org/Dynare/dynare/-/merge_requests/2672); checked in pydyn (`docs/NONLINEAR_FILTERS.md`).

<a id="dynare-bug-gf-measurement-timing"></a>
#### `gf`: timing of the measurement density (`gf-measurement-timing`)

`gaussian_filter.m` draws particles (or sigma points) for the state of period t and evaluates the density of `y(t)` with `measurement_equations.m`, which iterates them one period ahead without shocks: that is
`E[y(t+1)|s(t)]`, whereas in Dynare's reduced form `y(t)` is a function of `s(t-1)` and of the shocks of t. The likelihood and the filtered moments are wrong (-361 log points on the linear model above). It also
takes the square root of `H` element by element (complex numbers with correlated measurement errors) and stops when a covariance has reduced rank. pydyn builds the Gaussian proposal, and evaluates the importance
weights, on `(s(t-1), e(t))`, and equals the Kalman filter on linear models; `replicate_dynare_bugs=True` reproduces Dynare. Reported in Stéphane Adjemian's draft merge request [!2672](https://git.dynare.org/Dynare/dynare/-/merge_requests/2672); checked in pydyn (`docs/NONLINEAR_FILTERS.md`).

<a id="dynare-bug-gmf-measurement-timing"></a>
#### `gmf`: timing and random components (`gmf-measurement-timing`)

`gaussian_mixture_filter.m` has the timing error of `gaussian_filter.m`, and keeps, for the next period, components selected by a random permutation of a resampling index (the likelihood of a filter
without draws then depends on random numbers). -375 log points on the linear model above. pydyn runs a Gaussian sum filter: each component is updated with the corrected Gaussian filter and its weight is multiplied by
its density of `y(t)`. `distribution_approximation=montecarlo`, an error in Dynare 7.2, then works too. `replicate_dynare_bugs=True` reproduces Dynare. Reported in Stéphane Adjemian's draft merge request [!2672](https://git.dynare.org/Dynare/dynare/-/merge_requests/2672); checked in pydyn (`docs/NONLINEAR_FILTERS.md`).

<a id="dynare-bug-gmf-component-covariances"></a>
#### `gmf`: initial mixture (`gmf-component-covariances`)

The initial components have the initial covariance divided by their number (`temp/sqrt(G)`) and means only a tenth of a standard deviation apart, so the mixture has about a fifth of the initial variance with the default 5
components. pydyn's initial mixture has the mean and the covariance of the initial distribution; `replicate_dynare_bugs=True` reproduces Dynare. Reported in Stéphane Adjemian's draft merge request [!2672](https://git.dynare.org/Dynare/dynare/-/merge_requests/2672); checked in pydyn (`docs/NONLINEAR_FILTERS.md`).

<a id="dynare-bug-gmf-shock-mixture-variance"></a>
#### `gmf`: variance of the shocks (`gmf-shock-mixture-variance`)

With `mixture_structural_shocks=1`, the default, the shocks are a mixture whose means are the sigma points of `N(0,Q)` and whose components all have the covariance `Q`: the mixture has covariance `2Q`; with values above 1 the
components have covariance `Q/w_i`, which is larger still. pydyn uses `N(0,Q)` and refuses values above 1; `replicate_dynare_bugs=True` reproduces Dynare. Reported in Stéphane Adjemian's draft merge request [!2672](https://git.dynare.org/Dynare/dynare/-/merge_requests/2672); checked in pydyn (`docs/NONLINEAR_FILTERS.md`).

<a id="dynare-bug-cpf-proposal-state-space"></a>
#### `cpf`: proposal (`cpf-proposal-state-space`)

`conditional_particle_filter.m` draws the state of period t from a Gaussian approximation of its distribution given `s(t-1)` and `y(t)`. With fewer shocks than states (most models) this distribution is singular: the Cholesky
factorisation fails (`LIK = -Inf`) or succeeds by rounding. In a nonlinear model the drawn states do not satisfy the law of motion. pydyn builds the proposal for the shocks and moves the particles with the law of motion;
`replicate_dynare_bugs=True` reproduces Dynare. Reported in Stéphane Adjemian's draft merge request [!2672](https://git.dynare.org/Dynare/dynare/-/merge_requests/2672); checked in pydyn (`docs/NONLINEAR_FILTERS.md`).

<a id="dynare-bug-cpf-murrayjonesparslow-timing"></a>
#### `cpf_weights=murrayjonesparslow` (`cpf-murrayjonesparslow-timing`)

The weights use the density of `y(t)` at `E[y(t+1)|s(t)]` (see `gf-measurement-timing`), and with `proposal_approximation=cubature` or `montecarlo` the predicted state variance is a (points x points) matrix. pydyn uses the exact importance
weights (an unbiased estimator of the likelihood) with all three approximations; `replicate_dynare_bugs=True` reproduces Dynare (and refuses the last two). Reported in Stéphane Adjemian's draft merge request [!2672](https://git.dynare.org/Dynare/dynare/-/merge_requests/2672); checked in pydyn (`docs/NONLINEAR_FILTERS.md`).

<a id="dynare-bug-particle-smooth-resampling"></a>
#### `resampling_method=smooth` with several states (`particle-smooth-resampling`)

`multivariate_smooth_resampling.m` orthogonalises the particles with uncentred, unweighted moments, resamples every component separately with a sorted output and pairs the components by rank, so all the new particles lie
on one monotone curve. pydyn whitens them with their weighted mean and covariance, fixes the signs of the eigenvectors and pairs the components at random; `replicate_dynare_bugs=True` reproduces Dynare. The corrected
method keeps the mean and the covariance but not nonlinear dependence between the states: prefer `kitagawa` when the model is strongly nonlinear. The warning fires with two or more states. Reported in Stéphane Adjemian's draft merge request [!2672](https://git.dynare.org/Dynare/dynare/-/merge_requests/2672); checked in pydyn (`docs/NONLINEAR_FILTERS.md`).

<a id="dynare-bug-particle-pruned-initial-state"></a>
#### Particle filters with pruning: initial state (`particle-pruned-initial-state`)

`sequential_importance_particle_filter.m` and `auxiliary_particle_filter.m` set the pruned components of the initial particles to the whole state (`StateVectors_ = StateVectors`, or `repmat(StateVectors,3,1)` at order 3). At order 3
the MEX file adds the three components, so the filter starts at three times the deviation from the steady state; at order 2 the first-order component, whose mean is zero, contains the constant `ghs2/2`. In pydyn the
components add up to the initial state: first order = the Gaussian deviation, second order = the constant, third order = 0; `replicate_dynare_bugs=True` reproduces Dynare. Merge request !2672 instead draws from the ergodic
moments of the pruned system (`docs/NONLINEAR_FILTERS.md` says why pydyn does not).

<a id="dynare-bug-nonlinear-singular-initial-covariance"></a>
#### Singular covariance of the initial states (`nonlinear-singular-initial-covariance`)

`non_linear_dsge_likelihood.m` rejects the parameters (info 201) when `chol` fails on the covariance of the initial states. It is legitimately singular when some states are exact functions of the others (lagged variables, growth
rates), and whether `chol` notices depends on rounding. pydyn accepts a positive semi-definite matrix; `replicate_dynare_bugs=True` rejects it. The warning fires when `chol` fails on a semi-definite matrix. Reported in Stéphane Adjemian's draft merge request [!2672](https://git.dynare.org/Dynare/dynare/-/merge_requests/2672); checked in pydyn (`docs/NONLINEAR_FILTERS.md`).

<a id="dynare-bug-particle-initialization-2-finite-check"></a>
#### `nonlinear_filter_initialization=2`: exploding simulations (`particle-initialization-2-finite-check`)

The test `any(any(isnan(y_))) || any(any(isinf(y_))) && ~options_.pruning` binds `&&` first, so that with pruning an infinite simulated state is accepted. pydyn rejects every non-finite value (info 202);
`replicate_dynare_bugs=True` reproduces Dynare. Reported in Stéphane Adjemian's draft merge request [!2672](https://git.dynare.org/Dynare/dynare/-/merge_requests/2672); checked in pydyn (`docs/NONLINEAR_FILTERS.md`).

<a id="dynare-bug-dynare-solve-block-columns"></a>
#### `dynare_solve` blocks of a structurally singular system (`dynare-solve-block-columns`)

With `solve_algo=2` or `4` (the default), `dynare_solve.m` decomposes the Jacobian with `[j1,j2,r,s] = dmperm(fjac)` and solves the blocks from the last to the first; for block `i` it computes
`blockcolumns = s(i+1)-s(i)` but then passes `j1(j)` and `j2(j)` with `j = r(i):r(i+1)-1`: the columns of the block are `j2(s(i):s(i+1)-1)`. The two agree when every block is square. When
the static Jacobian is structurally singular (a continuum of steady states, e.g. a unit root whose static equation is `0 = 0`) the leading block has more columns than rows, so Dynare's solver runs on its
first columns only and the blocks after it get columns shifted by the difference (the steady state then stays at the initial value of some variables, or Dynare fails). pydyn selects each block's own columns;
`replicate_dynare_bugs=True` reproduces Dynare. The warning fires when a non-square block is solved.

<a id="dynare-bug-kernel-density-repeated-draws-tolerance"></a>
#### Bandwidth correction for repeated draws (`kernel-density-repeated-draws-tolerance`)

The kernel densities of the posterior (`oo_.posterior_density`, the `density` fields of `oo_.SmoothedVariables`, `UpdatedVariables`,
`FilteredVariables`, the forecasts, `oo_.PosteriorTheoreticalMoments` ...) use `mh_optimal_bandwidth.m`, which multiplies the bandwidth by
the Skold-Roberts correction for the repeated draws of a Metropolis-Hastings chain (`correction^(1/5)` for `bandwidth=0`, inside the
plug-in for `-1`). Dynare's `correction_for_repeated_draws` counts the repeats on the sorted values of each series: a value counts as a
repeat of the ones before it when `data(j)-data(i) < 2*eps`, an absolute tolerance. Two consequences:

- *Scale dependence.* Distinct values closer than `4.4e-16` count as repeats, so a variable of magnitude `1e-3` gets near-ties that the
  same variable times 100 does not: the bandwidth of `100*x` is not 100 times the bandwidth of `x`.
- *Platform dependence.* A value derived from the parameters (a smoothed variable, a theoretical moment) is the same for two identical
  parameter draws only if both evaluations give the same bits, and two different draws can give values a few ulps apart; whether a pair falls
  on either side of `2*eps` is last-bit noise, which differs between Octave and MATLAB, between BLAS libraries, and between Dynare and pydyn
  (on `dennis_1_estim`, 1,592 densities, Octave sees 28,391 exact ties and 17,579 near-ties, and pydyn's count of exact ties differs from
  Octave's in 1,026 of the series). Where the values at a draw also depend on a tolerance or on the previous solution (the discretionary policy
  solver starts from the previous draw's solution), identical draws give values that differ by more than `2*eps` and Dynare's count finds
  almost none of the chain's repeats.

The repeats Skold and Roberts correct for are those of the chain: the rejected proposals, where the sampler stays on the same parameter
vector (and, for the sub-draws, the draws picked more than once). pydyn counts them on the parameter draws behind the values: the correction is
`sum_g k_g^2 / n` over the groups of `k_g` identical parameter vectors among the `n` draws (sub-draws for the smoother, forecast and moment
densities), the value Dynare's sum gives for exact repeats (a run of `k` equal values adds `k^2`). It does not depend on the order, the
scale or the rounding of the values, and one value serves every density computed from the same draws. The point forecasts
(`PointForecast`, `PointForecastME`) add a path of shocks drawn for each sub-draw: the draws behind those values are the (parameter draw,
shock path) pairs, all distinct, so their correction is 1. The prior densities (`prior_posterior_statistics('prior', ...)`, the prior
moments) count on the prior draws, which have no repeats (correction 1).

Size. Where the values are exact functions of the parameters (a first-order model solved afresh at each draw) the two counts agree: on an
AR(1) estimation with `smoother`, `forecast` and `moments_varendo` none of the 115 densities changes. They differ where two distinct draws
give values within `2*eps` (rare), and where identical draws do not give identical values: on `dennis_1_estim` (discretionary policy) the
correction of 1,590 of the 1,592 densities goes from Dynare's 1.0 to 1.34 (median 1.15) to pydyn's 4.5 or 5.7 (the two sets of 1,000
sub-draws of a chain with many rejections), so those bandwidths widen by 27% to 42% (`correction^(1/5)`, median 31%); the two parameter
densities do not change. Only the `density` fields change: means, medians, variances, HPD intervals and
deciles do not use the bandwidth. `replicate_dynare_bugs=True` (or `pydyn.posterior.RepeatedDraws(theta, replicate=True)` for
`pydyn.posterior.posterior_moments`) reproduces Dynare's rule. The warning fires when the two corrections differ for a density computed. The
MATLAB-callable `mh_optimal_bandwidth` (a `.mod` file calling it directly) keeps Dynare's rule: it receives the values only, not the draws
behind them.

`bandwidth=-2` (local bandwidths) is refused: in Dynare 7.2 that branch of `mh_optimal_bandwidth.m` refers to the undefined variable `n`
and stops with an error.

<a id="dynare-bug-planner-objective-order2-wyu-kron"></a>
#### Cross term of the order-2 planner objective (`planner-objective-order2-wyu-kron`)

At order 2, `evaluate_planner_objective.m` writes the conditional welfare as `Wbar + Wy*yhat + Wu*u + Wyu*kron(yhat,u) + ...`
and builds `Wyu = Uyy*kron(gu,gy) + Uy*gyu + beta*(Wyy*kron(Gu,Gy) + Wy*Gyu)`. `gyu` and `Gyu` (`ghxu`) have the layout
`kron(y,u)` (y slow), the two Kronecker products have `kron(u,y)` (u slow), so with several shocks and several predetermined
variables the cross terms of the conditional welfare are mixed up (with one shock or one predetermined variable the two layouts
coincide; the unconditional welfare does not use `Wyu`; found by JDyn). pydyn uses `kron(gy,gu)` and `kron(Gy,Gu)` (`Uyy` and `Wyy` are
symmetric); the corrected conditional welfare equals the discounted second-order pruned expectation of the utility from the
given initial state to round-off (`tests/test_wyu_kron.py`). `replicate_dynare_bugs=True` keeps Dynare's products. The warning
fires when the model has several shocks and several predetermined variables.

<a id="dynare-bug-planner-objective-det-shocks-empty-exo-simul"></a>
#### Initial shock of the planner objective with deterministic shocks (`planner-objective-det-shocks-empty-exo-simul`)

When the model has deterministic shocks (`shocks; var e; periods 1; values ...;`), `evaluate_planner_objective.m`'s
`get_initial_state` first tests `all(oo_.exo_simul(1,:)==0)` (to warn that simulated values are ignored) and only then builds the
first-period shock from `M_.det_shocks`. `oo_.exo_simul` is empty until some `stoch_simul` has run (afterwards it is a zero array), so
`osr` with a `planner_objective`, whose objective calls `evaluate_planner_objective` at every evaluation, stops in Octave with
"oo_(1,_): out of bound 0 (dimensions are 0x0)" when no `stoch_simul` precedes it (checked with Octave 8.4). pydyn goes on with
the deterministic shocks of period 1, which is exactly what the rest of `get_initial_state` computes (the exogenous steady state with
the shocks of period 1 written over it; other periods ignored with Dynare's message), and what Dynare gives when `oo_.exo_simul` is
non-empty. `replicate_dynare_bugs=True` stops at the `osr` statement with Dynare's message. A later `evaluate_planner_objective`
statement is not affected (the `stoch_simul` that `osr` ends with has filled `oo_.exo_simul`).

<a id="dynare-bug-osr-initial-check-vector-info"></a>
#### OSR's check of the initial values (`osr-initial-check-vector-info`)

`osr/run.m` evaluates the objective at the initial values of `osr_params` and calls `print_info` when `info~=0`. But
`osr.objective` returns `info` as a vector whose third element is 0 (it sets `info(4)`), and an `if` on a vector holds only when
every element is non-zero. So the branch never runs: when the model cannot be solved at the initial values, Dynare prints "OSR:
Initial value of the objective function: 1e+08", minimises the penalised objective (`osr.objective` keeps `exit_flag = 1`, so
csminwel goes on from `1e8 + info(4)`), and stops only in the final `stoch_simul` (checked with Octave 8.4; found by JDyn). pydyn
stops at the initial evaluation with `print_info`'s message, unless `noprint`. `replicate_dynare_bugs=True` runs as Octave does.

<a id="dynare-bug-aim-code-to-info"></a>
#### AIM failure codes (`aim-code-to-info`)

When AIM cannot solve the model (`aimcode` 2 to 5: too many or too few large roots, singular `q(:,right)`),
`AIM_first_order_solver.m` prints "Error in AIM: aimcode=..." and converts the code with `convertAimCodeToInfo(aimCode)`, but its
variable is `aimcode`: Octave stops with "'aimCode' undefined" (checked with Octave 8.4, in `stoch_simul` and at the first failed
evaluation of an estimation). pydyn returns the info code the function was written to return (102 to 105, `info(2) = 1e8`), so
`stoch_simul` stops with `get_error_message`'s text ("Aim: too few explosive roots: indeterminacy" ...) and an estimation penalises
the point, as Dynare does with the variable name corrected (checked against Octave with that one change, bit for bit).
`replicate_dynare_bugs=True` stops with Octave's error. Codes 35, 45 and 61 to 64 stop with "Error in AIM: aimcode=..." in both.

<a id="dynare-bug-posterior-draw-qz-retry"></a>
#### Retry of a posterior draw with a looser `qz_criterium` (`posterior-draw-qz-retry`)

`prior_posterior_statistics_core.m` (the posterior smoother, filter and forecasts over the MCMC draws) computes the decision rules at each
draw; when they fail the Blanchard-Kahn conditions (info 3 or 4) it loosens its local `qz_criterium` to `1 + (qz_criterium - 1) * 10` (kept
for the later draws; the comment speaks of big models whose conditions were checked on the restricted state space) and computes them
again, but that call is `compute_decision_rules(M_, opts_local, oo_)`: `oo_` in place of the decision rules and no steady state, so
Octave stops with "'endo_steady_state' undefined" at the first such draw (checked with Octave 8.4). pydyn does the retry: the draw is
smoothed with the looser criterium (and so are the later draws); if it fails again, Dynare's lines "One of the draws failed with the
error: ..." and `DsgeSmoother`'s message stop the run. Both outcomes match Octave 8.4 with line 233 given the steady state
(`oo_.dr, oo_.steady_state, oo_.exo_steady_state, oo_.exo_det_steady_state`), to the last bit in Octave mode. The library's
`posterior_smoother_statistics` and `posterior_forecast` do the same retry. With the default `lik_init=1` the criterium is `1-1e-6`
(`select_qz_criterium_value.m`), so the retry uses `1-1e-5`. `replicate_dynare_bugs=True` stops with Octave's error.

<a id="dynare-bug-estimation-init-logged-steady-state"></a>
#### Logged steady state at `calib_smoother`, `prior` and `dynare_estimation_init` (`estimation-init-logged-steady-state`)

`stoch_simul(loglinear)` stores the logs of the steady state in `oo_.steady_state` and sets `options_.logged_steady_state = 1`; the next
`stoch_simul` and `estimation` (`dynare_estimation.m`) undo it. `calib_smoother` (`evaluate_smoother.m`), `prior` (`cli/prior.m`) and a direct
call of `dynare_estimation_init` reach `dynare_estimation_init.m` without that step, so its `evaluate_steady_state` starts the steady-state
search from the logged values, and the flag stays set. A variable whose steady state is 1 starts from 0, where a model with `log(a)` cannot be
evaluated: Dynare then stops with "The steady state has NaNs or Inf." (after "dynare_estimation_init:: The steady state at the initial
parameters cannot be computed."); otherwise the search may still converge, to the steady state or within the solver's tolerance of it from
another starting point. pydyn undoes the logged steady state first, as `estimation` does. `replicate_dynare_bugs=True` keeps the logged values
as the starting point and the flag, as Dynare (checked against Octave 8.4: the same error, or the same steady state to the last bit).

<a id="dynare-bug-smoother-uncertainty-corr-me"></a>
#### Smoothed state uncertainty with correlated measurement errors (`smoother-uncertainty-corr-me`, noted only)

With correlated measurement errors and the univariate smoother (`kalman_algo` 2 or 4, or after a singular forecast-error covariance) `DsgeSmoother.m` adds the errors to the state
vector and cuts them out of its results, except `state_uncertainty0` and `alphahat0`: with `smoothed_state_uncertainty`, `store_smoother_results.m` stops with
"=: nonconformant arguments (op1 is 3x3, op2 is 5x5)" (checked with Octave 8.4). pydyn returns the uncertainty of the model's variables, in both modes.

Other Dynare behaviour that pydyn reproduces on purpose, without a switch (so without a warning), is listed with the module that does it (e.g.
`pydyn/posterior_moments.py`). One more: the pruned theoretical moments of `stoch_simul` assign into `oo_.gamma_y` cell by cell
(`disp_th_moments_pruned_state_space.m`), so cells a previous `stoch_simul` left beyond the ones they set survive (`pydyn/results_oo.py`).

<a id="dynare-bug-gsa-fit-at-mode-mixes-series"></a>
#### The fit of the observed series at the mode (`gsa-fit-at-mode-mixes-series`)

`sensitivity(rmse=1)` also computes the fit (RMSE and R2) at the posterior mode and mean. The forecasts come as a matrix (series, time) that is reshaped to
(time, series) without being transposed, so with two or more series the forecasts are attributed to the wrong series and dates. pydyn transposes;
`replicate_dynare_bugs=True` gives Dynare's numbers.

<a id="dynare-bug-gsa-first-likelihood-data"></a>
#### A second sensitivity command with other data (`gsa-first-likelihood-data`)

`evaluate_likelihood.m` keeps the first data set it reads (`persistent dataset_`), so the posterior kernel at the draws of a later command is that of the
first data. pydyn uses the data of the command; `replicate_dynare_bugs=True` keeps the first.

<a id="dynare-bug-gsa-loglinear-r2-levels"></a>
#### R2 with `loglinear` in the sensitivity analysis (`gsa-loglinear-r2-levels`)

The series are in logs and the steady state they are centred with is in levels, so the R2 is too high. pydyn centres with the logged steady state; `replicate_dynare_bugs=True` does as Dynare.

<a id="dynare-bug-gsa-screening-tex-names"></a>
#### TeX names in the screening charts (`gsa-screening-tex-names`)

`reduced_form_screening.m` looks up the TeX name of an estimated parameter by its number in `M_.params`, not by its position among the estimated ones: the bars
of the Morris charts carry other parameters' names. pydyn labels each bar with its own parameter; `replicate_dynare_bugs=True` reproduces Dynare.

<a id="dynare-bug-gsa-single-series-first-parameter"></a>
#### Trade-off figure with one observed series (`gsa-single-series-first-parameter`)

With one series `squeeze` returns a column, and the figure always shows the first parameter instead of the ones that matter for the fit. pydyn shows the
significant parameters; `replicate_dynare_bugs=True` shows Dynare's.

<a id="dynare-bug-gsa-reduced-form-needs-tex"></a>
#### Reduced-form analyses without `options_.TeX` (`gsa-reduced-form-needs-tex`)

Reduced-form mapping with `threshold_redform` and screening of reduced-form coefficients read TeX names that are only filled with `options_.TeX=1`, and stop
without it. pydyn runs them with plain names; `replicate_dynare_bugs=True` stops as Dynare.

<a id="dynare-bug-gsa-likelihood-only-stops"></a>
#### `rmse=1, lik_only=1` (`gsa-likelihood-only-stops`)

Dynare always stops: it plots an R2 that it has not computed (`'r2_MC' undefined`). pydyn runs, without that plot; `replicate_dynare_bugs=True` stops.

<a id="dynare-bug-gsa-screening-prior-file"></a>
#### `morris=1` with `neighborhood_width` (`gsa-screening-prior-file`)

The screening reads `<fname>_prior.mat`, and the sample of this run is in `<fname>_mc.mat`: Dynare stops (or reads the file of an earlier run). pydyn reads
the sample of the run; `replicate_dynare_bugs=True` reads `_prior.mat`.

<a id="dynare-bug-mom-j-test-includes-penalty"></a>
#### J test with a penalised estimator (`mom-j-test-includes-penalty`)

When the last weighting matrix is not the optimal one, `Jtest.m` evaluates the objective again with the optimal matrix and takes the value that was minimised,
which with `penalized_estimator` includes the distance of the parameters from their priors. pydyn takes the distance of the moments only; `replicate_dynare_bugs=True` reproduces Dynare.

<a id="dynare-bug-mom-smm-variance-factor"></a>
#### SMM's correction for simulation noise (`mom-smm-variance-factor`)

SMM compares data moments with moments of a simulation that is `tau = simulation_multiple` times as long as the data. Theory (Duffie and Singleton 1993;
Ruge-Murcia 2012, *Journal of Economic Dynamics and Control* 36): with `g_T = m_T - (1/(tau T)) sum m(theta)` the difference of the data and the simulated
moments, the two averages are independent, each with long-run covariance `S` per observation, so

<!-- derivation: the standard errors and the J statistic of SMM -->
    T Var(g_T) -> S + S/tau = (1 + 1/tau) S
    sqrt(T) (theta_hat - theta) -> N(0, (1 + 1/tau) (D'WD)^-1 D'W S W D (D'WD)^-1)
    W = S^-1:  J = T/(1 + 1/tau) g_T' S^-1 g_T -> chi2(moments - parameters)

(the minimisation removes `k = parameters` directions of `g_T`, whose covariance is `(1 + 1/tau) S / T`, so the quadratic form in `S^-1` has to be divided
by `1 + 1/tau`). So the variances carry the factor `1 + 1/tau` and the J statistic is divided by it. Dynare 7.2 stores the factor in
`options_mom_.mom.variance_correction_factor` and `standard_errors.m` looks for it in `options_mom_`: the standard errors are too small by
`sqrt(1 + 1/tau)`; had it been found, the line `T = T*factor` would have shrunk them further. `Jtest.m` multiplies by the factor, so the statistic is too
large by `(1 + 1/tau)^2`. A Monte Carlo of 500 data sets (two observed
series, two estimated parameters, five moments, so 3 degrees of freedom; `tau = 1`, `T = 8000`) gives the corrected statistic the mean 3.05 (standard error
0.11) and a rejection share of 0.050 at the 5% level. The estimates of the two parameters have the standard deviations 0.0136 and 0.0067; the mean standard
errors are 0.0136 and 0.0070 with the factor, 0.0096 and 0.0049 without it. In shorter samples (`T = 1000`) the mean of the statistic is below 3 (2.6 to 2.8).
pydyn applies the theory; `replicate_dynare_bugs=True` reproduces Dynare.

<a id="dynare-bug-mom-bounded-support-measurement-errors"></a>
#### `bounded_shock_support` and measurement errors (`mom-bounded-support-measurement-errors`)

`run.m` writes the lower cut twice for the measurement errors, so values above 2 stay. pydyn cuts both sides; `replicate_dynare_bugs=True` reproduces Dynare.

<a id="dynare-bug-mom-duplicate-irf-periods"></a>
#### A period given twice in `matched_irfs` (`mom-duplicate-irf-periods`)

`matched_irfs_blocks.m` means to check all the periods of a variable and shock, and checks the last entry only: `periods 1:2, 2:3` is accepted, and the later
value of period 2 silently replaces the earlier one. pydyn stops with Dynare's message; `replicate_dynare_bugs=True` accepts it.

<a id="dynare-bug-mom-irf-new-shocks-each-evaluation"></a>
#### IRF matching above order 1 (`mom-irf-new-shocks-each-evaluation`)

`irf.m` draws new shocks at every call, so the objective differs between two evaluations at the same parameters (order 2: 0.02337 and 0.02351), and the
optimiser and the sampler work on a noisy function. pydyn draws the shocks once, from a generator seeded with `options_.mom.seed` (as SMM does its own), and
uses them in every evaluation, for the final responses too. The estimates then differ from Dynare's, and no longer depend on rounding.
`replicate_dynare_bugs=True` draws anew as Dynare does.

<a id="dynare-bug-mom-irf-table-row-names"></a>
#### Row names of the table of matched responses (`mom-irf-table-row-names`)

The rows are named in the order of the `matched_irfs` entries, the numbers come by shock, observed variable and period. pydyn names each number;
`replicate_dynare_bugs=True` prints Dynare's table and warns. `oo_.mom` and `Results.matched_irfs_table()` are right in both.

<a id="dynare-bug-mom-jacobian-numerical-switch"></a>
#### `analytic_jacobian` when the steady state file changes estimated parameters (`mom-jacobian-numerical-switch`)

The analytic derivatives are then wrong, and `run.m` switches to numerical ones (`analytic_derivation_mode=-2`) only with `analytic_standard_errors`.
pydyn switches for `analytic_jacobian` too; `replicate_dynare_bugs=True` does not.

<a id="dynare-bug-mom-prior-restriction-warning"></a>
#### Warning about endogenous prior restrictions (`mom-prior-restriction-warning`)

The warning that they are ignored is meant for either kind and needs both (`&&`). pydyn warns for either; no numbers change.

<a id="dynare-bug-mom-order-3-stops"></a>
#### `method_of_moments` at order 3 (`mom-order-3-stops`)

`order=3` or `k_order_solver` always stops in Dynare (`options_mom_` has no field `verbosity`). pydyn runs; `replicate_dynare_bugs=True` stops with Dynare's message.

<a id="dynare-bug-mom-analytic-standard-errors-stop"></a>
#### `analytic_standard_errors` with a steady state file that changes parameters (`mom-analytic-standard-errors-stop`)

Dynare stops (`options_mom_` has no field `dynatol`). pydyn runs with numerical derivatives of the solution; `replicate_dynare_bugs=True` stops.

<a id="dynare-bug-mom-irf-file-other-folder"></a>
#### `irf_matching_file` in another folder (`mom-irf-file-other-folder`)

Dynare stops after the estimation, at `rmpath`. pydyn runs to the end; `replicate_dynare_bugs=True` stops there.

<a id="dynare-bug-mom-prior-restrictions-file"></a>
#### `<fname>_prior_restrictions.m` (`mom-prior-restrictions-file`)

The file is registered and never called, and under Octave its presence breaks the saving of the results. pydyn warns that it is not used and saves;
`replicate_dynare_bugs=True` stops at the save.

<a id="dynare-bug-mom-simplex-penalized"></a>
#### `mode_compute=13` with a penalised estimator (`mom-simplex-penalized`)

`mode_compute=13` is `lsqnonlin`, a least-squares method and not a simplex one, whatever the name of the bug says. It wants the same number of residuals at every point, and where the model cannot be solved `objective_function.m` returns those of the moments without
those of the penalty: Dynare stops ("nonconformant arguments"). pydyn returns all of them at the penalty value; `replicate_dynare_bugs=True` stops.

<a id="dynare-bug-mom-linear-higher-order-stops"></a>
#### A linear model above order 1 (`mom-linear-higher-order-stops`)

`method_of_moments` with `order=2` or 3 on a model whose Hessian is zero: the decision rules are those of order 1, but GMM and SMM go on to read the second-order
ones (`structure has no member 'ghxx'`, `'ghs2'`). pydyn runs GMM, SMM and IRF matching at order 1 and says so; `replicate_dynare_bugs=True` stops GMM and SMM as Dynare does
and runs IRF matching. At `order=3` Dynare stops earlier, for every method (`mom-order-3-stops`).

<a id="dynare-bug-ident-autocovariance-derivative-lag"></a>
#### Derivatives of autocovariances at order 3 (`ident-autocovariance-derivative-lag`)

`pruned_state_space_system.m` updates the covariance of the extended state before it differentiates the update, so its derivative is multiplied with the
covariance of the next lag (up to 54% off in `as2007`). Identification and the analytic derivatives of GMM. pydyn agrees with numerical derivatives;
`replicate_dynare_bugs=True` reproduces Dynare.

<a id="dynare-bug-ident-ghuss-derivative-permutation"></a>
#### Derivative of `ghuss` (`ident-ghuss-derivative-permutation`)

`get_perturbation_params_derivs.m` turns three indices of one term round instead of swapping two. pydyn agrees with numerical derivatives; `replicate_dynare_bugs=True` reproduces Dynare.

<a id="dynare-bug-ident-fourth-moments-last-shock"></a>
#### Fourth moments and the last shock parameter (`ident-fourth-moments-last-shock`)

At order 3 the derivative of the fourth moments of the shocks is taken for all shock parameters but the last (`<` for `<=`). `replicate_dynare_bugs=True` reproduces Dynare.

<a id="dynare-bug-ident-spectrum-shock-parameters"></a>
#### Spectrum and the shock parameters at order 3 (`ident-spectrum-shock-parameters`)

With `analytic_derivation_mode` 0 and -2 the spectrum criterion lets the standard deviations and correlations move the covariance of the innovations only; at
order 3 the decision rules move as well. `replicate_dynare_bugs=True` reproduces Dynare.

<a id="dynare-bug-ident-dynamic-rank-third-derivatives"></a>
#### Rank test on the dynamic model at order 3 (`ident-dynamic-rank-third-derivatives`)

`get_jacobians.m` puts the derivatives of the second derivatives where those of the third belong. `replicate_dynare_bugs=True` reproduces Dynare.

<a id="dynare-bug-ident-spectrum-rank-rounding"></a>
#### Rank of the spectrum criterion (`ident-spectrum-rank-rounding`)

The criterion is the sum over the frequencies of `dOmega'*dOmega`, and its rank is taken with a tolerance that ignores the rounding of that sum: rounding error
counts as identified parameters (a model that identifies 1 parameter gives 3 with `grid_nbr=5000`, 1 with 100). All orders. pydyn takes the rank from the
derivatives at all the frequencies stacked (`K'K` is the same matrix, and the rounding in `K` is that of the derivatives), with the tolerance Dynare uses for a
Jacobian (`max(size)*eps(norm)`, or `tol_rank` if set). Only where the two ranks differ does anything change, and `dSPECTRUM` itself is Dynare's. With
numerical derivatives (`analytic_derivation_mode` -1, -2) Dynare's test stands, since their rounding error is far above the tolerance of a stacked matrix.
`replicate_dynare_bugs=True` reproduces Dynare.

<a id="dynare-bug-ident-prior-mc-one-observable"></a>
#### `prior_mc` with one observed variable (`ident-prior-mc-one-observable`)

Dynare stops ("MOMENTS(4): out of bound 3"). pydyn runs; `replicate_dynare_bugs=True` stops.

<a id="dynare-bug-ident-one-endogenous"></a>
#### Analytic derivatives with one endogenous variable (`ident-one-endogenous`)

`legacy_dynamic_g1.m` puts `find(M_.lead_lag_incidence')'` next to the columns of the shocks. With one endogenous variable it is a column and Dynare stops
("horizontal dimensions mismatch"): `identification`, `estimation(analytic_derivation)`, `method_of_moments(analytic_standard_errors)` and the other users of the
analytic derivatives. pydyn runs; `replicate_dynare_bugs=True` stops.

<a id="dynare-bug-ident-prior-mc-one-row-stop"></a>
#### `prior_mc` with one derivative (`ident-prior-mc-one-row-stop`)

Where one row of derivatives is non-zero and there is one parameter to differentiate, `vnorm` of the 1x1 block stops ("idx(1): out of bound 0"). pydyn runs;
`replicate_dynare_bugs=True` stops.

<a id="dynare-bug-ident-prior-mc-one-row-norm"></a>
#### `prior_mc` with one non-zero row of derivatives (`ident-prior-mc-one-row-norm`)

With one row and several parameters, `vnorm` runs along the row: `si_dDYNAMICnorm`, `si_dREDUCEDFORMnorm` (and `si_dMOMENTSnorm`) give each parameter the norm over
all of them. pydyn takes the norm of each column, as `analysis.m` does at a single point; `replicate_dynare_bugs=True` reproduces Dynare.

<a id="dynare-bug-bvar-irf-impact-not-transposed"></a>
#### BVAR impulse responses with Cholesky identification (`bvar-irf-impact-not-transposed`)

`irf.m` carries the rows of its first response forward, so a row must be the response of all the variables to one shock: a column of the lower Cholesky factor.
It starts from the factor itself, and all responses after the first period are wrong. pydyn starts from the transpose, so that the responses are the powers of the
companion matrix applied to the impact matrix. `SquareRoot` is symmetric and not affected. The figures and `sampled_irfs` are then indexed (shock, variable,
period). `replicate_dynare_bugs=True` reproduces Dynare.

<a id="dynare-bug-bvar-irf-fields-swapped"></a>
#### Names of the BVAR impulse responses (`bvar-irf-fields-swapped`)

`oo_.bvar.irf.<stat>.<variable>.<shock>` holds the response of the second name to the first. pydyn stores the response of `<variable>` to `<shock>`;
`replicate_dynare_bugs=True` reproduces Dynare. (At the impact period Dynare's two mistakes cancel, so correct this one together with the previous one.)

<a id="dynare-bug-bvar-prefilter-realized-values"></a>
#### `bvar_forecast` with `prefilter` (`bvar-prefilter-realized-values`)

The forecasts are of demeaned series and the data after the sample are left in levels, so the RMSE is wrong. pydyn takes the same mean off both (also in
`forecast_data.realized_val` of `bvar.toolbox`); `replicate_dynare_bugs=True` reproduces Dynare.

<a id="dynare-bug-bvar-one-draw-too-many"></a>
#### Number of draws of `bvar_forecast` (`bvar-one-draw-too-many`)

It makes `bvar_replic + 1` draws and picks the bounds as if there were `bvar_replic`. pydyn makes `bvar_replic`; `replicate_dynare_bugs=True` one more.

<a id="dynare-bug-bvar-explosive-share-percent"></a>
#### Share of explosive draws (`bvar-explosive-share-percent`)

A fraction is printed and called percent. pydyn prints the percentage; `replicate_dynare_bugs=True` the fraction.

<a id="dynare-bug-bvar-one-period-forecast"></a>
#### `bvar_forecast` with `forecast=1` (`bvar-one-period-forecast`)

Mean, median and variance are not taken over the draws: every draw is returned. pydyn takes them; `replicate_dynare_bugs=True` reproduces Dynare.

<a id="dynare-bug-bvar-first-obs-needed"></a>
#### BVAR without `first_obs` (`bvar-first-obs-needed`)

Every command stops, since the default of `options_.first_obs` is NaN. pydyn starts at the first observation; `replicate_dynare_bugs=True` stops.

<a id="dynare-bug-bvar-one-dummy-block"></a>
#### One variable, one lag, `bvar_prior_omega=0` (`bvar-one-dummy-block`)

`varprior` stops on the size of its single block of dummy observations. pydyn runs; `replicate_dynare_bugs=True` stops.

### Semi-structural tools

These warn once per run of the `.mod` file; calls made afterwards from Python on the same workspace belong to that run. Details of the tools: [docs/SEMI_STRUCTURAL.md](docs/SEMI_STRUCTURAL.md).

<a id="dynare-bug-surgibbs-wishart-scale"></a>
#### `surgibbs`: scale of the inverse Wishart draw (`surgibbs-wishart-scale`)

`surgibbs.m` draws `Sigma` with the scale `inv(resid'*resid/nobs)` where `inv(resid'*resid)` is needed, so the posterior standard deviations are too small, by up to
`sqrt(nobs)` times (5.6 to 10 times with 100 observations). pydyn divides once; `replicate_dynare_bugs=True` reproduces Dynare.

<a id="dynare-bug-sur-standard-errors"></a>
#### Standard errors of `sur` (`sur-standard-errors`)

Dynare uses `s2*inv(X'X)` with one pooled `s2`, the formula of an unweighted regression (.040, .031, .031 where GLS gives .012, .023, .020). pydyn returns
`sqrt(diag(inv(X'(vcv^-1 (x) I)X)))` at the covariance of the last iteration, and the t statistics with it; `replicate_dynare_bugs=True` reproduces Dynare. With one equation the two
formulas are the same and nothing is said.

<a id="dynare-bug-sur-durbin-watson"></a>
#### Durbin-Watson statistic of `sur` (`sur-durbin-watson`)

Dynare takes the differences of the first equation's residuals only, over the sum of squares of all equations (1.71 where the equations have 2.98 and 3.06). pydyn takes
the differences within every equation; `replicate_dynare_bugs=True` reproduces Dynare. With one equation the two are the same.

<a id="dynare-bug-ols-term-sign-dropped"></a>
#### A subtracted term without a parameter (`ols-term-sign-dropped`)

In `- diff(z)`, `- log(z)` or `- z/2` on the right-hand side the term is moved to the left-hand side without its minus sign (with `g*x - diff(z)` and a true `g` of 2
the estimate is 2.028). All the estimators. pydyn keeps the sign; `replicate_dynare_bugs=True` reproduces Dynare.

<a id="dynare-bug-contributions-parameter-names"></a>
#### `plot_contributions`: parameters called `b`, `e`, `i`, `j` (`contributions-parameter-names`)

The function uses these names itself and overwrites the parameters: the figure is wrong, with no error (a contribution of 13.8 instead of -0.26). pydyn uses the
parameters; `replicate_dynare_bugs=True` reproduces Dynare, and also warns with the names concerned.

<a id="dynare-bug-surgibbs-tags-ignored"></a>
#### `surgibbs` with a model name ignores the equation tags (`surgibbs-tags-ignored`)

All equations of the model are estimated, and a tag that does not exist passes. pydyn estimates the equations asked for; `replicate_dynare_bugs=True` reproduces Dynare.
Nothing is said when the tags list all the equations in their order.

<a id="dynare-bug-surgibbs-sigma-not-stored"></a>
#### `surgibbs` does not store `M_.Sigma_e` (`surgibbs-sigma-not-stored`)

The covariance of the residuals is computed and dropped. pydyn stores it; `replicate_dynare_bugs=True` leaves `M_.Sigma_e` unchanged. An equation without a
residual has no place in `Sigma_e`: the matrix is then left as it is in both modes.

<a id="dynare-bug-dyn-ols-update-params"></a>
#### `dyn_ols` with `update_params = false` (`dyn-ols-update-params`)

The parameters of the model change all the same. pydyn leaves them (the estimates are in `oo_.ols`); `replicate_dynare_bugs=True` reproduces Dynare.

<a id="dynare-bug-gibbs-density-unsorted"></a>
#### Bandwidth of the posterior densities of the Gibbs samplers (`gibbs-density-unsorted`)

The correction for repeated draws of `mh_optimal_bandwidth.m` expects sorted draws and gets them as sampled (0.444 where the sorted draws give 0.305). `olsgibbs`,
`surgibbs`. pydyn sorts them; `replicate_dynare_bugs=True` reproduces Dynare. The warning fires when the two bandwidths differ.

<a id="dynare-bug-evaluate-lags-cut"></a>
#### `equation.evaluate` cuts lags and leads at the ends of the range (`evaluate-lags-cut`)

The first periods of the requested range are NaN although the data hold the lags (the last ones with leads). pydyn takes them from the data;
`replicate_dynare_bugs=True` reproduces Dynare.

<a id="dynare-bug-residual-removed-as-text"></a>
#### Removal of a residual by its text (`residual-removed-as-text`)

`cherrypick` and `equation.evaluate` take an estimation-only residual out of an equation as a piece of text, also inside longer names: removing `ex` turns
`b*ex1+u+ex` into `b*1+u+`. pydyn removes the whole name only (and writes 0 where it is a factor or an argument); `replicate_dynare_bugs=True` reproduces Dynare. The warning fires when
the two results differ.

<a id="dynare-bug-aggregate-loses-tags"></a>
#### `aggregate` loses equation tags (`aggregate-loses-tags`)

When the equation's name holds a `:` or another non-word character, or there is no name, the whole tag line is replaced: `[name='eq:x', foo='bar']` becomes
`[name='x']`. pydyn replaces the name only; `replicate_dynare_bugs=True` reproduces Dynare.

<a id="dynare-bug-ols-param-names-unchecked"></a>
#### Unknown parameter names in `param_names` (`ols-param-names-unchecked`)

With one list of names per equation (`{{'c','nope'}}`), Dynare accepts an unknown name as soon as another name of the list is found. pydyn stops with Dynare's
message ("parameters specified in param_names (...) were not found"); `replicate_dynare_bugs=True` goes on.

<a id="dynare-bug-surgibbs-five-arguments"></a>
#### `surgibbs` with five arguments (`surgibbs-five-arguments`)

The documented call stops with `'thin' undefined`. pydyn runs it with `thin = 1`; `replicate_dynare_bugs=True` stops.

<a id="dynare-bug-pooled-ols-no-common"></a>
#### `pooled_ols` without common parameters (`pooled-ols-no-common`)

It announces OLS and stops in its call of `dyn_ols`. pydyn estimates equation by equation; `replicate_dynare_bugs=True` stops.

<a id="dynare-bug-contributions-lead-message"></a>
#### `plot_contributions` on an equation with a lead (`contributions-lead-message`)

Dynare means to say that leads are not allowed, and the message itself stops with `'lineno' undefined`. pydyn stops with the intended message in both modes; with
`replicate_dynare_bugs=True` it adds what Dynare shows.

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

## Installation

Python 3.11 or newer, numpy 2.0+, scipy 1.13+ (matplotlib 3.8+ optional, for figures):

```sh
pip install .                                  # or: pip install -e .
korder/build.sh /path/to/dynare-7.2           # optional: orders 2 and above (Dynare's C++ and Fortran k-order code; g++, gfortran)
msbvar/build.sh /path/to/dynare-7.2           # optional: the ms_* commands (Dynare's MS-SBVAR programs; gcc, g++, Boost headers)
tools/build_ckernels.sh                        # optional: the compiled kernels (otherwise built on first use)
export DYNARE_PREPROCESSOR=/path/to/dynare-preprocessor
```

The Dynare 7.2 preprocessor binary is required (pydyn reads its JSON output). The k-order library
is looked up next to the installed package, at `$PYDYN_KORDER_LIB`, or in the source tree's
`korder/`.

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
`pydyn.second_order.second_order(model)` (the Dynare path), `pydyn.k_order(model, order=2)` (the library), and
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
  `pydyn.OccbinEstimation` and `pydyn.occbin_filter.occbin_smoother`. Not implemented for OccBin:
  Dynare's particle filter options and the diffuse filter; missing data in the OccBin filters is
  not validated. (For models with a bound solved with `obc_method='news'` pydyn has its own particle and ensemble Kalman
  filters: `docs/OBC_PARTICLE.md`, `docs/OBC_ENKF.md`.) (OccBin forecasts are implemented: see "Validation".)
- `shocks(surprise, overwrite)`: the preprocessor's JSON does not record `overwrite` for surprise
  blocks, so pydyn reads it from the macro-expanded source; where it cannot be read there, several surprise blocks are
  merged (with a warning).
- OccBin regime matrices are evaluated at the exogenous steady state; Dynare uses zero. The two
  differ only for models with a non-zero exogenous steady state ([bug `occbin-zero-exogenous`](#dynare-bug-occbin-zero-exogenous)).
- The k-order library keeps process-wide state. Calls are serialised with a lock, and a call in a
  forked child process after the parent used the library raises an error: use the `spawn` start
  method for multiprocessing.
- The 7.2 preprocessor writes invalid JSON for some statements. The loader repairs `matched_irfs`
  and `estimated_params_bounds`; files using `model_comparison` or `colormap=` still fail to load.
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
