# Performance work (December 2026)

Record of the speed work merged in PRs #25 and #26: what changed, why the results are unchanged, what it bought, and what is left. Measurements are from a 2-core container (numpy 2.5.3 with OpenBLAS 0.3.34, scipy 1.18.1, Python 3.13).

## Headline numbers

| Measure | Before | After PR #25 | After PR #26 |
|---|---|---|---|
| Acceptance sweep, compute time (472 files timed throughout) | 1,730 s | 391 s | 380 s |
| Acceptance sweep, compute time (494 files incl. newly unblocked) | — | 718 s | 495 s |
| Median file in the sweep | 0.148 s | 0.102 s | 0.10 s |
| `import pydyn` | 0.61 s | 0.43 s | 0.43 s |
| Test suite (`pytest tests`) | ~13 min | 8.7 min | 9.8 min (17 more tests, heavier ones) |

**Slowest files before and after:**

| File | Before | After |
|---|---|---|
| observation_trends MCMC (3 files) | 170–184 s each | 8–9 s |
| `conditional_variance_decomposition/example1` | 141 s* | 7 s |
| `estimation/TaRB/fs2000_tarb` | 101 s | 17–19 s |
| `forecast/forecast_test_AR1_varexo_det_order_2` | 98 s* | 38 s |
| `filter_step_ahead/fs2000_filter_step_ahead_bayesian` | 65 s | 10 s |
| `estimation/conditional-likelihood/1/fs2000_estimation_exact` | 55 s | 8 s |
| `smoother2histval/fs2000_smooth` | 50 s | 12 s |
| `fs2000/fs2000_missing_data` | 46 s | 6 s |
| `moments/example1_bp_test` | 42 s | 8 s |
| `arima/mod1c`, `mod1a` | 32 s | 2 s |
| `estimation/conditional-likelihood/1/fs2000_estimation_conditional` | 23 s | 5 s |
| `fs2000/fs2000a` (MCMC) | 29 s | 5 s |

\* First timed in the sweep after PR #25: before PRs #23/#24 these files were refused.

Acceptance verdicts are identical before and after both PRs (all 846 test ids, details included).

## Round of 24 December 2026: another order of the sums (default mode)

From this round on the default mode may differ from the definition in the last digits; Octave mode may not, and keeps every bit. A path that
changes digits stands behind `reflapack.regroup()` (`PYDYN_REGROUP=0`: the former order). It must be the same method with the same stopping
rules, as accurate as before against a higher-precision calculation, and save about 15 % of a realistic run.

| Area | What changed | Example, processor time |
|---|---|---|
| Kalman filter, smoother, diffuse start | state columns only, Cholesky inverse, update as W'W; the plain likelihood in two compiled calls | Smets-Wouters 2.1 -> 1.0 ms, fs2000 0.44 -> 0.16 ms, small unit-root model 1.0 -> 0.17 ms per likelihood |
| Simulations, orders 2 and 3 | symmetric products formed once, blocks of periods | order 3, IRFs with 500 replications 23 -> 1.1 s |
| Stacked systems (perfect foresight, extended path) | sparse LU with one order for all periods, pivots kept while they pass UMFPACK's test | `ep/hybrid/rs` 37 -> 8 s |
| Cycle and logarithmic reduction | in C, without the zero columns and rows | `walsh` 20 -> 12 s |
| OccBin | solver, both filters and the smoother in C | NKM: piecewise Kalman filter 170 -> 2.6 ms |
| Models with a bound: particle and ensemble filters, news shocks, cubature | in C, all particles or points at once | particle filter, order 2, NKM 5.7 -> 1.2 s |
| Nonlinear filters, orders 2, 3 and above (`_pfold.py`) | symmetric products formed once, zero columns left out, one matrix product per block of particles; the conditional filter's proposal in C | 14 equations, 8 states, 5 shocks, 100 periods, 5,000 particles, `sis`: order 3 4.7 -> 0.28 s, order 2 0.25 -> 0.13 s |
| Models solved block by block | a compiled block function whose result holds NaN is no longer run again by the interpreter (same bits, both modes) | `lola_solve_one_boundary_mfs1` 59 -> 16 s |
| k-order library | OpenBLAS in the default mode | order 3, 36 equations 0.47 -> 0.25 s |

Accuracy, and the runs that end elsewhere because of the last digit:
- **Optimisers on rough objectives:** `fs2000_3` and `fs2000_10` stop at points that depend on the last bit of the start, in the old order as in
  the new one (60 and 15 starts: same spread).
- **OccBin, two constraints (`dynrbc`), piecewise Kalman filter:** in about 65 % of the evaluations another regime history is reported than
  before. Both pass OccBin's test and have the same likelihood; the old order changed as often when the parameters moved by one unit in the
  last place. This concerns vulnerable models only: `docs/OCCBIN_REGIMES.md`.
- **Left alone:** the spectrum loop of `identification` (its rank decisions would hang on the last digits).

## Round of 30 December 2026: a user's model with 115 variables

From a user's profile (115 variables, 52 states, 23 shocks, 19 series with gaps). Their files were not available; measured on a stand-in: Smets-Wouters with the lower bound, a
financial block and 80 more variables (119 variables, 56 states, 10 shocks, 10 series), "scaled": two variables in units 100,000 times smaller. Milliseconds of
processor time per likelihood or solution, medians, one core.

| Case | Before | After | How |
|---|---|---|---|
| ensemble filter, scaled model, 119 / 39 variables | 467 / 220 | 94 / 40 | the compiled code no longer declines models with large coefficients |
| piecewise Kalman filter, 119 variables; the same with a lift-off threshold | 22.7; 22.0 | 22.3; 20.8 | matrix products in the rules of the regimes; one rule 149 to 107 microseconds, so the gain grows with the number of rules per evaluation (26 here, 136 in the user's model) |
| the same with `use_updated_regime = false`, `use_relaxation`, `guess_regime` (39 variables) | 68-74 | 5-6 | compiled |
| a regime guess whose rules explode (one simulation, 115 variables) | 8,320 | 28 | `max_rule_size`, docs/OBC_ESTIMATION.md |
| order 2, 119 variables, 56 states (`stoch_simul(order=2)`, `second_order`) | 129 | 15 | matrix products (`pydyn/third_order.py`) from 12 states on; docs/SECOND_ORDER_NOTES.md |

**Which code ran.** `OccbinEstimation.last_route`, and `route` of a filter's result: `compiled`, `compiled (1 of 120 periods in Python)` or `Python: <the reason>`.
Where an option or the model keeps a filter from its compiled code, one `pydyn.SlowRouteWarning` per model says so and why.

**`fast_kalman_filter` brings no speed.** The Chandrasekhar recursions are compiled too, but the ordinary filter was faster in three of four cases tried and 7% slower in the fourth (complete data, 110
quarters): 0.61 against 0.83 ms (39 variables, 3 series), 0.78 against 1.42 (39, 10), 3.24 against 3.03 (119, 3), 3.75 against 4.61 (119, 10). With gaps in the data it has no effect: the
ordinary filter runs, as in Dynare. pydyn says either once.

### Which BLAS kernels and threads numpy uses

numpy brings its own OpenBLAS, which chooses its kernels for the processor when it is loaded, and by default as many threads as there are cores. Two environment
variables, read at that moment, change this: `OPENBLAS_CORETYPE` and `OPENBLAS_NUM_THREADS`. A container or a server can set them for all programs. To see what is in force
(`pip install threadpoolctl`):

```python
import numpy, threadpoolctl
for lib in threadpoolctl.threadpool_info():
    print(lib["internal_api"], lib.get("architecture"), lib["num_threads"])      # openblas SkylakeX 1
```

`SkylakeX` (and `Cooperlake`, `SapphireRapids`) are kernels for AVX-512, `Haswell` and `Zen` for AVX2. A processor with AVX-512 on which `Haswell` appears runs older kernels than
it could: unset `OPENBLAS_CORETYPE`. Measured here, `SkylakeX` against `Haswell`: ensemble filter 41 against 48 ms (39 variables) and 100 against 112 (119), piecewise Kalman filter
23 against 26 (119) and equal (39). Log likelihoods move by 1e-9 to 2e-8. pydyn's own kernels choose AVX-512 or AVX2 by themselves.

**Set `OPENBLAS_NUM_THREADS=1` for estimation.** The matrices are small, and two threads cost more than they bring: the user's ensemble filter 354 ms against 216; here (elapsed time,
119 variables) the ensemble filter 441 against 102 and the piecewise Kalman filter 32 against 25. Use the cores for the chains (`parallel_workers`) instead.

## Round of 30 December 2026: samplers and estimation options

Smets-Wouters 2007 (40 variables, 7 shocks, 7 series, 230 quarters), default mode, one core, on a shared machine. Every option of `estimation` was compared
with the ordinary likelihood (1.0 ms).

| Option | Before | After | How |
|---|---|---|---|
| `kalman_algo=5`, three skewed shocks | 1,400 ms per likelihood | 110 | in the space of the states: `docs/SKEWED_SHOCKS.md`, "Accuracy and speed" |
| the same, all seven skewed | 37 s | 0.17 s | |
| its smoother, 80 quarters | 10.2 s | 0.34 s | one gradient for each set of dimensions kept, through the states |
| `fast_kalman_filter` | 6.5 ms | 1.7 | compiled (it was the slowest of the normal filters; the ordinary filter is still as fast or faster, see above) |
| `heteroskedastic_filter` | 7.4 ms | 1.4 | one product for each set of variances; smoother compiled, 24 -> 5 ms |
| online sampler, order 1 | 3.7 s (1,000 particles, 3 periods) | 2.4 | the solver of the estimation, only the rows that are read |
| slice sampler | | -10 to -13 % evaluations | the value at the current point is kept (same draws) |
| ensemble filter, order 2, 400 / 1,000 members | 370 / 770 ms | 190 / 400 | only the states and the observed variables are carried |
| `smoothed_state_uncertainty`, `filter_covariance` | five copies of all draws | one, on disk above 1 GB | 2.9 MB per draw here: the default 1,200 draws needed about 17 GB |

`dime_mcmc`, `hssmc` and `online` (order 1) evaluate the points of a step in forked processes: automatic from 5,000 evaluations, `parallel_workers=1` for none. The draws
and the state of the generators afterwards are those of the serial run (`tests/test_parallel_points.py`): where the random numbers of a step depend on whether
the step before had a solution, pydyn draws ahead as if it had, and goes back when it had not (`pydyn/_parallel.py`, `speculate`).

What changed in the numbers of the default mode: `kalman_algo=5` where the covariance matrix of the variables is singular (0.04 log points on this model; the old
numbers were wrong, see there); all else in the last digits (relative 1e-9 or less; the heteroskedastic smoother 1e-7, where the old order had the larger error against
80-bit arithmetic).
## Round of 30 December 2026: semi-structural tools, user functions, discretionary policy, block models

No result changes in either mode. CPU seconds, default mode.

| Area | What changed | Example |
|---|---|---|
| `options_` looked at before every command called from MATLAB code (user functions per draw, parameter sweeps) | the leaves are compared in C and only the written ones are copied (`results._Snapshot`) | `prior_posterior_function` 4.0 -> 2.1 s; 300 x `stoch_simul` on Smets-Wouters 0.81 -> 0.68 s |
| `discretionary_policy` | the fixed-point loop in C with the same products, solves and inverses; 8 equations 0.34 -> 0.15 ms a solution, 40 equations 4.8 -> 2.9 ms | `dennis_1_estim` 5.3 -> 3.4 s |
| Block-decomposed perfect foresight | the stacked Jacobian without a `coo_matrix` every period; lighter `sparse()` | `lola_solve_one_boundary_mfs1` to `mfs3`: 17 / 15 / 12 -> 14 / 11 / 7 s |
| `surgibbs` | symmetrisation before `chol` without two `np.triu` | 20,000 draws 1.3 -> 1.0 s |
## Round of 29 December 2026: toolkits on medium-sized models (default mode)

Dynare's test files are small; these gains show on models of 30 to 120 variables. Octave mode keeps every bit. Times are CPU seconds of a whole run on one
core (`audit/perfB/bench.py`), measured with other work on the machine.

| Area | What changed | Example |
|---|---|---|
| k-order solution, orders 2 and 3 (GMM, SMM, `stoch_simul`, identification, particle filters) | `pydyn/third_order.py`: the same equations by matrix products, sparse contractions in C and doubling for the Sylvester equations, in place of the C++ library, which still runs where this gives no answer | one solution at order 3: 28 equations, 11 states 0.094 -> 0.015 s; 121 equations 23 -> 2.6 s |
| `identification`, collinearity | multiple cosines of all parameters and pairs from two QR decompositions; one least-squares problem each only where the condition number is above 1e8; one singular value decomposition per check | Smets-Wouters, 36 parameters: one point 8.1 -> 1.1 s and 1.4 -> 0.14 GB, 100 prior draws: more than 150 -> 12 s |
| Parameter derivatives of the pruned moments, orders 2 and 3 (identification, GMM with `analytic_jacobian`) | the derivatives go on the imaginary axis through the small tensor equations of `pruned_moments.py`; the stacked state space (1,606 states at order 3 for 11 states of the model) is not solved | order 3, 28 equations, 12 parameters: 80 -> 8 s, 3.7 -> 2.4 GB |
| `identification`, spectrum at orders 2 and 3 | one Schur form for all frequencies | order 2, 28 equations, 2,501 frequencies: 8 -> 3 s |
| First-order parameter derivatives, more than 1,000 unknowns | Schur form in place of a Kronecker product | 90 equations, 35 states: 0.5 -> 0.015 s for each point |
| Heterogeneous agents | the time iteration on all cores (the same bits, both modes) | 30,000 grid points: 30 of 34 s are shared out |
| Steady states with helper functions or a `_steadystate.m` file | the block runs as one compiled code; the folder is listed and the files are parsed again only when they change (both modes) | 0.2 to 0.3 ms less for each evaluation |

Differences from the former results: about 1e-15 relative, except the k-order solution (up to 1e-10; 1e-8 at order 3 of the 121-equation model, whose
first-order solution is that ill-conditioned: both solutions leave the same residuals) and `ghs2` of `risky_ss/jermann98` (4e-4: there the C++ library is the
inaccurate one, Dynare's own `dyn_second_order_solver.m` agrees with the new number to 1e-8).

## Principle: bit for bit, or behind an option

Every Dynare-default result is unchanged **bit for bit**: the compiled code reproduces the Python code exactly, and the algorithmic shortcuts that are on by default are exact. The one shortcut that changes results (`heteroskedastic_steady_state_gain`) is opt-in.

This is a stronger requirement than "accurate to 1e-12", for a reason found the hard way. The first compiled Kalman filter was a plain C loop accurate to 1e-12. It broke three Octave comparisons the Python code passed:
- a newrat optimiser end point (0.0021 posterior s.d. against the test's 0.002 limit, reached by another path);
- a 40-draw Metropolis–Hastings run whose proposal comes from a finite-difference Hessian (modified harmonic mean off by 0.5);
- a figure built on that run.

numpy and Octave both evaluate the products with BLAS `gemm`/`gemv`, so their rounding noise is largely the same. Finite-difference Hessians, optimiser paths and short MCMC chains amplify noise that is not shared. Independent rounding, even at 1e-12, is enough to move them.

## How the kernels stay exact

`pydyn/_ckernels/kalman.c`, loaded with ctypes by `pydyn/_ckernel.py`:

- **Same BLAS, same calls.** Every matrix product calls the CBLAS functions of numpy's own OpenBLAS (`scipy_cblas_dgemm64_` etc., found in `numpy.libs`). `np_matmul` in the C file reproduces numpy's matmul dispatch:
  - `dot` for a scalar output;
  - a plain loop for degenerate inner dimensions;
  - `gemv` for matrix × vector, with numpy's order and transpose flags;
  - `gemm` otherwise.

  `pydyn_test_matmul` exposes it so the tests can check it against `@`.
- **`inv` and `det` as in `numpy.linalg`.**
  - `inv`: `dgesv` of the column-major copy against the identity.
  - `det`: `dgetrf`, then `sign * exp(Σ log|u_ii|)`, with glibc's `log`/`exp`.
- **Logs taken by numpy.** numpy's `log` differs from glibc's in about 1 case in 6,000, so the filter returns determinants and Python takes the logs.
- **No fused multiply-adds:** the library is built with `-ffp-contract=off`.
- **Memory layout counts.** numpy chooses its BLAS call from the operand's layout (C or Fortran order, transposed views). The kernels take decision-rule matrices as the views numpy multiplies by (pointer and strides). The reference code fixes the layout of its temporaries; for example, `simulate_batch` keeps its state vectors C-contiguous, because fancy indexing returned Fortran order with several paths. Caches copy with `copy(order="K")`.
- **Rare branches stay in Python.** Branches such as the forecast-error covariance's correlation-matrix fallback are reported back (status 3) and rerun in Python.
- **Verified exactly.** `tests/test_ckernels.py` asserts exact equality (`assert_array_equal`), including near-singular and stochastically singular systems, missing data, variance paths, and C, Fortran and strided layouts.

**Build and fallback.**
- The library is built on first use with the system C compiler into `~/.cache/pydyn` (or `$PYDYN_CACHE`), under a name that hashes the source and flags. `tools/build_ckernels.sh` builds it ahead of time.
- Without a compiler, or with a numpy that doesn't ship OpenBLAS (macOS Accelerate builds, conda MKL), pydyn runs the Python code, which gives the same results.
- `PYDYN_CKERNEL=0` forces Python; `PYDYN_CKERNEL=1` makes a missing kernel an error.

## What changed

### PR #25: compiled kernels and batching

| Change | Where | Effect |
|---|---|---|
| Kalman filter recursion, incl. missing observations and the steady-state gain switch | `kalman.kalman_filter` | 6–35× per likelihood (n = 6–40 states) |
| Stationary phase of the multivariate smoother (forward and backward, aK/PK/V) | `smoother._smoother_multivariate` | 10–45× |
| Order-1 simulation | `simulate.simulate_batch` | 1e6 periods: 30 s → 0.5 s |
| Baxter–King filter loop | `moments.baxter_king_filter` | 7 s → ~0 on 1e6 periods |
| Conditional-likelihood loop | `Estimation._conditional_minus_loglik` | 20 s → 6 s per file |
| Batched generalised IRFs: replications share each step's products, no `np.kron` | `simulate.irf` | ~100× at orders 2–3 |
| pm3 posterior moments for all periods and variables at once (`posterior_moments_batch`; rows sorted and reduced along a contiguous axis, so the pairwise sums equal the 1-D ones) | `results_est._pm3_struct`, `posterior_moments._stats` | 270,000 calls → a few vectorised ones |
| `scipy.stats` imported lazily | `_lazy.py` | 0.3 s off `import pydyn` |

### PR #26: algorithmic changes

- **`steady_state_reuse`** (estimation; pydyn extension; default on; exact).
  - **Why it is exact.** The steady state is a pure function of the parameters: pydyn solves it from the fixed initval guess, and its random restarts use a freshly seeded generator.
  - **What is reused.** When only shock or measurement-error standard deviations and correlations move (they are not model parameters), the steady state and the first-order solution are reused. When only parameters the steady state doesn't read move, the steady state alone is reused. "Reads" means the static model (including the residual check and auxiliary variables) and a `steady_state_model` block calling only built-ins.
  - **When it is off.** The steady-state-only reuse is off with a `.m` steady-state file, external functions and Ramsey models. All reuse is off with `.m` files using random numbers, persistent variables or file I/O, and with Python `steady_state_fn` or model functions.
  - **Schur cache.** The last few Schur decompositions are cached, keyed on the exact bytes of the matrix.
  - **Switching it off.** `steady_state_reuse=False` on `Estimation` or `pydyn.dynare()` recomputes at every evaluation, as Dynare does.
  - **Gain.** About 10–25% on mode finding with the Hessian. Most of it comes from finite-difference steps on variance parameters. In linearised models, parameters such as Taylor-rule coefficients still appear in the static equations, so the steady-state-only reuse rarely triggers.
- **`parallel_workers`** (pydyn extension; exact).
  - Independent MCMC chains (RWMH, independent MH, TaRB) run in forked processes on Linux, in both `Estimation.sample` and `samplers.sample`.
  - Each chain's random numbers are its own. The final generator states are copied back, so Dynare's stream continues identically after the chains.
  - Slice chains run in processes too (threshold: estimated evaluations, 7 per parameter and draw, rather than draws); exceptions and the start of a
    Python call: `docs/MH_FILES.md`, "The slice sampler called from Python". Speed-up not measured.
  - If the process of a chain dies (nearly always because the machine ran out of memory), the call stops with a message and all draws made so far are kept: `docs/MH_FILES.md`, "When a chain's process dies".
  - 1.9× with 2 chains on 2 cores. `parallel_workers=1` or `PYDYN_PARALLEL=0` runs everything in one process.
  - With 2 or more, the figure files of one statement (`nograph=False`) are drawn by as many forked processes as well (IRFs, decompositions, priors and posteriors, smoothed variables, ...). Files, warnings and their order do not change. Not automatic: without `parallel_workers` figures are drawn one after the other.
- **Figures** (`pydyn/_mplfast.py`; Smets-Wouters, 230 quarters).
  - Decompositions: a component's bars are one matplotlib object, not one per quarter. 20 shock decomposition figures (eps): 15 s before, 1.5 s now; 20 initial-condition figures (40 variables): 30 s before, 2.3 s now.
  - Hatched bars (more shocks than colours): matplotlib rasterised the hatching once per bar; now twice per component. A png of an initial-condition decomposition: 5.5 s before, 0.15 s now.
  - From Python, `ax.containers` holds a `BarSeries` per component (arrays `x`, `height`, `bottom`; `width`), and `ax.patches` no longer has a rectangle per bar.
  - All figures: tick labels are laid out once per layout and drawing, not about twenty times (IRF pages about 1.4x faster).
  - Pages of the same kind (same panels, size, ticks taken away) are drawn in the same axes, up to six kinds at a time (`Gfx._pages`); the file of a
    font and the layout of a label are looked up once; `tight_layout` measures a panel once, not twice. IRF, posterior, smoother, convergence
    and sensitivity pages: 2 to 3 times faster (24 IRF pages, eps: 235 ms a page before, 75 ms now; prior and posterior pages 84 and 30; Brooks-Gelman 183 and 60; sensitivity 115 and 61; processor time). The pictures do not change by a pixel (289 figures compared).
  - The margins are not reused from page to page: working them out now takes about a fifth of a page, most of which any check that the labels
    still fit would need too, and so a figure does not depend on the ones before it or on `parallel_workers`.
  - `bar`, `barh`, `hist` of the `.mod` file's own MATLAB lines: one object per series from eight bars on (3,680 bars: 0.66 s before, 0.05 s now).
  - `sensitivity` with `nograph`: the screening and threshold figures were drawn all the same; a reduced-form mapping took 3.0 s, now 0.5 s.
- **Heteroskedastic filter.** The kernel takes the (smpl+1, n, n) variance path: about 4× faster per likelihood, exact. The opt-in **`heteroskedastic_steady_state_gain`** (default off, as Dynare) allows the switch to the steady-state gain once the variances stay constant to the end of the sample. The likelihood moves only by the `riccati_tol` approximation (under 1e-6 relative on the test models). It gains little on short samples.
- **Order-2 simulation compiled** (with pruning).
- **`.m` data files cached** by content. The posterior smoother re-parsed the data file for every draw: 29 of 45 s in `filter_step_ahead_bayesian`.
- **`varexo_det` forecasts:** `np.kron` of two vectors replaced by the identical outer product.
- **Missing observations:** nothing to do. The filter already works on the observed subset each period, as Dynare's does.

## What did not work, or was not done

- **Parallelising the posterior smoother over draws:** its 1,000 results are 290 MB to send back between processes, which costs about as much as the parallelism saves. Workers would need to return only the stacked arrays.
- **Replacing `scipy.linalg.solve`** in the backward-model trust region (`pac/trend-component-4`, 23 s). scipy 1.18 detects the matrix's structure before choosing a LAPACK routine, so an exact replacement must reproduce that detection first.
- **OccBin regime memoisation:** left to the OBC workstream.

## Where time goes now

- **Estimation:** about 1 ms per likelihood evaluation on fs2000/NK-sized models, spread over:
  - the model solve (QZ), about 0.3 ms;
  - the Lyapunov back-substitution, about 0.23 ms;
  - the diffuse filter and `compute_Pinf_Pstar`;
  - the compiled filter itself, about 0.1–0.2 ms.

  A compiled Lyapunov step would be the next exact gain, roughly 1.3×.
- **Long `varexo_det` forecasts:** the per-period Python loop (38 s in one test).
- **Small models:** about 0.1 s per `pydyn.dynare()` run plus 0.43 s for `import pydyn`. The Dynare preprocessor takes 10–20 ms.
