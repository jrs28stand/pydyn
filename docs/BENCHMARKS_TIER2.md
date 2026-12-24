# Tier-2 timing: pydyn vs Dynare 7.2 / Octave 8.4 (9 Dec 2026)

**Headline.** On 40 curated test files whose acceptance verdict is `match`, pydyn is faster than Dynare under Octave on every file.
The geometric-mean speed-up is **9.3x** on a cold first call and **10.6x** warm on pydyn's default path. In Octave mode, the path the
`match` verdicts were obtained on, it is **8.7x** cold and **9.4x** warm. The smallest gains are in the extended path (1.4-1.6x),
the block/bytecode solver (1.9x) and global sensitivity analysis (3.6x); those are the performance round's first targets.

## Update, 24 December 2026, afternoon

After the round that may change last digits (`docs/PERFORMANCE.md`), default path, same 40 files, before and after timed in the same hour:

| | Before (b0d228b) | After |
|---|---|---|
| Repeat calls, sum of the 40 files | 154 s | 71 s |
| Geometric mean over Octave | 19.5x | 36.3x |

1.9 times faster on average; one file is slower (`lola_solve_one_boundary`, 3.5 to 14 s), because it now follows Dynare's solver path. The
Octave times are those of 16 December from another machine. Data: `bench/results/tier2-2026-12-24b/`.

## Update, 24 December 2026

After the performance rounds of 23 and 24 December (main 2385f29), default path, same 40 files, repeat calls in one process:

| | Before (ea1d4ec) | After |
|---|---|---|
| Sum of the 40 files | 232 s | 146 s |
| Geometric mean over Octave | 14.7x | 20.9x |

pydyn before and after was timed on one idle machine in the same hour: 1.4 times faster on average, 4.5 times at most. The Octave times are
those of 16 December from another machine, so the ratios to Octave are rough. Ten files are within 10% of the old time or slower; the one real
slowdown (`pfwee_homotopy_linearization`, a check added by a bug fix) has been removed since. Data: `bench/results/tier2-2026-12-24/`.

## Method

This is tier 2 of the protocol in the project tracker (`claude/capabilities-and-profiling.md`, "Timing in two tiers"), run by
`bench/tier2.py`.

- **Machine and conditions.** The cloud workspace (2 cores, 7 GB). Nothing else ran during the timing: no agents, sweeps or tests;
  the load average before each launch was below 0.6. `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and `MKL_NUM_THREADS` were set to 1
  for both engines.
- **Octave** 8.4.0 with Dynare 7.2 (the Debian release tarball; preprocessor built here), re-timed in this run rather than taken
  from the reference store, whose times were taken two at a time on a loaded machine and include Octave's start-up.
- **Selection** (`bench/tier2.py select`):
  - files whose acceptance verdict is `match` (baseline after #65);
  - the first file of their test entry, so no file needs an earlier file's outputs;
  - a stored Octave time between 2 and 300 s;
  - round-robin over 19 areas, the slowest file first, at most 3 per area and 1 per folder, 40 files in all.
- **Runs.** One fresh process per file and engine:
  - the cold call is the first `dynare` call of the process;
  - the warm repeats are the same call again in the same process: 5 if the cold call took at most 60 s, else 2. This is a budget
    deviation from the protocol's 5: the long estimation files would otherwise take hours each;
  - each call is split into the preprocessor and the rest. Octave's split comes from `DynareInfo.time.preprocessor` and
    `.compute`; pydyn's is the time spent in `run_preprocessor`. Both run the same preprocessor binary, pydyn with JSON output.
- **pydyn's two paths:**
  - its default path (numpy/OpenBLAS arithmetic, Dynare's bugs corrected), with an empty compiled-model cache for the cold run;
  - Octave mode with Dynare's bugs reproduced (`PYDYN_OCTAVE_EXACT=1`, `replicate_dynare_bugs=True`), the path behind the verdicts.
- **Raw data.** `bench/results/tier2-2026-12-09/`:
  - one JSON per file and engine (`octave/`, `pydyn/`, `pydyn-octave/`);
  - `selection.json` and `report.md`;
  - `numpy_path_verdicts.json`, from an acceptance run of the 40 files on the default path (`accept_pydyn.py --numpy-path`).

## Caveats

- **The default path is not the verified path on every file.** Rerun through the acceptance comparison, the default path gives:
  - 33 `match`;
  - 4 `partial`: estimation files ending at a slightly different optimiser end point with the same log posterior to 1e-2, which is
    rounding amplified by the optimiser;
  - 3 `wrong`, where the optimiser or sampler path diverges: `estimation/hssmc/dsge_base_hssmc` (an SMC run),
    `optimal_policy/OSR/osr_example_obj_corr_non_stat_vars` (csminwel) and `filter_step_ahead/trend_cycle_decomposition` (MCMC
    densities, 1e-4).

  A different end point means a different number of iterations, so for those files the default-path time is not a like-for-like
  comparison. The Octave-mode table has none of these problems, and its averages differ little (8.7x against 9.3x cold).
- **Warm runs favour pydyn somewhat.** Within one process pydyn keeps its compiled model functions and parameter-keyed caches
  (`steady_state_reuse`); Dynare re-runs its preprocessor and re-reads its files each time. The cold column carries no such benefit
  and shows nearly the same speed-up.
- **Work done is the same in kind, not in every detail.** Dynare also writes its output files (`.mat` results, logs, LaTeX where
  asked) and prints to the console; pydyn writes what the `.mod` file asks for and prints less.
- **Not timed here:**
  - the B01-B28 benchmarks (no scripts exist yet on either side; they belong to the performance round);
  - JDyn, which is to be timed later on the same machine, once JDyn's work finishes;
  - files slower than 300 s in the reference store (the long MCMC files).

## Results

Single-threaded BLAS/OpenMP, idle machine, both engines timed here. Seconds. `cold` = first `dynare` call in a fresh
process; `warm` = median of the repeats in the same process (5 if the cold call took at most 60 s, else 2); `excl. pre` =
the warm call minus that engine's preprocessor time. `x` = Octave / pydyn (above 1: pydyn faster). Every file has the
acceptance verdict `match` in pydyn's Octave mode (Octave 8.4's arithmetic, Dynare's bugs reproduced).

## pydyn's default path (numpy/OpenBLAS arithmetic, Dynare's bugs corrected): what users run

| area | file | Octave cold | pydyn cold | x | Octave warm | pydyn warm | x | Octave warm excl. pre | pydyn warm excl. pre | x | verdict on this path |
|---|---|---|---|---|---|---|---|---|---|---|---|
| VAR / PAC models | `pac/trend-component-1/example1` | 15.81 | 2.95 | 5.36 | 16.37 | 2.87 | 5.71 | 16.22 | 2.85 | 5.70 | match |
| VAR / PAC models | `pac/trend-component-2/example1` | 18.92 | 3.10 | 6.11 | 18.97 | 3.10 | 6.12 | 18.80 | 3.07 | 6.12 | match |
| VAR / PAC models | `pac/trend-component-5/example1` | 18.05 | 3.18 | 5.68 | 19.32 | 3.18 | 6.08 | 19.14 | 3.15 | 6.07 | match |
| block / bytecode | `block_bytecode/lola_solve_one_boundary` | 38.00 | 22.79 | 1.67 | 41.13 | 21.94 | 1.87 | 40.79 | 21.64 | 1.88 | match |
| decision rules | `decision_rules/first_order/walsh` | 89.77 | 19.42 | 4.62 | 89.95 | 19.15 | 4.70 | 77.89 | 18.96 | 4.11 | match |
| decision rules | `decision_rules/k_order/burnside_k_order` | 5.41 | 4.69 | 1.15 | 4.88 | 0.34 | 14.26 | 4.71 | 0.32 | 14.53 | match |
| decision rules | `decision_rules/third_order/FV2011` | 17.21 | 1.26 | 13.63 | 11.21 | 1.09 | 10.29 | 11.02 | 1.06 | 10.39 | match |
| estimation | `estimation/fs2000_with_weibull_prior` | 103 | 8.27 | 12.51 | 108 | 7.85 | 13.80 | 108 | 7.82 | 13.83 | partial |
| estimation | `estimation/hssmc/dsge_base_hssmc` | 161 | 23.27 | 6.92 | 168 | 22.76 | 7.37 | 168 | 22.74 | 7.37 | wrong |
| estimation | `optimizers/fs2000_2` | 268 | 16.41 | 16.34 | 278 | 15.93 | 17.46 | 278 | 15.89 | 17.49 | partial |
| extended path | `ep/hybrid/rs` | 211 | 143 | 1.48 | 223 | 140 | 1.59 | 219 | 140 | 1.56 | match |
| extended path | `ep/rbc2` | 6.35 | 1.73 | 3.67 | 5.99 | 1.62 | 3.71 | 4.53 | 1.60 | 2.84 | match |
| extended path | `ep/zeroshocks/rstrue` | 87.68 | 63.50 | 1.38 | 91.55 | 62.60 | 1.46 | 89.35 | 62.55 | 1.43 | match |
| forecasting | `conditional_forecasts/3/fs2000_conditional_forecast_initval` | 18.62 | 3.28 | 5.67 | 18.79 | 2.89 | 6.50 | 18.61 | 2.87 | 6.49 | match |
| forecasting | `conditional_forecasts/4/fs2000_conditional_forecast_histval` | 19.32 | 3.24 | 5.97 | 19.21 | 2.77 | 6.94 | 19.01 | 2.73 | 6.96 | match |
| forecasting | `conditional_forecasts/6/fs2000_cal` | 5.88 | 0.81 | 7.28 | 5.60 | 0.72 | 7.76 | 5.44 | 0.69 | 7.90 | match |
| identification | `identification/as2007/as2007_QT_equal_autocorr` | 16.89 | 1.02 | 16.49 | 17.00 | 0.93 | 18.31 | 16.82 | 0.91 | 18.57 | match |
| identification | `identification/correlated_errors/fs2000_corr` | 96.23 | 5.65 | 17.02 | 94.56 | 5.12 | 18.47 | 94.35 | 5.02 | 18.79 | match |
| identification | `identification/forward_looking/forward_looking_varobs_x` | 23.55 | 0.68 | 34.52 | 23.62 | 0.35 | 68.18 | 23.46 | 0.33 | 70.52 | match |
| kalman / smoother | `filter_step_ahead/trend_cycle_decomposition` | 58.59 | 6.07 | 9.65 | 58.97 | 5.63 | 10.47 | 58.81 | 5.62 | 10.47 | wrong |
| kalman / smoother | `smoother2histval/fs2000_smooth_stoch_simul` | 34.83 | 3.44 | 10.13 | 34.84 | 3.04 | 11.45 | 34.67 | 3.01 | 11.51 | partial |
| model inversion | `model-inversion/nk-1/simulate` | 40.21 | 0.52 | 77.83 | 40.25 | 0.48 | 84.40 | 40.10 | 0.47 | 86.22 | match |
| model inversion | `model-inversion/nk-2/simulate` | 40.83 | 0.72 | 56.36 | 50.10 | 0.54 | 92.97 | 49.84 | 0.52 | 95.64 | match |
| moments | `conditional_variance_decomposition/example3` | 0.72 | 0.17 | 4.30 | 0.40 | 0.13 | 3.00 | 0.25 | 0.11 | 2.32 | match |
| moments | `moments/fs2000_post_moments` | 214 | 6.67 | 32.11 | 208 | 6.84 | 30.39 | 208 | 6.80 | 30.54 | partial |
| nonlinear estimation | `particle/dsge_base_cpf` | 87.82 | 7.25 | 12.11 | 93.72 | 7.05 | 13.29 | 93.55 | 7.03 | 13.31 | match |
| occbin | `occbin/filter/NKM_0_std_shocks` | 17.12 | 1.43 | 11.98 | 16.77 | 1.29 | 12.96 | 16.60 | 1.25 | 13.29 | match |
| occbin | `occbin/model_irrcap_twoconstraints/dynrbc` | 55.76 | 2.40 | 23.27 | 62.09 | 2.27 | 27.40 | 61.91 | 2.24 | 27.70 | match |
| optimal policy | `discretionary_policy/dennis_1` | 0.52 | 0.09 | 5.77 | 0.22 | 0.06 | 3.55 | 0.07 | 0.05 | 1.47 | match |
| optimal policy | `optimal_policy/OSR/osr_example_obj_corr_non_stat_vars` | 22.61 | 2.26 | 9.99 | 23.58 | 2.11 | 11.20 | 23.41 | 2.04 | 11.48 | wrong |
| other | `data/mod1a` | 75.09 | 2.63 | 28.57 | 79.69 | 2.25 | 35.40 | 79.52 | 2.24 | 35.50 | partial |
| other | `gradient/fs2000_numgrad_5` | 38.10 | 2.93 | 13.01 | 37.53 | 2.89 | 12.98 | 37.34 | 2.87 | 13.02 | partial |
| perfect foresight | `deterministic_simulations/linear_approximation/sw` | 87.28 | 4.26 | 20.49 | 93.59 | 4.23 | 22.11 | 93.42 | 4.19 | 22.30 | match |
| perfect foresight | `deterministic_simulations/pfwee_homotopy_linearization` | 39.75 | 3.64 | 10.91 | 40.53 | 3.56 | 11.40 | 40.36 | 3.54 | 11.41 | match |
| sensitivity | `gsa/ls2003prior` | 62.93 | 17.57 | 3.58 | 66.66 | 17.65 | 3.78 | 66.50 | 17.63 | 3.77 | match |
| shock decomposition | `shock_decomposition/shock_decomp_backward` | 111 | 16.56 | 6.68 | 113 | 16.37 | 6.91 | 113 | 16.34 | 6.92 | match |
| steady state | `steady_state/fs2000_ssfile` | 1.62 | 0.12 | 13.47 | 1.42 | 0.09 | 16.53 | 1.26 | 0.06 | 21.36 | match |
| steady state | `steady_state_operator/use_dll` | 1.66 | 0.08 | 20.92 | 1.20 | 0.06 | 21.54 | 0.06 | 0.04 | 1.29 | match |
| stochastic simulation | `stochastic_simulations/example2_simul_replic` | 4.82 | 0.15 | 32.35 | 4.48 | 0.12 | 36.30 | 4.33 | 0.11 | 40.18 | match |
| stochastic simulation | `stochastic_simulations/pruning/fs2000k3_p` | 1.54 | 0.33 | 4.64 | 1.25 | 0.24 | 5.31 | 1.08 | 0.20 | 5.47 | match |

Geometric means of x over the files with both numbers:

- cold: **9.3x** over 40 files (pydyn faster on 40; range 1.15x to 78x)
- warm: **10.6x** over 40 files (pydyn faster on 40; range 1.46x to 93x)
- warm excl. pre: **9.7x** over 40 files (pydyn faster on 40; range 1.29x to 96x)

## pydyn in Octave mode with Dynare's bugs reproduced: the path the `match` verdicts were obtained on

| area | file | Octave cold | pydyn cold | x | Octave warm | pydyn warm | x | Octave warm excl. pre | pydyn warm excl. pre | x |
|---|---|---|---|---|---|---|---|---|---|---|
| VAR / PAC models | `pac/trend-component-1/example1` | 15.81 | 2.32 | 6.82 | 16.37 | 2.25 | 7.29 | 16.22 | 2.22 | 7.30 |
| VAR / PAC models | `pac/trend-component-2/example1` | 18.92 | 2.74 | 6.92 | 18.97 | 2.60 | 7.30 | 18.80 | 2.57 | 7.30 |
| VAR / PAC models | `pac/trend-component-5/example1` | 18.05 | 2.54 | 7.10 | 19.32 | 2.54 | 7.61 | 19.14 | 2.52 | 7.60 |
| block / bytecode | `block_bytecode/lola_solve_one_boundary` | 38.00 | 21.78 | 1.74 | 41.13 | 21.84 | 1.88 | 40.79 | 21.49 | 1.90 |
| decision rules | `decision_rules/first_order/walsh` | 89.77 | 19.93 | 4.50 | 89.95 | 19.89 | 4.52 | 77.89 | 19.67 | 3.96 |
| decision rules | `decision_rules/k_order/burnside_k_order` | 5.41 | 4.52 | 1.20 | 4.88 | 0.36 | 13.67 | 4.71 | 0.34 | 13.84 |
| decision rules | `decision_rules/third_order/FV2011` | 17.21 | 7.83 | 2.20 | 11.21 | 7.53 | 1.49 | 11.02 | 7.50 | 1.47 |
| estimation | `estimation/fs2000_with_weibull_prior` | 103 | 8.93 | 11.59 | 108 | 8.60 | 12.59 | 108 | 8.58 | 12.61 |
| estimation | `estimation/hssmc/dsge_base_hssmc` | 161 | 28.01 | 5.75 | 168 | 28.32 | 5.93 | 168 | 28.30 | 5.92 |
| estimation | `optimizers/fs2000_2` | 268 | 20.03 | 13.39 | 278 | 19.72 | 14.10 | 278 | 19.69 | 14.11 |
| extended path | `ep/hybrid/rs` | 211 | 137 | 1.54 | 223 | 137 | 1.63 | 219 | 136 | 1.60 |
| extended path | `ep/rbc2` | 6.35 | 1.60 | 3.98 | 5.99 | 1.56 | 3.84 | 4.53 | 1.53 | 2.96 |
| extended path | `ep/zeroshocks/rstrue` | 87.68 | 59.72 | 1.47 | 91.55 | 60.17 | 1.52 | 89.35 | 60.13 | 1.49 |
| forecasting | `conditional_forecasts/3/fs2000_conditional_forecast_initval` | 18.62 | 2.79 | 6.68 | 18.79 | 2.76 | 6.81 | 18.61 | 2.73 | 6.81 |
| forecasting | `conditional_forecasts/4/fs2000_conditional_forecast_histval` | 19.32 | 2.62 | 7.39 | 19.21 | 2.66 | 7.23 | 19.01 | 2.63 | 7.23 |
| forecasting | `conditional_forecasts/6/fs2000_cal` | 5.88 | 0.71 | 8.33 | 5.60 | 0.68 | 8.24 | 5.44 | 0.65 | 8.35 |
| identification | `identification/as2007/as2007_QT_equal_autocorr` | 16.89 | 2.78 | 6.07 | 17.00 | 2.62 | 6.48 | 16.82 | 2.60 | 6.46 |
| identification | `identification/correlated_errors/fs2000_corr` | 96.23 | 5.29 | 18.18 | 94.56 | 5.18 | 18.25 | 94.35 | 5.08 | 18.57 |
| identification | `identification/forward_looking/forward_looking_varobs_x` | 23.55 | 0.37 | 63.80 | 23.62 | 0.34 | 69.39 | 23.46 | 0.33 | 71.91 |
| kalman / smoother | `filter_step_ahead/trend_cycle_decomposition` | 58.59 | 7.25 | 8.08 | 58.97 | 7.16 | 8.23 | 58.81 | 7.15 | 8.22 |
| kalman / smoother | `smoother2histval/fs2000_smooth_stoch_simul` | 34.83 | 3.74 | 9.31 | 34.84 | 3.60 | 9.69 | 34.67 | 3.57 | 9.72 |
| model inversion | `model-inversion/nk-1/simulate` | 40.21 | 0.47 | 85.24 | 40.25 | 0.46 | 87.29 | 40.10 | 0.44 | 90.54 |
| model inversion | `model-inversion/nk-2/simulate` | 40.83 | 0.47 | 87.19 | 50.10 | 0.49 | 102.23 | 49.84 | 0.48 | 104.87 |
| moments | `conditional_variance_decomposition/example3` | 0.72 | 0.17 | 4.35 | 0.40 | 0.12 | 3.43 | 0.25 | 0.09 | 2.63 |
| moments | `moments/fs2000_post_moments` | 214 | 7.40 | 28.98 | 208 | 7.42 | 28.01 | 208 | 7.38 | 28.14 |
| nonlinear estimation | `particle/dsge_base_cpf` | 87.82 | 7.63 | 11.51 | 93.72 | 7.47 | 12.55 | 93.55 | 7.44 | 12.57 |
| occbin | `occbin/filter/NKM_0_std_shocks` | 17.12 | 1.34 | 12.80 | 16.77 | 1.26 | 13.30 | 16.60 | 1.22 | 13.65 |
| occbin | `occbin/model_irrcap_twoconstraints/dynrbc` | 55.76 | 2.19 | 25.42 | 62.09 | 2.19 | 28.40 | 61.91 | 2.16 | 28.71 |
| optimal policy | `discretionary_policy/dennis_1` | 0.52 | 0.08 | 6.34 | 0.22 | 0.07 | 3.37 | 0.07 | 0.05 | 1.39 |
| optimal policy | `optimal_policy/OSR/osr_example_obj_corr_non_stat_vars` | 22.61 | 9.44 | 2.40 | 23.58 | 9.03 | 2.61 | 23.41 | 8.96 | 2.61 |
| other | `data/mod1a` | 75.09 | 2.13 | 35.21 | 79.69 | 1.86 | 42.81 | 79.52 | 1.85 | 42.97 |
| other | `gradient/fs2000_numgrad_5` | 38.10 | 3.01 | 12.68 | 37.53 | 2.99 | 12.54 | 37.34 | 2.97 | 12.58 |
| perfect foresight | `deterministic_simulations/linear_approximation/sw` | 87.28 | 4.18 | 20.88 | 93.59 | 4.23 | 22.13 | 93.42 | 4.19 | 22.31 |
| perfect foresight | `deterministic_simulations/pfwee_homotopy_linearization` | 39.75 | 4.18 | 9.50 | 40.53 | 4.08 | 9.94 | 40.36 | 4.06 | 9.93 |
| sensitivity | `gsa/ls2003prior` | 62.93 | 26.20 | 2.40 | 66.66 | 26.10 | 2.55 | 66.50 | 26.08 | 2.55 |
| shock decomposition | `shock_decomposition/shock_decomp_backward` | 111 | 13.58 | 8.15 | 113 | 13.64 | 8.30 | 113 | 13.61 | 8.30 |
| steady state | `steady_state/fs2000_ssfile` | 1.62 | 0.14 | 11.25 | 1.42 | 0.09 | 15.74 | 1.26 | 0.06 | 20.11 |
| steady state | `steady_state_operator/use_dll` | 1.66 | 0.08 | 20.69 | 1.20 | 0.06 | 20.58 | 0.06 | 0.05 | 1.25 |
| stochastic simulation | `stochastic_simulations/example2_simul_replic` | 4.82 | 0.16 | 29.49 | 4.48 | 0.13 | 33.33 | 4.33 | 0.12 | 37.45 |
| stochastic simulation | `stochastic_simulations/pruning/fs2000k3_p` | 1.54 | 0.34 | 4.53 | 1.25 | 0.24 | 5.22 | 1.08 | 0.20 | 5.37 |

Geometric means of x over the files with both numbers:

- cold: **8.7x** over 40 files (pydyn faster on 40; range 1.20x to 87x)
- warm: **9.4x** over 40 files (pydyn faster on 40; range 1.49x to 102x)
- warm excl. pre: **8.6x** over 40 files (pydyn faster on 40; range 1.25x to 105x)


## Where pydyn gains least (Octave-mode warm compute, Octave / pydyn)

| file | x | pydyn warm compute (s) |
|---|---|---|
| `steady_state_operator/use_dll`, `discretionary_policy/dennis_1` | 1.2-1.4 | 0.05 (too small to matter) |
| `decision_rules/third_order/FV2011` | 1.5 | 7.5 (cold 1.3 s on the default path: Octave mode's reference arithmetic at order 3) |
| `ep/zeroshocks/rstrue` | 1.5 | 60 |
| `ep/hybrid/rs` | 1.6 | 136 |
| `block_bytecode/lola_solve_one_boundary` | 1.9 | 21 |
| `gsa/ls2003prior` | 2.5 | 26 |
| `optimal_policy/OSR/osr_example_obj_corr_non_stat_vars` | 2.6 | 9.0 |

The extended-path and bytecode files account for most of pydyn's own time in this set, so a profile of them is the natural start
of the performance round.

## Extra cases (prepared 15 Dec 2026, not yet timed)

Four cases that are not entries of Dynare's test manifest, run by `bench/tier2_extra.py` with the same protocol and the same engine
code as the 40 files above (`bench/tier2.py`: one fresh process per case and engine, a cold call, then 5 warm repeats in the same
process if the cold call took at most 60 s and 2 otherwise; Octave re-timed in the same run; BLAS/OpenMP single-threaded; the Octave
side is the `t2run` template with its `@THR@`/`@SHORT@`/`@LONG@` placeholders; the preprocessor/compute split as before). Engines: Octave
+ Dynare 7.2, pydyn's default path, pydyn in Octave mode with Dynare's bugs reproduced.

| id | what | engines |
|---|---|---|
| `sw2007` | Smets-Wouters 2007, Dynare's `tests/estimation/pct/SW_2007_fmincon_parallel.mod`, `mode_compute=1` (fmincon), command-line argument `-DParallel=false` for pydyn (`pydyn.dynare(path, "-DParallel=false")`, main fc60302 onwards, #73) and for Octave (`dynare(..., '-DParallel=false')`) alike | Octave, pydyn, pydyn-octave |
| `sw2007_parallel` | the same file with `-DParallel=true` and `parallel_workers=2` (UseParallel, #74): the objective values of each finite-difference gradient in two forked processes; results bit-identical to the serial run. **pydyn only**: Octave's optim `fmincon` does not know the option, so an Octave run would be the serial one. The BLAS threads are still 1; the two processes are the point of the case | pydyn, pydyn-octave |
| `fs2000_ad_on`, `fs2000_ad_off` | Dynare's fs2000 model (`analytic_derivatives/fs2000.inc`), priors of `estimation/fs2000.mod`, data `fsdat_simul` (192 observations), posterior mode with csminwel (`mode_compute=4`, `kalman_algo=1`, `mh_replic=0`); the two files differ only in the `analytic_derivation` option (`bench/cases/tier2_extra/`). `loglinear` is not used because Dynare rejects it together with `analytic_derivation` | Octave, pydyn, pydyn-octave |

No acceptance reference is needed: the SW acceptance entry and its Octave reference are on a branch that has not merged, and the
benchmark uses neither; the cases are timed, not compared.

**One command, on an idle machine:** `bench/run_tier2_extra.sh [OUT]` (default `bench/results/tier2-extra-<date>`; needs the
preprocessor, `DYNARE_PREPROCESSOR` or the default build path, Octave 8.4 with Dynare 7.2 under `DYNARE_SRC`, default
`/home/claude/dl/src72`, and the graphics stubs in `/home/claude/accept_ref/_stubs`). It runs `python3 bench/tier2_extra.py run`
then `report`, writes `OUT/<engine>/<case>.json` and `OUT/report.md` (cold and warm tables, the UseParallel speed-up, the
analytic_derivation with/without ratio). Idle-machine check: the runner refuses to start if the 1-minute load average is above 0.6
(`--max-load`), waits before each run while it is above, and records the load before and after every run in the json. It is
resumable (an existing json is skipped); `--only sw2007` and `--engines octave` select parts; `--smoke` runs each case once, cold
only, with no idle requirement, to show that it works.

**Smoke runs (cold call only, machine at load 1 to 3 with a sweep running: not timings).** All four cases run on all engines they
list: SW serial Octave 269 s, pydyn 50 s, pydyn-octave 87 s; SW parallel pydyn 40 s, pydyn-octave 73 s; fs2000 with analytic_derivation
Octave 72 s, pydyn 4.1 s; without Octave 14.5 s, pydyn 1.0 s.

**Expected run time on an idle machine:** about 30 minutes (25 to 35). Roughly: SW serial Octave 3 x 4 min (cold plus 2 warm) = 12 min,
pydyn 3 x 0.8 = 2.5, pydyn-octave 3 x 1.4 = 4.5; SW parallel 3 x 0.7 + 3 x 1.2 = 6; fs2000 with analytic_derivation: Octave 3 x 1.1 = 3.5
(cold above 60 s, so 2 warm), pydyn and pydyn-octave under 1; without: Octave 6 x 0.25 = 1.5, pydyn under 0.5.
