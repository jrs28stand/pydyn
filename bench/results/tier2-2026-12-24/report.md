# Tier-2 timing: pydyn vs Dynare 7.2 / Octave 8.4

**pydyn only was timed for this report** (24 Dec 2026, main 2385f29, idle machine). The Octave times are those of `tier2-2026-12-16b`, taken on
another cloud machine, so the ratios to Octave are rough. `pydyn-ea1d4ec/` holds pydyn's times before the performance rounds of 23 and 24
December, taken on the same machine in the same hour: use those to see what the rounds gave.

Single-threaded BLAS/OpenMP. Seconds. `cold` = first `dynare` call in a fresh
process; `warm` = median of the repeats in the same process (5 if the cold call took at most 60 s, else 2); `excl. pre` =
the warm call minus that engine's preprocessor time. `x` = Octave / pydyn (above 1: pydyn faster). Every file has the
acceptance verdict `match` in pydyn's Octave mode (Octave 8.4's arithmetic, Dynare's bugs reproduced).

## pydyn's default path (numpy/OpenBLAS arithmetic, Dynare's bugs corrected): what users run

| area | file | Octave cold | pydyn cold | x | Octave warm | pydyn warm | x | Octave warm excl. pre | pydyn warm excl. pre | x |
|---|---|---|---|---|---|---|---|---|---|---|
| VAR / PAC models | `pac/trend-component-1/example1` | 15.81 | 0.61 | 25.75 | 16.37 | 0.50 | 32.47 | 16.22 | 0.48 | 33.84 |
| VAR / PAC models | `pac/trend-component-2/example1` | 18.92 | 0.48 | 39.83 | 18.97 | 0.55 | 34.75 | 18.80 | 0.52 | 36.07 |
| VAR / PAC models | `pac/trend-component-5/example1` | 18.05 | 0.48 | 37.91 | 19.32 | 0.40 | 48.19 | 19.14 | 0.38 | 50.61 |
| block / bytecode | `block_bytecode/lola_solve_one_boundary` | 38.00 | 4.07 | 9.34 | 41.13 | 3.58 | 11.47 | 40.79 | 3.27 | 12.47 |
| decision rules | `decision_rules/first_order/walsh` | 89.77 | 22.66 | 3.96 | 89.95 | 21.44 | 4.19 | 77.89 | 21.27 | 3.66 |
| decision rules | `decision_rules/k_order/burnside_k_order` | 5.41 | 4.41 | 1.23 | 4.88 | 0.27 | 18.26 | 4.71 | 0.25 | 19.11 |
| decision rules | `decision_rules/third_order/FV2011` | 17.21 | 1.35 | 12.73 | 11.21 | 1.45 | 7.71 | 11.02 | 1.42 | 7.78 |
| estimation | `estimation/fs2000_with_weibull_prior` | 103 | 4.80 | 21.57 | 108 | 4.56 | 23.74 | 108 | 4.53 | 23.85 |
| estimation | `estimation/hssmc/dsge_base_hssmc` | 161 | 12.75 | 12.63 | 168 | 11.13 | 15.07 | 168 | 11.11 | 15.09 |
| estimation | `optimizers/fs2000_2` | 268 | 7.53 | 35.61 | 278 | 7.80 | 35.63 | 278 | 7.74 | 35.92 |
| extended path | `ep/hybrid/rs` | 211 | 40.10 | 5.26 | 223 | 34.53 | 6.45 | 219 | 34.45 | 6.35 |
| extended path | `ep/rbc2` | 6.35 | 0.33 | 19.48 | 5.99 | 0.28 | 21.17 | 4.53 | 0.26 | 17.19 |
| extended path | `ep/zeroshocks/rstrue` | 87.68 | 14.70 | 5.97 | 91.55 | 14.49 | 6.32 | 89.35 | 14.45 | 6.19 |
| forecasting | `conditional_forecasts/3/fs2000_conditional_forecast_initval` | 18.62 | 2.10 | 8.86 | 18.79 | 1.67 | 11.26 | 18.61 | 1.64 | 11.36 |
| forecasting | `conditional_forecasts/4/fs2000_conditional_forecast_histval` | 19.32 | 2.16 | 8.96 | 19.21 | 1.64 | 11.71 | 19.01 | 1.61 | 11.80 |
| forecasting | `conditional_forecasts/6/fs2000_cal` | 5.88 | 0.50 | 11.71 | 5.60 | 0.40 | 13.90 | 5.44 | 0.37 | 14.79 |
| identification | `identification/as2007/as2007_QT_equal_autocorr` | 16.89 | 0.63 | 26.61 | 17.00 | 0.65 | 26.13 | 16.82 | 0.63 | 26.83 |
| identification | `identification/correlated_errors/fs2000_corr` | 96.23 | 4.99 | 19.29 | 94.56 | 4.53 | 20.89 | 94.35 | 4.41 | 21.41 |
| identification | `identification/forward_looking/forward_looking_varobs_x` | 23.55 | 0.72 | 32.57 | 23.62 | 0.29 | 82.26 | 23.46 | 0.27 | 86.67 |
| kalman / smoother | `filter_step_ahead/trend_cycle_decomposition` | 58.59 | 3.46 | 16.96 | 58.97 | 3.59 | 16.41 | 58.81 | 3.58 | 16.45 |
| kalman / smoother | `smoother2histval/fs2000_smooth_stoch_simul` | 34.83 | 1.97 | 17.70 | 34.84 | 1.87 | 18.60 | 34.67 | 1.84 | 18.83 |
| model inversion | `model-inversion/nk-1/simulate` | 40.21 | 0.58 | 69.73 | 40.25 | 0.49 | 82.94 | 40.10 | 0.47 | 85.72 |
| model inversion | `model-inversion/nk-2/simulate` | 40.83 | 0.50 | 81.81 | 50.10 | 0.56 | 88.84 | 49.84 | 0.55 | 91.33 |
| moments | `conditional_variance_decomposition/example3` | 0.72 | 0.14 | 5.20 | 0.40 | 0.10 | 4.15 | 0.25 | 0.07 | 3.30 |
| moments | `moments/fs2000_post_moments` | 214 | 4.64 | 46.14 | 208 | 3.97 | 52.36 | 208 | 3.93 | 52.87 |
| nonlinear estimation | `particle/dsge_base_cpf` | 87.82 | 0.82 | 107.21 | 93.72 | 0.83 | 113.25 | 93.55 | 0.81 | 116.20 |
| occbin | `occbin/filter/NKM_0_std_shocks` | 17.12 | 1.79 | 9.55 | 16.77 | 1.22 | 13.69 | 16.60 | 1.18 | 14.11 |
| occbin | `occbin/model_irrcap_twoconstraints/dynrbc` | 55.76 | 1.79 | 31.20 | 62.09 | 1.78 | 34.85 | 61.91 | 1.75 | 35.41 |
| optimal policy | `discretionary_policy/dennis_1` | 0.52 | 0.07 | 7.61 | 0.22 | 0.05 | 4.72 | 0.07 | 0.03 | 2.16 |
| optimal policy | `optimal_policy/OSR/osr_example_obj_corr_non_stat_vars` | 22.61 | 1.86 | 12.18 | 23.58 | 1.33 | 17.70 | 23.41 | 1.27 | 18.48 |
| other | `data/mod1a` | 75.09 | 1.72 | 43.59 | 79.69 | 1.47 | 54.32 | 79.52 | 1.45 | 54.72 |
| other | `gradient/fs2000_numgrad_5` | 38.10 | 1.21 | 31.61 | 37.53 | 1.57 | 23.97 | 37.34 | 1.54 | 24.23 |
| perfect foresight | `deterministic_simulations/linear_approximation/sw` | 87.28 | 1.28 | 68.29 | 93.59 | 1.60 | 58.63 | 93.42 | 1.55 | 60.36 |
| perfect foresight | `deterministic_simulations/pfwee_homotopy_linearization` | 39.75 | 2.72 | 14.60 | 40.53 | 2.37 | 17.09 | 40.36 | 2.35 | 17.17 |
| sensitivity | `gsa/ls2003prior` | 62.93 | 12.25 | 5.14 | 66.66 | 10.96 | 6.08 | 66.50 | 10.94 | 6.08 |
| shock decomposition | `shock_decomposition/shock_decomp_backward` | 111 | 1.99 | 55.75 | 113 | 1.92 | 59.06 | 113 | 1.89 | 59.68 |
| steady state | `steady_state/fs2000_ssfile` | 1.62 | 0.16 | 10.42 | 1.42 | 0.07 | 19.82 | 1.26 | 0.04 | 30.01 |
| steady state | `steady_state_operator/use_dll` | 1.66 | 0.09 | 19.25 | 1.20 | 0.06 | 21.06 | 0.06 | 0.04 | 1.30 |
| stochastic simulation | `stochastic_simulations/example2_simul_replic` | 4.82 | 0.11 | 44.58 | 4.48 | 0.08 | 53.93 | 4.33 | 0.07 | 66.02 |
| stochastic simulation | `stochastic_simulations/pruning/fs2000k3_p` | 1.54 | 0.28 | 5.50 | 1.25 | 0.15 | 8.51 | 1.08 | 0.11 | 9.77 |

Geometric means of x over the files with both numbers:

- cold: **17.5x** over 40 files (pydyn faster on 40; range 1.23x to 107x)
- warm: **20.9x** over 40 files (pydyn faster on 40; range 4.15x to 113x)
- warm excl. pre: **19.6x** over 40 files (pydyn faster on 40; range 1.30x to 116x)

