# Tier-2 timing: pydyn vs Dynare 7.2 / Octave 8.4

Single-threaded BLAS/OpenMP, idle machine, both engines timed here. Seconds. `cold` = first `dynare` call in a fresh
process; `warm` = median of the repeats in the same process (5 if the cold call took at most 60 s, else 2); `excl. pre` =
the warm call minus that engine's preprocessor time. `x` = Octave / pydyn (above 1: pydyn faster). Every file has the
acceptance verdict `match` in pydyn's Octave mode (Octave 8.4's arithmetic, Dynare's bugs reproduced).

## pydyn's default path (numpy/OpenBLAS arithmetic, Dynare's bugs corrected): what users run

| area | file | Octave cold | pydyn cold | x | Octave warm | pydyn warm | x | Octave warm excl. pre | pydyn warm excl. pre | x | verdict on this path |
|---|---|---|---|---|---|---|---|---|---|---|---|
| VAR / PAC models | `pac/trend-component-1/example1` | 15.81 | 3.10 | 5.10 | 16.37 | 3.00 | 5.46 | 16.22 | 2.97 | 5.46 | match |
| VAR / PAC models | `pac/trend-component-2/example1` | 18.92 | 3.31 | 5.72 | 18.97 | 3.40 | 5.58 | 18.80 | 3.37 | 5.58 | match |
| VAR / PAC models | `pac/trend-component-5/example1` | 18.05 | 3.25 | 5.55 | 19.32 | 3.13 | 6.18 | 19.14 | 3.10 | 6.16 | match |
| block / bytecode | `block_bytecode/lola_solve_one_boundary` | 38.00 | 5.15 | 7.38 | 41.13 | 4.69 | 8.76 | 40.79 | 4.38 | 9.30 | match |
| decision rules | `decision_rules/first_order/walsh` | 89.77 | 22.97 | 3.91 | 89.95 | 25.19 | 3.57 | 77.89 | 24.97 | 3.12 | match |
| decision rules | `decision_rules/k_order/burnside_k_order` | 5.41 | 5.53 | 0.98 | 4.88 | 0.49 | 9.90 | 4.71 | 0.47 | 9.98 | match |
| decision rules | `decision_rules/third_order/FV2011` | 17.21 | 1.48 | 11.62 | 11.21 | 1.36 | 8.25 | 11.02 | 1.32 | 8.34 | match |
| estimation | `estimation/fs2000_with_weibull_prior` | 103 | 8.28 | 12.49 | 108 | 8.60 | 12.59 | 108 | 8.56 | 12.63 | partial |
| estimation | `estimation/hssmc/dsge_base_hssmc` | 161 | 22.99 | 7.01 | 168 | 20.81 | 8.06 | 168 | 20.79 | 8.06 | wrong |
| estimation | `optimizers/fs2000_2` | 268 | 14.07 | 19.06 | 278 | 13.86 | 20.07 | 278 | 13.82 | 20.10 | partial |
| extended path | `ep/hybrid/rs` | 211 | 69.04 | 3.05 | 223 | 67.91 | 3.28 | 219 | 67.81 | 3.23 | match |
| extended path | `ep/rbc2` | 6.35 | 0.98 | 6.45 | 5.99 | 0.77 | 7.81 | 4.53 | 0.74 | 6.09 | match |
| extended path | `ep/zeroshocks/rstrue` | 87.68 | 32.40 | 2.71 | 91.55 | 31.30 | 2.93 | 89.35 | 31.24 | 2.86 | match |
| forecasting | `conditional_forecasts/3/fs2000_conditional_forecast_initval` | 18.62 | 3.49 | 5.33 | 18.79 | 3.31 | 5.68 | 18.61 | 3.28 | 5.68 | match |
| forecasting | `conditional_forecasts/4/fs2000_conditional_forecast_histval` | 19.32 | 3.18 | 6.07 | 19.21 | 2.77 | 6.92 | 19.01 | 2.75 | 6.92 | match |
| forecasting | `conditional_forecasts/6/fs2000_cal` | 5.88 | 0.76 | 7.70 | 5.60 | 0.73 | 7.65 | 5.44 | 0.70 | 7.75 | match |
| identification | `identification/as2007/as2007_QT_equal_autocorr` | 16.89 | 0.98 | 17.27 | 17.00 | 1.17 | 14.50 | 16.82 | 1.15 | 14.64 | match |
| identification | `identification/correlated_errors/fs2000_corr` | 96.23 | 7.42 | 12.97 | 94.56 | 6.10 | 15.50 | 94.35 | 5.98 | 15.79 | match |
| identification | `identification/forward_looking/forward_looking_varobs_x` | 23.55 | 1.03 | 22.77 | 23.62 | 0.46 | 50.83 | 23.46 | 0.44 | 52.88 | match |
| kalman / smoother | `filter_step_ahead/trend_cycle_decomposition` | 58.59 | 6.71 | 8.74 | 58.97 | 6.34 | 9.29 | 58.81 | 6.33 | 9.29 | wrong |
| kalman / smoother | `smoother2histval/fs2000_smooth_stoch_simul` | 34.83 | 3.84 | 9.06 | 34.84 | 3.37 | 10.32 | 34.67 | 3.34 | 10.38 | partial |
| model inversion | `model-inversion/nk-1/simulate` | 40.21 | 0.69 | 58.36 | 40.25 | 0.71 | 56.86 | 40.10 | 0.69 | 58.38 | match |
| model inversion | `model-inversion/nk-2/simulate` | 40.83 | 0.78 | 52.38 | 50.10 | 0.71 | 70.23 | 49.84 | 0.69 | 72.19 | match |
| moments | `conditional_variance_decomposition/example3` | 0.72 | 0.23 | 3.12 | 0.40 | 0.18 | 2.22 | 0.25 | 0.15 | 1.67 | match |
| moments | `moments/fs2000_post_moments` | 214 | 9.51 | 22.54 | 208 | 8.10 | 25.68 | 208 | 8.05 | 25.82 | partial |
| nonlinear estimation | `particle/dsge_base_cpf` | 87.82 | 9.53 | 9.21 | 93.72 | 9.69 | 9.67 | 93.55 | 9.67 | 9.67 | match |
| occbin | `occbin/filter/NKM_0_std_shocks` | 17.12 | 2.23 | 7.67 | 16.77 | 2.11 | 7.96 | 16.60 | 2.04 | 8.13 | match |
| occbin | `occbin/model_irrcap_twoconstraints/dynrbc` | 55.76 | 4.00 | 13.93 | 62.09 | 3.37 | 18.43 | 61.91 | 3.32 | 18.62 | match |
| optimal policy | `discretionary_policy/dennis_1` | 0.52 | 0.09 | 5.61 | 0.22 | 0.08 | 2.74 | 0.07 | 0.06 | 1.16 | match |
| optimal policy | `optimal_policy/OSR/osr_example_obj_corr_non_stat_vars` | 22.61 | 2.39 | 9.46 | 23.58 | 2.71 | 8.70 | 23.41 | 2.62 | 8.92 | wrong |
| other | `data/mod1a` | 75.09 | 3.53 | 21.29 | 79.69 | 2.47 | 32.22 | 79.52 | 2.46 | 32.37 | partial |
| other | `gradient/fs2000_numgrad_5` | 38.10 | 3.40 | 11.20 | 37.53 | 3.27 | 11.47 | 37.34 | 3.24 | 11.54 | partial |
| perfect foresight | `deterministic_simulations/linear_approximation/sw` | 87.28 | 5.01 | 17.43 | 93.59 | 5.49 | 17.05 | 93.42 | 5.43 | 17.19 | match |
| perfect foresight | `deterministic_simulations/pfwee_homotopy_linearization` | 39.75 | 4.68 | 8.50 | 40.53 | 4.87 | 8.33 | 40.36 | 4.85 | 8.32 | match |
| sensitivity | `gsa/ls2003prior` | 62.93 | 23.69 | 2.66 | 66.66 | 23.62 | 2.82 | 66.50 | 23.60 | 2.82 | match |
| shock decomposition | `shock_decomposition/shock_decomp_backward` | 111 | 18.48 | 5.99 | 113 | 16.70 | 6.78 | 113 | 16.66 | 6.78 | match |
| steady state | `steady_state/fs2000_ssfile` | 1.62 | 0.14 | 11.41 | 1.42 | 0.10 | 13.82 | 1.26 | 0.07 | 17.10 | match |
| steady state | `steady_state_operator/use_dll` | 1.66 | 0.13 | 13.26 | 1.20 | 0.08 | 15.86 | 0.06 | 0.06 | 0.97 | match |
| stochastic simulation | `stochastic_simulations/example2_simul_replic` | 4.82 | 0.18 | 27.45 | 4.48 | 0.14 | 31.88 | 4.33 | 0.12 | 35.77 | match |
| stochastic simulation | `stochastic_simulations/pruning/fs2000k3_p` | 1.54 | 0.35 | 4.46 | 1.25 | 0.26 | 4.79 | 1.08 | 0.21 | 5.09 | match |

Geometric means of x over the files with both numbers:

- cold: **8.8x** over 40 files (pydyn faster on 39; range 0.98x to 58x)
- warm: **9.9x** over 40 files (pydyn faster on 40; range 2.22x to 70x)
- warm excl. pre: **9.0x** over 40 files (pydyn faster on 39; range 0.97x to 72x)

## pydyn in Octave mode with Dynare's bugs reproduced: the path the `match` verdicts were obtained on

| area | file | Octave cold | pydyn cold | x | Octave warm | pydyn warm | x | Octave warm excl. pre | pydyn warm excl. pre | x |
|---|---|---|---|---|---|---|---|---|---|---|
| VAR / PAC models | `pac/trend-component-1/example1` | 15.81 | 2.39 | 6.63 | 16.37 | 2.36 | 6.94 | 16.22 | 2.34 | 6.94 |
| VAR / PAC models | `pac/trend-component-2/example1` | 18.92 | 2.27 | 8.35 | 18.97 | 2.40 | 7.91 | 18.80 | 2.37 | 7.93 |
| VAR / PAC models | `pac/trend-component-5/example1` | 18.05 | 2.82 | 6.39 | 19.32 | 2.39 | 8.10 | 19.14 | 2.36 | 8.13 |
| block / bytecode | `block_bytecode/lola_solve_one_boundary` | 38.00 | 5.47 | 6.94 | 41.13 | 5.57 | 7.38 | 40.79 | 5.23 | 7.80 |
| decision rules | `decision_rules/first_order/walsh` | 89.77 | 27.88 | 3.22 | 89.95 | 26.53 | 3.39 | 77.89 | 26.31 | 2.96 |
| decision rules | `decision_rules/k_order/burnside_k_order` | 5.41 | 5.32 | 1.02 | 4.88 | 0.50 | 9.66 | 4.71 | 0.49 | 9.72 |
| decision rules | `decision_rules/third_order/FV2011` | 17.21 | 9.98 | 1.72 | 11.21 | 10.83 | 1.04 | 11.02 | 10.80 | 1.02 |
| estimation | `estimation/fs2000_with_weibull_prior` | 103 | 10.24 | 10.10 | 108 | 10.63 | 10.19 | 108 | 10.60 | 10.21 |
| estimation | `estimation/hssmc/dsge_base_hssmc` | 161 | 29.94 | 5.38 | 168 | 30.68 | 5.47 | 168 | 30.66 | 5.47 |
| estimation | `optimizers/fs2000_2` | 268 | 20.09 | 13.35 | 278 | 19.20 | 14.48 | 278 | 19.17 | 14.49 |
| extended path | `ep/hybrid/rs` | 211 | 72.98 | 2.89 | 223 | 71.61 | 3.11 | 219 | 71.51 | 3.06 |
| extended path | `ep/rbc2` | 6.35 | 0.69 | 9.17 | 5.99 | 0.74 | 8.11 | 4.53 | 0.71 | 6.34 |
| extended path | `ep/zeroshocks/rstrue` | 87.68 | 36.02 | 2.43 | 91.55 | 33.13 | 2.76 | 89.35 | 33.07 | 2.70 |
| forecasting | `conditional_forecasts/3/fs2000_conditional_forecast_initval` | 18.62 | 3.28 | 5.68 | 18.79 | 2.93 | 6.42 | 18.61 | 2.89 | 6.44 |
| forecasting | `conditional_forecasts/4/fs2000_conditional_forecast_histval` | 19.32 | 2.88 | 6.71 | 19.21 | 3.20 | 6.01 | 19.01 | 3.17 | 6.00 |
| forecasting | `conditional_forecasts/6/fs2000_cal` | 5.88 | 0.75 | 7.86 | 5.60 | 0.78 | 7.16 | 5.44 | 0.75 | 7.24 |
| identification | `identification/as2007/as2007_QT_equal_autocorr` | 16.89 | 3.73 | 4.53 | 17.00 | 3.00 | 5.67 | 16.82 | 2.97 | 5.66 |
| identification | `identification/correlated_errors/fs2000_corr` | 96.23 | 6.22 | 15.46 | 94.56 | 7.05 | 13.41 | 94.35 | 6.92 | 13.63 |
| identification | `identification/forward_looking/forward_looking_varobs_x` | 23.55 | 0.41 | 57.75 | 23.62 | 0.51 | 46.38 | 23.46 | 0.49 | 48.17 |
| kalman / smoother | `filter_step_ahead/trend_cycle_decomposition` | 58.59 | 9.04 | 6.48 | 58.97 | 8.71 | 6.77 | 58.81 | 8.70 | 6.76 |
| kalman / smoother | `smoother2histval/fs2000_smooth_stoch_simul` | 34.83 | 5.45 | 6.39 | 34.84 | 5.25 | 6.64 | 34.67 | 5.20 | 6.66 |
| model inversion | `model-inversion/nk-1/simulate` | 40.21 | 0.74 | 54.68 | 40.25 | 0.74 | 54.12 | 40.10 | 0.73 | 55.24 |
| model inversion | `model-inversion/nk-2/simulate` | 40.83 | 0.76 | 53.91 | 50.10 | 0.71 | 70.71 | 49.84 | 0.69 | 72.36 |
| moments | `conditional_variance_decomposition/example3` | 0.72 | 0.23 | 3.18 | 0.40 | 0.18 | 2.23 | 0.25 | 0.14 | 1.72 |
| moments | `moments/fs2000_post_moments` | 214 | 9.73 | 22.03 | 208 | 10.21 | 20.37 | 208 | 10.15 | 20.47 |
| nonlinear estimation | `particle/dsge_base_cpf` | 87.82 | 9.53 | 9.22 | 93.72 | 9.73 | 9.63 | 93.55 | 9.70 | 9.64 |
| occbin | `occbin/filter/NKM_0_std_shocks` | 17.12 | 2.23 | 7.68 | 16.77 | 2.49 | 6.74 | 16.60 | 2.43 | 6.83 |
| occbin | `occbin/model_irrcap_twoconstraints/dynrbc` | 55.76 | 3.37 | 16.54 | 62.09 | 3.50 | 17.72 | 61.91 | 3.46 | 17.88 |
| optimal policy | `discretionary_policy/dennis_1` | 0.52 | 0.13 | 3.88 | 0.22 | 0.09 | 2.42 | 0.07 | 0.07 | 1.02 |
| optimal policy | `optimal_policy/OSR/osr_example_obj_corr_non_stat_vars` | 22.61 | 12.14 | 1.86 | 23.58 | 12.51 | 1.88 | 23.41 | 12.43 | 1.88 |
| other | `data/mod1a` | 75.09 | 2.94 | 25.56 | 79.69 | 3.10 | 25.72 | 79.52 | 3.08 | 25.78 |
| other | `gradient/fs2000_numgrad_5` | 38.10 | 3.90 | 9.78 | 37.53 | 3.98 | 9.44 | 37.34 | 3.94 | 9.47 |
| perfect foresight | `deterministic_simulations/linear_approximation/sw` | 87.28 | 4.92 | 17.74 | 93.59 | 4.66 | 20.07 | 93.42 | 4.60 | 20.29 |
| perfect foresight | `deterministic_simulations/pfwee_homotopy_linearization` | 39.75 | 5.84 | 6.80 | 40.53 | 6.20 | 6.54 | 40.36 | 6.18 | 6.53 |
| sensitivity | `gsa/ls2003prior` | 62.93 | 32.32 | 1.95 | 66.66 | 31.74 | 2.10 | 66.50 | 31.72 | 2.10 |
| shock decomposition | `shock_decomposition/shock_decomp_backward` | 111 | 12.68 | 8.73 | 113 | 11.73 | 9.65 | 113 | 11.69 | 9.67 |
| steady state | `steady_state/fs2000_ssfile` | 1.62 | 0.17 | 9.68 | 1.42 | 0.14 | 10.22 | 1.26 | 0.09 | 13.38 |
| steady state | `steady_state_operator/use_dll` | 1.66 | 0.09 | 17.77 | 1.20 | 0.07 | 17.39 | 0.06 | 0.05 | 1.13 |
| stochastic simulation | `stochastic_simulations/example2_simul_replic` | 4.82 | 0.17 | 28.96 | 4.48 | 0.15 | 29.52 | 4.33 | 0.13 | 32.20 |
| stochastic simulation | `stochastic_simulations/pruning/fs2000k3_p` | 1.54 | 0.48 | 3.23 | 1.25 | 0.28 | 4.48 | 1.08 | 0.23 | 4.68 |

Geometric means of x over the files with both numbers:

- cold: **7.8x** over 40 files (pydyn faster on 40; range 1.02x to 58x)
- warm: **8.2x** over 40 files (pydyn faster on 40; range 1.04x to 71x)
- warm excl. pre: **7.5x** over 40 files (pydyn faster on 40; range 1.02x to 72x)

