# Tier-2 timing: pydyn vs Dynare 7.2 / Octave 8.4

Single-threaded BLAS/OpenMP, idle machine, both engines timed here. Seconds. `cold` = first `dynare` call in a fresh
process; `warm` = median of the repeats in the same process (5 if the cold call took at most 60 s, else 2); `excl. pre` =
the warm call minus that engine's preprocessor time. `x` = Octave / pydyn (above 1: pydyn faster). Every file has the
acceptance verdict `match` in pydyn's Octave mode (Octave 8.4's arithmetic, Dynare's bugs reproduced).

## pydyn's default path (numpy/OpenBLAS arithmetic, Dynare's bugs corrected): what users run

| area | file | Octave cold | pydyn cold | x | Octave warm | pydyn warm | x | Octave warm excl. pre | pydyn warm excl. pre | x | verdict on this path |
|---|---|---|---|---|---|---|---|---|---|---|---|
| VAR / PAC models | `pac/trend-component-1/example1` | 15.81 | 1.27 | 12.44 | 16.37 | 1.18 | 13.88 | 16.22 | 1.16 | 14.03 | match |
| VAR / PAC models | `pac/trend-component-2/example1` | 18.92 | 1.35 | 13.98 | 18.97 | 1.25 | 15.18 | 18.80 | 1.23 | 15.33 | match |
| VAR / PAC models | `pac/trend-component-5/example1` | 18.05 | 1.26 | 14.38 | 19.32 | 1.26 | 15.32 | 19.14 | 1.24 | 15.45 | match |
| block / bytecode | `block_bytecode/lola_solve_one_boundary` | 38.00 | 4.00 | 9.49 | 41.13 | 3.83 | 10.73 | 40.79 | 3.54 | 11.53 | match |
| decision rules | `decision_rules/first_order/walsh` | 89.77 | 18.60 | 4.83 | 89.95 | 18.70 | 4.81 | 77.89 | 18.51 | 4.21 | match |
| decision rules | `decision_rules/k_order/burnside_k_order` | 5.41 | 4.59 | 1.18 | 4.88 | 0.33 | 14.82 | 4.71 | 0.31 | 15.35 | match |
| decision rules | `decision_rules/third_order/FV2011` | 17.21 | 1.20 | 14.32 | 11.21 | 1.10 | 10.24 | 11.02 | 1.06 | 10.43 | match |
| estimation | `estimation/fs2000_with_weibull_prior` | 103 | 6.79 | 15.25 | 108 | 6.48 | 16.71 | 108 | 6.46 | 16.74 | partial |
| estimation | `estimation/hssmc/dsge_base_hssmc` | 161 | 18.63 | 8.64 | 168 | 18.49 | 9.08 | 168 | 18.47 | 9.08 | wrong |
| estimation | `optimizers/fs2000_2` | 268 | 13.98 | 19.19 | 278 | 13.11 | 21.20 | 278 | 13.08 | 21.23 | partial |
| extended path | `ep/hybrid/rs` | 211 | 60.03 | 3.51 | 223 | 56.61 | 3.93 | 219 | 56.52 | 3.87 | match |
| extended path | `ep/rbc2` | 6.35 | 0.56 | 11.43 | 5.99 | 0.54 | 11.12 | 4.53 | 0.52 | 8.73 | match |
| extended path | `ep/zeroshocks/rstrue` | 87.68 | 24.60 | 3.56 | 91.55 | 24.41 | 3.75 | 89.35 | 24.37 | 3.67 | match |
| forecasting | `conditional_forecasts/3/fs2000_conditional_forecast_initval` | 18.62 | 3.06 | 6.09 | 18.79 | 2.78 | 6.75 | 18.61 | 2.76 | 6.75 | match |
| forecasting | `conditional_forecasts/4/fs2000_conditional_forecast_histval` | 19.32 | 3.13 | 6.18 | 19.21 | 2.81 | 6.83 | 19.01 | 2.78 | 6.83 | match |
| forecasting | `conditional_forecasts/6/fs2000_cal` | 5.88 | 0.69 | 8.56 | 5.60 | 0.67 | 8.32 | 5.44 | 0.65 | 8.42 | match |
| identification | `identification/as2007/as2007_QT_equal_autocorr` | 16.89 | 1.02 | 16.51 | 17.00 | 0.96 | 17.73 | 16.82 | 0.94 | 17.91 | match |
| identification | `identification/correlated_errors/fs2000_corr` | 96.23 | 5.51 | 17.47 | 94.56 | 4.96 | 19.08 | 94.35 | 4.86 | 19.40 | match |
| identification | `identification/forward_looking/forward_looking_varobs_x` | 23.55 | 0.66 | 35.57 | 23.62 | 0.30 | 77.79 | 23.46 | 0.29 | 80.89 | match |
| kalman / smoother | `filter_step_ahead/trend_cycle_decomposition` | 58.59 | 4.96 | 11.82 | 58.97 | 4.61 | 12.79 | 58.81 | 4.60 | 12.79 | wrong |
| kalman / smoother | `smoother2histval/fs2000_smooth_stoch_simul` | 34.83 | 3.02 | 11.55 | 34.84 | 2.52 | 13.83 | 34.67 | 2.49 | 13.91 | partial |
| model inversion | `model-inversion/nk-1/simulate` | 40.21 | 0.47 | 86.13 | 40.25 | 0.46 | 88.33 | 40.10 | 0.44 | 91.45 | match |
| model inversion | `model-inversion/nk-2/simulate` | 40.83 | 0.47 | 86.86 | 50.10 | 0.46 | 109.37 | 49.84 | 0.44 | 113.21 | match |
| moments | `conditional_variance_decomposition/example3` | 0.72 | 0.14 | 5.15 | 0.40 | 0.11 | 3.68 | 0.25 | 0.09 | 2.82 | match |
| moments | `moments/fs2000_post_moments` | 214 | 6.29 | 34.06 | 208 | 5.94 | 35.00 | 208 | 5.90 | 35.20 | partial |
| nonlinear estimation | `particle/dsge_base_cpf` | 87.82 | 7.33 | 11.98 | 93.72 | 7.19 | 13.03 | 93.55 | 7.17 | 13.04 | match |
| occbin | `occbin/filter/NKM_0_std_shocks` | 17.12 | 1.70 | 10.07 | 16.77 | 1.66 | 10.10 | 16.60 | 1.62 | 10.27 | match |
| occbin | `occbin/model_irrcap_twoconstraints/dynrbc` | 55.76 | 2.40 | 23.19 | 62.09 | 2.35 | 26.46 | 61.91 | 2.32 | 26.73 | match |
| optimal policy | `discretionary_policy/dennis_1` | 0.52 | 0.07 | 7.58 | 0.22 | 0.05 | 4.21 | 0.07 | 0.04 | 1.80 | match |
| optimal policy | `optimal_policy/OSR/osr_example_obj_corr_non_stat_vars` | 22.61 | 2.22 | 10.19 | 23.58 | 2.16 | 10.93 | 23.41 | 2.09 | 11.22 | wrong |
| other | `data/mod1a` | 75.09 | 2.44 | 30.74 | 79.69 | 1.98 | 40.34 | 79.52 | 1.96 | 40.49 | partial |
| other | `gradient/fs2000_numgrad_5` | 38.10 | 2.42 | 15.73 | 37.53 | 2.40 | 15.67 | 37.34 | 2.37 | 15.74 | partial |
| perfect foresight | `deterministic_simulations/linear_approximation/sw` | 87.28 | 4.20 | 20.78 | 93.59 | 4.02 | 23.28 | 93.42 | 3.97 | 23.50 | match |
| perfect foresight | `deterministic_simulations/pfwee_homotopy_linearization` | 39.75 | 1.64 | 24.27 | 40.53 | 1.60 | 25.38 | 40.36 | 1.58 | 25.50 | match |
| sensitivity | `gsa/ls2003prior` | 62.93 | 16.91 | 3.72 | 66.66 | 16.58 | 4.02 | 66.50 | 16.56 | 4.02 | match |
| shock decomposition | `shock_decomposition/shock_decomp_backward` | 111 | 6.89 | 16.07 | 113 | 6.74 | 16.78 | 113 | 6.72 | 16.82 | match |
| steady state | `steady_state/fs2000_ssfile` | 1.62 | 0.15 | 10.55 | 1.42 | 0.10 | 14.69 | 1.26 | 0.06 | 19.79 | match |
| steady state | `steady_state_operator/use_dll` | 1.66 | 0.08 | 20.40 | 1.20 | 0.06 | 20.31 | 0.06 | 0.04 | 1.26 | match |
| stochastic simulation | `stochastic_simulations/example2_simul_replic` | 4.82 | 0.16 | 30.08 | 4.48 | 0.12 | 36.06 | 4.33 | 0.11 | 40.96 | match |
| stochastic simulation | `stochastic_simulations/pruning/fs2000k3_p` | 1.54 | 0.33 | 4.70 | 1.25 | 0.24 | 5.15 | 1.08 | 0.20 | 5.43 | match |

Geometric means of x over the files with both numbers:

- cold: **12.3x** over 40 files (pydyn faster on 40; range 1.18x to 87x)
- warm: **14.0x** over 40 files (pydyn faster on 40; range 3.68x to 109x)
- warm excl. pre: **12.8x** over 40 files (pydyn faster on 40; range 1.26x to 113x)

## pydyn in Octave mode with Dynare's bugs reproduced: the path the `match` verdicts were obtained on

| area | file | Octave cold | pydyn cold | x | Octave warm | pydyn warm | x | Octave warm excl. pre | pydyn warm excl. pre | x |
|---|---|---|---|---|---|---|---|---|---|---|
| VAR / PAC models | `pac/trend-component-1/example1` | 15.81 | 1.04 | 15.15 | 16.37 | 1.02 | 16.03 | 16.22 | 1.00 | 16.23 |
| VAR / PAC models | `pac/trend-component-2/example1` | 18.92 | 1.14 | 16.66 | 18.97 | 1.12 | 16.90 | 18.80 | 1.10 | 17.12 |
| VAR / PAC models | `pac/trend-component-5/example1` | 18.05 | 1.17 | 15.44 | 19.32 | 1.12 | 17.23 | 19.14 | 1.10 | 17.41 |
| block / bytecode | `block_bytecode/lola_solve_one_boundary` | 38.00 | 4.30 | 8.83 | 41.13 | 4.05 | 10.16 | 40.79 | 3.76 | 10.84 |
| decision rules | `decision_rules/first_order/walsh` | 89.77 | 20.39 | 4.40 | 89.95 | 20.72 | 4.34 | 77.89 | 20.54 | 3.79 |
| decision rules | `decision_rules/k_order/burnside_k_order` | 5.41 | 4.65 | 1.16 | 4.88 | 0.33 | 14.99 | 4.71 | 0.31 | 15.28 |
| decision rules | `decision_rules/third_order/FV2011` | 17.21 | 7.49 | 2.30 | 11.21 | 7.46 | 1.50 | 11.02 | 7.43 | 1.48 |
| estimation | `estimation/fs2000_with_weibull_prior` | 103 | 8.18 | 12.65 | 108 | 8.12 | 13.35 | 108 | 8.09 | 13.37 |
| estimation | `estimation/hssmc/dsge_base_hssmc` | 161 | 28.23 | 5.71 | 168 | 27.81 | 6.03 | 168 | 27.79 | 6.03 |
| estimation | `optimizers/fs2000_2` | 268 | 19.15 | 14.01 | 278 | 19.06 | 14.58 | 278 | 19.03 | 14.60 |
| extended path | `ep/hybrid/rs` | 211 | 58.65 | 3.59 | 223 | 56.18 | 3.96 | 219 | 56.09 | 3.90 |
| extended path | `ep/rbc2` | 6.35 | 0.55 | 11.60 | 5.99 | 0.53 | 11.39 | 4.53 | 0.51 | 8.97 |
| extended path | `ep/zeroshocks/rstrue` | 87.68 | 24.38 | 3.60 | 91.55 | 24.05 | 3.81 | 89.35 | 24.00 | 3.72 |
| forecasting | `conditional_forecasts/3/fs2000_conditional_forecast_initval` | 18.62 | 2.87 | 6.48 | 18.79 | 2.75 | 6.84 | 18.61 | 2.72 | 6.84 |
| forecasting | `conditional_forecasts/4/fs2000_conditional_forecast_histval` | 19.32 | 2.75 | 7.02 | 19.21 | 2.81 | 6.84 | 19.01 | 2.78 | 6.83 |
| forecasting | `conditional_forecasts/6/fs2000_cal` | 5.88 | 0.74 | 7.96 | 5.60 | 0.66 | 8.47 | 5.44 | 0.63 | 8.57 |
| identification | `identification/as2007/as2007_QT_equal_autocorr` | 16.89 | 2.72 | 6.21 | 17.00 | 2.65 | 6.43 | 16.82 | 2.63 | 6.40 |
| identification | `identification/correlated_errors/fs2000_corr` | 96.23 | 4.99 | 19.28 | 94.56 | 5.03 | 18.80 | 94.35 | 4.93 | 19.12 |
| identification | `identification/forward_looking/forward_looking_varobs_x` | 23.55 | 0.34 | 69.92 | 23.62 | 0.30 | 78.16 | 23.46 | 0.29 | 81.47 |
| kalman / smoother | `filter_step_ahead/trend_cycle_decomposition` | 58.59 | 6.56 | 8.93 | 58.97 | 6.58 | 8.96 | 58.81 | 6.56 | 8.96 |
| kalman / smoother | `smoother2histval/fs2000_smooth_stoch_simul` | 34.83 | 3.67 | 9.50 | 34.84 | 3.64 | 9.56 | 34.67 | 3.62 | 9.58 |
| model inversion | `model-inversion/nk-1/simulate` | 40.21 | 0.51 | 78.94 | 40.25 | 0.45 | 89.37 | 40.10 | 0.44 | 92.09 |
| model inversion | `model-inversion/nk-2/simulate` | 40.83 | 0.48 | 84.71 | 50.10 | 0.46 | 108.86 | 49.84 | 0.45 | 111.18 |
| moments | `conditional_variance_decomposition/example3` | 0.72 | 0.14 | 5.15 | 0.40 | 0.12 | 3.32 | 0.25 | 0.10 | 2.49 |
| moments | `moments/fs2000_post_moments` | 214 | 7.41 | 28.92 | 208 | 7.22 | 28.82 | 208 | 7.17 | 28.96 |
| nonlinear estimation | `particle/dsge_base_cpf` | 87.82 | 7.31 | 12.02 | 93.72 | 7.32 | 12.80 | 93.55 | 7.30 | 12.81 |
| occbin | `occbin/filter/NKM_0_std_shocks` | 17.12 | 1.68 | 10.20 | 16.77 | 1.63 | 10.27 | 16.60 | 1.59 | 10.44 |
| occbin | `occbin/model_irrcap_twoconstraints/dynrbc` | 55.76 | 2.27 | 24.58 | 62.09 | 2.23 | 27.80 | 61.91 | 2.20 | 28.11 |
| optimal policy | `discretionary_policy/dennis_1` | 0.52 | 0.08 | 6.63 | 0.22 | 0.06 | 3.70 | 0.07 | 0.05 | 1.51 |
| optimal policy | `optimal_policy/OSR/osr_example_obj_corr_non_stat_vars` | 22.61 | 9.46 | 2.39 | 23.58 | 9.22 | 2.56 | 23.41 | 9.15 | 2.56 |
| other | `data/mod1a` | 75.09 | 2.38 | 31.50 | 79.69 | 2.29 | 34.86 | 79.52 | 2.28 | 34.95 |
| other | `gradient/fs2000_numgrad_5` | 38.10 | 2.97 | 12.81 | 37.53 | 2.95 | 12.71 | 37.34 | 2.93 | 12.74 |
| perfect foresight | `deterministic_simulations/linear_approximation/sw` | 87.28 | 4.10 | 21.29 | 93.59 | 4.12 | 22.73 | 93.42 | 4.06 | 23.04 |
| perfect foresight | `deterministic_simulations/pfwee_homotopy_linearization` | 39.75 | 2.36 | 16.83 | 40.53 | 2.31 | 17.58 | 40.36 | 2.29 | 17.63 |
| sensitivity | `gsa/ls2003prior` | 62.93 | 25.09 | 2.51 | 66.66 | 25.05 | 2.66 | 66.50 | 25.03 | 2.66 |
| shock decomposition | `shock_decomposition/shock_decomp_backward` | 111 | 6.01 | 18.42 | 113 | 5.99 | 18.89 | 113 | 5.96 | 18.95 |
| steady state | `steady_state/fs2000_ssfile` | 1.62 | 0.13 | 12.50 | 1.42 | 0.09 | 15.64 | 1.26 | 0.06 | 21.66 |
| steady state | `steady_state_operator/use_dll` | 1.66 | 0.08 | 20.70 | 1.20 | 0.06 | 21.71 | 0.06 | 0.04 | 1.35 |
| stochastic simulation | `stochastic_simulations/example2_simul_replic` | 4.82 | 0.16 | 29.66 | 4.48 | 0.13 | 34.22 | 4.33 | 0.11 | 38.39 |
| stochastic simulation | `stochastic_simulations/pruning/fs2000k3_p` | 1.54 | 0.32 | 4.78 | 1.25 | 0.24 | 5.18 | 1.08 | 0.20 | 5.36 |

Geometric means of x over the files with both numbers:

- cold: **10.8x** over 40 files (pydyn faster on 40; range 1.16x to 85x)
- warm: **11.7x** over 40 files (pydyn faster on 40; range 1.50x to 109x)
- warm excl. pre: **10.7x** over 40 files (pydyn faster on 40; range 1.35x to 111x)

