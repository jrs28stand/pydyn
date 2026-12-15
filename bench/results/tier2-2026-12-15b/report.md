# Tier-2 timing: pydyn vs Dynare 7.2 / Octave 8.4

Single-threaded BLAS/OpenMP, idle machine, both engines timed here. Seconds. `cold` = first `dynare` call in a fresh
process; `warm` = median of the repeats in the same process (5 if the cold call took at most 60 s, else 2); `excl. pre` =
the warm call minus that engine's preprocessor time. `x` = Octave / pydyn (above 1: pydyn faster). Every file has the
acceptance verdict `match` in pydyn's Octave mode (Octave 8.4's arithmetic, Dynare's bugs reproduced).

## pydyn's default path (numpy/OpenBLAS arithmetic, Dynare's bugs corrected): what users run

| area | file | Octave cold | pydyn cold | x | Octave warm | pydyn warm | x | Octave warm excl. pre | pydyn warm excl. pre | x | verdict on this path |
|---|---|---|---|---|---|---|---|---|---|---|---|
| VAR / PAC models | `pac/trend-component-1/example1` | 15.81 | 3.57 | 4.43 | 16.37 | 2.35 | 6.96 | 16.22 | 2.33 | 6.97 | match |
| VAR / PAC models | `pac/trend-component-2/example1` | 18.92 | 2.62 | 7.22 | 18.97 | 2.62 | 7.25 | 18.80 | 2.60 | 7.24 | match |
| VAR / PAC models | `pac/trend-component-5/example1` | 18.05 | 2.68 | 6.74 | 19.32 | 2.69 | 7.19 | 19.14 | 2.66 | 7.19 | match |
| block / bytecode | `block_bytecode/lola_solve_one_boundary` | 38.00 | 4.22 | 9.01 | 41.13 | 3.91 | 10.52 | 40.79 | 3.62 | 11.26 | match |
| decision rules | `decision_rules/first_order/walsh` | 89.77 | 19.75 | 4.54 | 89.95 | 20.03 | 4.49 | 77.89 | 19.83 | 3.93 | match |
| decision rules | `decision_rules/k_order/burnside_k_order` | 5.41 | 4.74 | 1.14 | 4.88 | 0.33 | 14.71 | 4.71 | 0.31 | 14.97 | match |
| decision rules | `decision_rules/third_order/FV2011` | 17.21 | 1.32 | 13.07 | 11.21 | 1.10 | 10.23 | 11.02 | 1.07 | 10.35 | match |
| estimation | `estimation/fs2000_with_weibull_prior` | 103 | 8.17 | 12.66 | 108 | 7.80 | 13.89 | 108 | 7.77 | 13.91 | partial |
| estimation | `estimation/hssmc/dsge_base_hssmc` | 161 | 19.00 | 8.48 | 168 | 19.61 | 8.56 | 168 | 19.58 | 8.56 | wrong |
| estimation | `optimizers/fs2000_2` | 268 | 13.29 | 20.18 | 278 | 13.18 | 21.09 | 278 | 13.15 | 21.12 | partial |
| extended path | `ep/hybrid/rs` | 211 | 59.49 | 3.54 | 223 | 56.91 | 3.91 | 219 | 56.83 | 3.85 | match |
| extended path | `ep/rbc2` | 6.35 | 0.56 | 11.25 | 5.99 | 0.55 | 10.87 | 4.53 | 0.53 | 8.58 | match |
| extended path | `ep/zeroshocks/rstrue` | 87.68 | 24.71 | 3.55 | 91.55 | 24.53 | 3.73 | 89.35 | 24.49 | 3.65 | match |
| forecasting | `conditional_forecasts/3/fs2000_conditional_forecast_initval` | 18.62 | 3.23 | 5.77 | 18.79 | 2.97 | 6.34 | 18.61 | 2.94 | 6.33 | match |
| forecasting | `conditional_forecasts/4/fs2000_conditional_forecast_histval` | 19.32 | 3.25 | 5.94 | 19.21 | 2.86 | 6.72 | 19.01 | 2.83 | 6.72 | match |
| forecasting | `conditional_forecasts/6/fs2000_cal` | 5.88 | 0.77 | 7.62 | 5.60 | 0.70 | 7.95 | 5.44 | 0.67 | 8.08 | match |
| identification | `identification/as2007/as2007_QT_equal_autocorr` | 16.89 | 1.10 | 15.41 | 17.00 | 0.98 | 17.37 | 16.82 | 0.96 | 17.51 | match |
| identification | `identification/correlated_errors/fs2000_corr` | 96.23 | 7.61 | 12.65 | 94.56 | 5.17 | 18.29 | 94.35 | 5.08 | 18.58 | match |
| identification | `identification/forward_looking/forward_looking_varobs_x` | 23.55 | 0.65 | 36.05 | 23.62 | 0.33 | 72.58 | 23.46 | 0.31 | 75.57 | match |
| kalman / smoother | `filter_step_ahead/trend_cycle_decomposition` | 58.59 | 5.28 | 11.09 | 58.97 | 4.74 | 12.44 | 58.81 | 4.73 | 12.44 | wrong |
| kalman / smoother | `smoother2histval/fs2000_smooth_stoch_simul` | 34.83 | 3.00 | 11.60 | 34.84 | 2.53 | 13.78 | 34.67 | 2.50 | 13.86 | partial |
| model inversion | `model-inversion/nk-1/simulate` | 40.21 | 0.52 | 77.77 | 40.25 | 0.49 | 82.96 | 40.10 | 0.47 | 84.92 | match |
| model inversion | `model-inversion/nk-2/simulate` | 40.83 | 0.48 | 85.73 | 50.10 | 0.48 | 104.46 | 49.84 | 0.46 | 107.49 | match |
| moments | `conditional_variance_decomposition/example3` | 0.72 | 0.15 | 4.86 | 0.40 | 0.12 | 3.33 | 0.25 | 0.10 | 2.48 | match |
| moments | `moments/fs2000_post_moments` | 214 | 6.49 | 33.04 | 208 | 6.09 | 34.16 | 208 | 6.04 | 34.37 | partial |
| nonlinear estimation | `particle/dsge_base_cpf` | 87.82 | 7.82 | 11.22 | 93.72 | 7.25 | 12.93 | 93.55 | 7.23 | 12.95 | match |
| occbin | `occbin/filter/NKM_0_std_shocks` | 17.12 | 1.87 | 9.14 | 16.77 | 1.71 | 9.81 | 16.60 | 1.66 | 10.03 | match |
| occbin | `occbin/model_irrcap_twoconstraints/dynrbc` | 55.76 | 2.37 | 23.54 | 62.09 | 2.30 | 26.95 | 61.91 | 2.27 | 27.30 | match |
| optimal policy | `discretionary_policy/dennis_1` | 0.52 | 0.08 | 6.17 | 0.22 | 0.06 | 3.46 | 0.07 | 0.05 | 1.40 | match |
| optimal policy | `optimal_policy/OSR/osr_example_obj_corr_non_stat_vars` | 22.61 | 2.24 | 10.09 | 23.58 | 2.23 | 10.59 | 23.41 | 2.16 | 10.84 | wrong |
| other | `data/mod1a` | 75.09 | 2.62 | 28.70 | 79.69 | 2.05 | 38.95 | 79.52 | 2.03 | 39.10 | partial |
| other | `gradient/fs2000_numgrad_5` | 38.10 | 2.47 | 15.43 | 37.53 | 2.45 | 15.31 | 37.34 | 2.42 | 15.41 | partial |
| perfect foresight | `deterministic_simulations/linear_approximation/sw` | 87.28 | 4.49 | 19.43 | 93.59 | 4.12 | 22.73 | 93.42 | 4.07 | 22.93 | match |
| perfect foresight | `deterministic_simulations/pfwee_homotopy_linearization` | 39.75 | 3.64 | 10.91 | 40.53 | 3.74 | 10.83 | 40.36 | 3.73 | 10.82 | match |
| sensitivity | `gsa/ls2003prior` | 62.93 | 18.18 | 3.46 | 66.66 | 18.17 | 3.67 | 66.50 | 18.14 | 3.66 | match |
| shock decomposition | `shock_decomposition/shock_decomp_backward` | 111 | 13.75 | 8.05 | 113 | 13.87 | 8.16 | 113 | 13.84 | 8.17 | match |
| steady state | `steady_state/fs2000_ssfile` | 1.62 | 0.13 | 12.36 | 1.42 | 0.10 | 14.07 | 1.26 | 0.07 | 17.75 | match |
| steady state | `steady_state_operator/use_dll` | 1.66 | 0.09 | 18.23 | 1.20 | 0.07 | 18.19 | 0.06 | 0.05 | 1.08 | match |
| stochastic simulation | `stochastic_simulations/example2_simul_replic` | 4.82 | 0.16 | 29.95 | 4.48 | 0.13 | 33.77 | 4.33 | 0.11 | 37.73 | match |
| stochastic simulation | `stochastic_simulations/pruning/fs2000k3_p` | 1.54 | 0.44 | 3.47 | 1.25 | 0.27 | 4.61 | 1.08 | 0.23 | 4.65 | match |

Geometric means of x over the files with both numbers:

- cold: **10.6x** over 40 files (pydyn faster on 40; range 1.14x to 86x)
- warm: **12.2x** over 40 files (pydyn faster on 40; range 3.33x to 104x)
- warm excl. pre: **11.1x** over 40 files (pydyn faster on 40; range 1.08x to 107x)

## pydyn in Octave mode with Dynare's bugs reproduced: the path the `match` verdicts were obtained on

| area | file | Octave cold | pydyn cold | x | Octave warm | pydyn warm | x | Octave warm excl. pre | pydyn warm excl. pre | x |
|---|---|---|---|---|---|---|---|---|---|---|
| VAR / PAC models | `pac/trend-component-1/example1` | 15.81 | 1.85 | 8.57 | 16.37 | 1.83 | 8.96 | 16.22 | 1.81 | 8.99 |
| VAR / PAC models | `pac/trend-component-2/example1` | 18.92 | 2.08 | 9.08 | 18.97 | 2.10 | 9.05 | 18.80 | 2.07 | 9.10 |
| VAR / PAC models | `pac/trend-component-5/example1` | 18.05 | 2.04 | 8.84 | 19.32 | 1.94 | 9.96 | 19.14 | 1.92 | 9.98 |
| block / bytecode | `block_bytecode/lola_solve_one_boundary` | 38.00 | 4.84 | 7.86 | 41.13 | 4.19 | 9.81 | 40.79 | 3.89 | 10.49 |
| decision rules | `decision_rules/first_order/walsh` | 89.77 | 23.24 | 3.86 | 89.95 | 21.72 | 4.14 | 77.89 | 21.44 | 3.63 |
| decision rules | `decision_rules/k_order/burnside_k_order` | 5.41 | 4.63 | 1.17 | 4.88 | 0.33 | 14.67 | 4.71 | 0.31 | 15.00 |
| decision rules | `decision_rules/third_order/FV2011` | 17.21 | 7.92 | 2.17 | 11.21 | 7.56 | 1.48 | 11.02 | 7.53 | 1.46 |
| estimation | `estimation/fs2000_with_weibull_prior` | 103 | 10.26 | 10.08 | 108 | 9.07 | 11.94 | 108 | 9.05 | 11.96 |
| estimation | `estimation/hssmc/dsge_base_hssmc` | 161 | 28.70 | 5.61 | 168 | 27.40 | 6.13 | 168 | 27.38 | 6.12 |
| estimation | `optimizers/fs2000_2` | 268 | 19.58 | 13.70 | 278 | 19.54 | 14.23 | 278 | 19.51 | 14.24 |
| extended path | `ep/hybrid/rs` | 211 | 58.99 | 3.57 | 223 | 56.34 | 3.95 | 219 | 56.24 | 3.89 |
| extended path | `ep/rbc2` | 6.35 | 0.57 | 11.09 | 5.99 | 0.55 | 10.98 | 4.53 | 0.53 | 8.60 |
| extended path | `ep/zeroshocks/rstrue` | 87.68 | 24.63 | 3.56 | 91.55 | 24.52 | 3.73 | 89.35 | 24.46 | 3.65 |
| forecasting | `conditional_forecasts/3/fs2000_conditional_forecast_initval` | 18.62 | 2.81 | 6.63 | 18.79 | 2.74 | 6.86 | 18.61 | 2.71 | 6.86 |
| forecasting | `conditional_forecasts/4/fs2000_conditional_forecast_histval` | 19.32 | 2.90 | 6.66 | 19.21 | 2.81 | 6.85 | 19.01 | 2.78 | 6.84 |
| forecasting | `conditional_forecasts/6/fs2000_cal` | 5.88 | 0.72 | 8.15 | 5.60 | 0.70 | 7.98 | 5.44 | 0.68 | 8.04 |
| identification | `identification/as2007/as2007_QT_equal_autocorr` | 16.89 | 2.75 | 6.14 | 17.00 | 2.78 | 6.12 | 16.82 | 2.76 | 6.09 |
| identification | `identification/correlated_errors/fs2000_corr` | 96.23 | 5.26 | 18.30 | 94.56 | 5.15 | 18.37 | 94.35 | 5.05 | 18.69 |
| identification | `identification/forward_looking/forward_looking_varobs_x` | 23.55 | 0.34 | 68.90 | 23.62 | 0.32 | 74.87 | 23.46 | 0.30 | 78.00 |
| kalman / smoother | `filter_step_ahead/trend_cycle_decomposition` | 58.59 | 6.79 | 8.63 | 58.97 | 6.62 | 8.91 | 58.81 | 6.61 | 8.90 |
| kalman / smoother | `smoother2histval/fs2000_smooth_stoch_simul` | 34.83 | 3.69 | 9.44 | 34.84 | 3.55 | 9.82 | 34.67 | 3.52 | 9.85 |
| model inversion | `model-inversion/nk-1/simulate` | 40.21 | 0.50 | 80.91 | 40.25 | 0.46 | 87.54 | 40.10 | 0.45 | 89.70 |
| model inversion | `model-inversion/nk-2/simulate` | 40.83 | 0.51 | 79.96 | 50.10 | 0.50 | 100.68 | 49.84 | 0.48 | 103.26 |
| moments | `conditional_variance_decomposition/example3` | 0.72 | 0.15 | 4.90 | 0.40 | 0.12 | 3.42 | 0.25 | 0.10 | 2.52 |
| moments | `moments/fs2000_post_moments` | 214 | 7.68 | 27.91 | 208 | 8.13 | 25.57 | 208 | 8.09 | 25.67 |
| nonlinear estimation | `particle/dsge_base_cpf` | 87.82 | 7.62 | 11.53 | 93.72 | 7.59 | 12.35 | 93.55 | 7.57 | 12.37 |
| occbin | `occbin/filter/NKM_0_std_shocks` | 17.12 | 1.73 | 9.92 | 16.77 | 1.69 | 9.95 | 16.60 | 1.64 | 10.13 |
| occbin | `occbin/model_irrcap_twoconstraints/dynrbc` | 55.76 | 2.28 | 24.41 | 62.09 | 2.38 | 26.11 | 61.91 | 2.35 | 26.38 |
| optimal policy | `discretionary_policy/dennis_1` | 0.52 | 0.09 | 5.88 | 0.22 | 0.07 | 3.06 | 0.07 | 0.06 | 1.20 |
| optimal policy | `optimal_policy/OSR/osr_example_obj_corr_non_stat_vars` | 22.61 | 9.61 | 2.35 | 23.58 | 9.53 | 2.47 | 23.41 | 9.47 | 2.47 |
| other | `data/mod1a` | 75.09 | 2.34 | 32.03 | 79.69 | 2.31 | 34.55 | 79.52 | 2.29 | 34.65 |
| other | `gradient/fs2000_numgrad_5` | 38.10 | 3.01 | 12.65 | 37.53 | 3.01 | 12.48 | 37.34 | 2.98 | 12.53 |
| perfect foresight | `deterministic_simulations/linear_approximation/sw` | 87.28 | 4.23 | 20.61 | 93.59 | 4.20 | 22.27 | 93.42 | 4.16 | 22.46 |
| perfect foresight | `deterministic_simulations/pfwee_homotopy_linearization` | 39.75 | 4.64 | 8.57 | 40.53 | 4.37 | 9.28 | 40.36 | 4.35 | 9.27 |
| sensitivity | `gsa/ls2003prior` | 62.93 | 26.65 | 2.36 | 66.66 | 26.20 | 2.54 | 66.50 | 26.18 | 2.54 |
| shock decomposition | `shock_decomposition/shock_decomp_backward` | 111 | 11.17 | 9.91 | 113 | 11.01 | 10.28 | 113 | 10.98 | 10.29 |
| steady state | `steady_state/fs2000_ssfile` | 1.62 | 0.14 | 11.95 | 1.42 | 0.09 | 15.08 | 1.26 | 0.07 | 19.29 |
| steady state | `steady_state_operator/use_dll` | 1.66 | 0.09 | 18.87 | 1.20 | 0.06 | 18.55 | 0.06 | 0.05 | 1.11 |
| stochastic simulation | `stochastic_simulations/example2_simul_replic` | 4.82 | 0.21 | 22.53 | 4.48 | 0.14 | 32.74 | 4.33 | 0.12 | 36.19 |
| stochastic simulation | `stochastic_simulations/pruning/fs2000k3_p` | 1.54 | 0.36 | 4.32 | 1.25 | 0.25 | 5.08 | 1.08 | 0.20 | 5.31 |

Geometric means of x over the files with both numbers:

- cold: **9.6x** over 40 files (pydyn faster on 40; range 1.17x to 81x)
- warm: **10.5x** over 40 files (pydyn faster on 40; range 1.48x to 101x)
- warm excl. pre: **9.5x** over 40 files (pydyn faster on 40; range 1.11x to 103x)

