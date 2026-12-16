# Tier-2 timing: pydyn vs Dynare 7.2 / Octave 8.4

Single-threaded BLAS/OpenMP, idle machine, both engines timed here. Seconds. `cold` = first `dynare` call in a fresh
process; `warm` = median of the repeats in the same process (5 if the cold call took at most 60 s, else 2); `excl. pre` =
the warm call minus that engine's preprocessor time. `x` = Octave / pydyn (above 1: pydyn faster). Every file has the
acceptance verdict `match` in pydyn's Octave mode (Octave 8.4's arithmetic, Dynare's bugs reproduced).

## pydyn's default path (numpy/OpenBLAS arithmetic, Dynare's bugs corrected): what users run

| area | file | Octave cold | pydyn cold | x | Octave warm | pydyn warm | x | Octave warm excl. pre | pydyn warm excl. pre | x | verdict on this path |
|---|---|---|---|---|---|---|---|---|---|---|---|
| VAR / PAC models | `pac/trend-component-1/example1` | 15.81 | 1.29 | 12.28 | 16.37 | 1.40 | 11.67 | 16.22 | 1.37 | 11.83 | match |
| VAR / PAC models | `pac/trend-component-2/example1` | 18.92 | 1.45 | 13.01 | 18.97 | 1.50 | 12.67 | 18.80 | 1.47 | 12.80 | match |
| VAR / PAC models | `pac/trend-component-5/example1` | 18.05 | 1.35 | 13.39 | 19.32 | 1.42 | 13.65 | 19.14 | 1.38 | 13.87 | match |
| block / bytecode | `block_bytecode/lola_solve_one_boundary` | 38.00 | 4.79 | 7.93 | 41.13 | 4.89 | 8.42 | 40.79 | 4.49 | 9.08 | match |
| decision rules | `decision_rules/first_order/walsh` | 89.77 | 21.93 | 4.09 | 89.95 | 20.40 | 4.41 | 77.89 | 20.17 | 3.86 | match |
| decision rules | `decision_rules/k_order/burnside_k_order` | 5.41 | 4.85 | 1.11 | 4.88 | 0.35 | 14.02 | 4.71 | 0.32 | 14.53 | match |
| decision rules | `decision_rules/third_order/FV2011` | 17.21 | 1.28 | 13.43 | 11.21 | 1.16 | 9.70 | 11.02 | 1.12 | 9.85 | match |
| estimation | `estimation/fs2000_with_weibull_prior` | 103 | 7.82 | 13.23 | 108 | 7.01 | 15.44 | 108 | 6.98 | 15.49 | partial |
| estimation | `estimation/hssmc/dsge_base_hssmc` | 161 | 21.00 | 7.67 | 168 | 22.06 | 7.61 | 168 | 22.04 | 7.61 | wrong |
| estimation | `optimizers/fs2000_2` | 268 | 14.64 | 18.32 | 278 | 14.15 | 19.64 | 278 | 14.11 | 19.68 | partial |
| extended path | `ep/hybrid/rs` | 211 | 61.50 | 3.43 | 223 | 57.83 | 3.85 | 219 | 57.74 | 3.79 | match |
| extended path | `ep/rbc2` | 6.35 | 0.68 | 9.27 | 5.99 | 0.60 | 10.07 | 4.53 | 0.57 | 7.95 | match |
| extended path | `ep/zeroshocks/rstrue` | 87.68 | 26.39 | 3.32 | 91.55 | 25.98 | 3.52 | 89.35 | 25.94 | 3.45 | match |
| forecasting | `conditional_forecasts/3/fs2000_conditional_forecast_initval` | 18.62 | 3.25 | 5.73 | 18.79 | 2.92 | 6.43 | 18.61 | 2.89 | 6.44 | match |
| forecasting | `conditional_forecasts/4/fs2000_conditional_forecast_histval` | 19.32 | 3.37 | 5.73 | 19.21 | 3.06 | 6.28 | 19.01 | 3.02 | 6.28 | match |
| forecasting | `conditional_forecasts/6/fs2000_cal` | 5.88 | 0.79 | 7.48 | 5.60 | 0.75 | 7.43 | 5.44 | 0.72 | 7.56 | match |
| identification | `identification/as2007/as2007_QT_equal_autocorr` | 16.89 | 1.11 | 15.23 | 17.00 | 0.93 | 18.33 | 16.82 | 0.91 | 18.56 | match |
| identification | `identification/correlated_errors/fs2000_corr` | 96.23 | 5.63 | 17.08 | 94.56 | 5.36 | 17.64 | 94.35 | 5.26 | 17.95 | match |
| identification | `identification/forward_looking/forward_looking_varobs_x` | 23.55 | 0.69 | 34.32 | 23.62 | 0.31 | 75.56 | 23.46 | 0.30 | 79.20 | match |
| kalman / smoother | `filter_step_ahead/trend_cycle_decomposition` | 58.59 | 4.99 | 11.75 | 58.97 | 5.12 | 11.51 | 58.81 | 5.11 | 11.51 | wrong |
| kalman / smoother | `smoother2histval/fs2000_smooth_stoch_simul` | 34.83 | 3.42 | 10.18 | 34.84 | 2.86 | 12.19 | 34.67 | 2.82 | 12.28 | partial |
| model inversion | `model-inversion/nk-1/simulate` | 40.21 | 0.54 | 74.15 | 40.25 | 0.52 | 77.73 | 40.10 | 0.50 | 80.39 | match |
| model inversion | `model-inversion/nk-2/simulate` | 40.83 | 0.51 | 79.57 | 50.10 | 0.48 | 104.57 | 49.84 | 0.46 | 107.50 | match |
| moments | `conditional_variance_decomposition/example3` | 0.72 | 0.19 | 3.72 | 0.40 | 0.14 | 2.83 | 0.25 | 0.11 | 2.24 | match |
| moments | `moments/fs2000_post_moments` | 214 | 7.10 | 30.17 | 208 | 6.28 | 33.09 | 208 | 6.24 | 33.28 | partial |
| nonlinear estimation | `particle/dsge_base_cpf` | 87.82 | 7.75 | 11.34 | 93.72 | 7.89 | 11.88 | 93.55 | 7.86 | 11.90 | match |
| occbin | `occbin/filter/NKM_0_std_shocks` | 17.12 | 2.26 | 7.57 | 16.77 | 1.81 | 9.27 | 16.60 | 1.76 | 9.43 | match |
| occbin | `occbin/model_irrcap_twoconstraints/dynrbc` | 55.76 | 2.75 | 20.31 | 62.09 | 2.54 | 24.46 | 61.91 | 2.50 | 24.76 | match |
| optimal policy | `discretionary_policy/dennis_1` | 0.52 | 0.09 | 5.99 | 0.22 | 0.06 | 3.47 | 0.07 | 0.05 | 1.51 | match |
| optimal policy | `optimal_policy/OSR/osr_example_obj_corr_non_stat_vars` | 22.61 | 2.31 | 9.80 | 23.58 | 2.32 | 10.16 | 23.41 | 2.24 | 10.44 | wrong |
| other | `data/mod1a` | 75.09 | 2.69 | 27.92 | 79.69 | 2.39 | 33.41 | 79.52 | 2.37 | 33.52 | partial |
| other | `gradient/fs2000_numgrad_5` | 38.10 | 2.65 | 14.40 | 37.53 | 2.57 | 14.63 | 37.34 | 2.54 | 14.73 | partial |
| perfect foresight | `deterministic_simulations/linear_approximation/sw` | 87.28 | 5.32 | 16.39 | 93.59 | 4.94 | 18.93 | 93.42 | 4.87 | 19.17 | match |
| perfect foresight | `deterministic_simulations/pfwee_homotopy_linearization` | 39.75 | 2.10 | 18.90 | 40.53 | 2.43 | 16.70 | 40.36 | 2.40 | 16.81 | match |
| sensitivity | `gsa/ls2003prior` | 62.93 | 19.89 | 3.16 | 66.66 | 20.80 | 3.20 | 66.50 | 20.78 | 3.20 | match |
| shock decomposition | `shock_decomposition/shock_decomp_backward` | 111 | 8.33 | 13.29 | 113 | 8.48 | 13.34 | 113 | 8.45 | 13.38 | match |
| steady state | `steady_state/fs2000_ssfile` | 1.62 | 0.15 | 10.46 | 1.42 | 0.10 | 14.22 | 1.26 | 0.06 | 20.45 | match |
| steady state | `steady_state_operator/use_dll` | 1.66 | 0.09 | 18.35 | 1.20 | 0.07 | 16.60 | 0.06 | 0.05 | 1.08 | match |
| stochastic simulation | `stochastic_simulations/example2_simul_replic` | 4.82 | 0.16 | 30.24 | 4.48 | 0.14 | 33.01 | 4.33 | 0.11 | 38.26 | match |
| stochastic simulation | `stochastic_simulations/pruning/fs2000k3_p` | 1.54 | 0.35 | 4.42 | 1.25 | 0.27 | 4.68 | 1.08 | 0.23 | 4.77 | match |

Geometric means of x over the files with both numbers:

- cold: **11.0x** over 40 files (pydyn faster on 40; range 1.11x to 80x)
- warm: **12.4x** over 40 files (pydyn faster on 40; range 2.83x to 105x)
- warm excl. pre: **11.4x** over 40 files (pydyn faster on 40; range 1.08x to 107x)

## pydyn in Octave mode with Dynare's bugs reproduced: the path the `match` verdicts were obtained on

| area | file | Octave cold | pydyn cold | x | Octave warm | pydyn warm | x | Octave warm excl. pre | pydyn warm excl. pre | x |
|---|---|---|---|---|---|---|---|---|---|---|
| VAR / PAC models | `pac/trend-component-1/example1` | 15.81 | 1.11 | 14.21 | 16.37 | 1.16 | 14.06 | 16.22 | 1.14 | 14.25 |
| VAR / PAC models | `pac/trend-component-2/example1` | 18.92 | 1.52 | 12.42 | 18.97 | 1.27 | 14.92 | 18.80 | 1.25 | 15.09 |
| VAR / PAC models | `pac/trend-component-5/example1` | 18.05 | 1.49 | 12.13 | 19.32 | 1.47 | 13.14 | 19.14 | 1.44 | 13.33 |
| block / bytecode | `block_bytecode/lola_solve_one_boundary` | 38.00 | 4.76 | 7.99 | 41.13 | 4.61 | 8.93 | 40.79 | 4.26 | 9.57 |
| decision rules | `decision_rules/first_order/walsh` | 89.77 | 22.57 | 3.98 | 89.95 | 21.93 | 4.10 | 77.89 | 21.73 | 3.58 |
| decision rules | `decision_rules/k_order/burnside_k_order` | 5.41 | 4.92 | 1.10 | 4.88 | 0.36 | 13.42 | 4.71 | 0.34 | 13.81 |
| decision rules | `decision_rules/third_order/FV2011` | 17.21 | 8.91 | 1.93 | 11.21 | 8.09 | 1.39 | 11.02 | 8.05 | 1.37 |
| estimation | `estimation/fs2000_with_weibull_prior` | 103 | 8.18 | 12.65 | 108 | 8.05 | 13.46 | 108 | 8.02 | 13.48 |
| estimation | `estimation/hssmc/dsge_base_hssmc` | 161 | 25.95 | 6.21 | 168 | 26.67 | 6.29 | 168 | 26.64 | 6.29 |
| estimation | `optimizers/fs2000_2` | 268 | 18.43 | 14.55 | 278 | 18.51 | 15.02 | 278 | 18.48 | 15.03 |
| extended path | `ep/hybrid/rs` | 211 | 60.10 | 3.51 | 223 | 58.18 | 3.83 | 219 | 58.09 | 3.77 |
| extended path | `ep/rbc2` | 6.35 | 0.64 | 9.97 | 5.99 | 0.62 | 9.68 | 4.53 | 0.59 | 7.64 |
| extended path | `ep/zeroshocks/rstrue` | 87.68 | 25.92 | 3.38 | 91.55 | 25.24 | 3.63 | 89.35 | 25.20 | 3.55 |
| forecasting | `conditional_forecasts/3/fs2000_conditional_forecast_initval` | 18.62 | 3.02 | 6.16 | 18.79 | 3.03 | 6.21 | 18.61 | 2.99 | 6.21 |
| forecasting | `conditional_forecasts/4/fs2000_conditional_forecast_histval` | 19.32 | 2.80 | 6.89 | 19.21 | 2.87 | 6.69 | 19.01 | 2.84 | 6.69 |
| forecasting | `conditional_forecasts/6/fs2000_cal` | 5.88 | 0.79 | 7.41 | 5.60 | 0.70 | 8.05 | 5.44 | 0.66 | 8.21 |
| identification | `identification/as2007/as2007_QT_equal_autocorr` | 16.89 | 2.32 | 7.28 | 17.00 | 2.33 | 7.29 | 16.82 | 2.31 | 7.27 |
| identification | `identification/correlated_errors/fs2000_corr` | 96.23 | 5.05 | 19.07 | 94.56 | 5.27 | 17.96 | 94.35 | 5.16 | 18.28 |
| identification | `identification/forward_looking/forward_looking_varobs_x` | 23.55 | 0.37 | 64.28 | 23.62 | 0.31 | 75.26 | 23.46 | 0.30 | 78.89 |
| kalman / smoother | `filter_step_ahead/trend_cycle_decomposition` | 58.59 | 6.50 | 9.01 | 58.97 | 6.48 | 9.10 | 58.81 | 6.47 | 9.10 |
| kalman / smoother | `smoother2histval/fs2000_smooth_stoch_simul` | 34.83 | 3.67 | 9.48 | 34.84 | 3.39 | 10.27 | 34.67 | 3.37 | 10.30 |
| model inversion | `model-inversion/nk-1/simulate` | 40.21 | 0.53 | 75.66 | 40.25 | 0.51 | 78.95 | 40.10 | 0.50 | 80.92 |
| model inversion | `model-inversion/nk-2/simulate` | 40.83 | 0.50 | 81.39 | 50.10 | 0.52 | 95.83 | 49.84 | 0.51 | 98.06 |
| moments | `conditional_variance_decomposition/example3` | 0.72 | 0.22 | 3.26 | 0.40 | 0.15 | 2.73 | 0.25 | 0.11 | 2.18 |
| moments | `moments/fs2000_post_moments` | 214 | 7.38 | 29.04 | 208 | 7.41 | 28.06 | 208 | 7.37 | 28.20 |
| nonlinear estimation | `particle/dsge_base_cpf` | 87.82 | 7.93 | 11.07 | 93.72 | 8.00 | 11.71 | 93.55 | 7.98 | 11.73 |
| occbin | `occbin/filter/NKM_0_std_shocks` | 17.12 | 1.88 | 9.13 | 16.77 | 1.86 | 9.04 | 16.60 | 1.80 | 9.23 |
| occbin | `occbin/model_irrcap_twoconstraints/dynrbc` | 55.76 | 3.13 | 17.81 | 62.09 | 2.66 | 23.33 | 61.91 | 2.62 | 23.64 |
| optimal policy | `discretionary_policy/dennis_1` | 0.52 | 0.09 | 5.75 | 0.22 | 0.07 | 3.03 | 0.07 | 0.06 | 1.26 |
| optimal policy | `optimal_policy/OSR/osr_example_obj_corr_non_stat_vars` | 22.61 | 9.27 | 2.44 | 23.58 | 8.77 | 2.69 | 23.41 | 8.69 | 2.69 |
| other | `data/mod1a` | 75.09 | 2.91 | 25.85 | 79.69 | 2.38 | 33.52 | 79.52 | 2.36 | 33.67 |
| other | `gradient/fs2000_numgrad_5` | 38.10 | 4.06 | 9.39 | 37.53 | 3.19 | 11.75 | 37.34 | 3.17 | 11.79 |
| perfect foresight | `deterministic_simulations/linear_approximation/sw` | 87.28 | 6.15 | 14.20 | 93.59 | 5.62 | 16.66 | 93.42 | 5.57 | 16.79 |
| perfect foresight | `deterministic_simulations/pfwee_homotopy_linearization` | 39.75 | 3.22 | 12.34 | 40.53 | 2.87 | 14.11 | 40.36 | 2.85 | 14.17 |
| sensitivity | `gsa/ls2003prior` | 62.93 | 26.34 | 2.39 | 66.66 | 27.87 | 2.39 | 66.50 | 27.85 | 2.39 |
| shock decomposition | `shock_decomposition/shock_decomp_backward` | 111 | 6.65 | 16.66 | 113 | 7.04 | 16.08 | 113 | 7.00 | 16.15 |
| steady state | `steady_state/fs2000_ssfile` | 1.62 | 0.15 | 10.82 | 1.42 | 0.10 | 13.62 | 1.26 | 0.08 | 16.77 |
| steady state | `steady_state_operator/use_dll` | 1.66 | 0.09 | 19.06 | 1.20 | 0.06 | 18.64 | 0.06 | 0.05 | 1.11 |
| stochastic simulation | `stochastic_simulations/example2_simul_replic` | 4.82 | 0.16 | 30.48 | 4.48 | 0.13 | 33.97 | 4.33 | 0.12 | 37.35 |
| stochastic simulation | `stochastic_simulations/pruning/fs2000k3_p` | 1.54 | 0.38 | 4.04 | 1.25 | 0.31 | 4.04 | 1.08 | 0.25 | 4.35 |

Geometric means of x over the files with both numbers:

- cold: **9.7x** over 40 files (pydyn faster on 40; range 1.10x to 81x)
- warm: **10.7x** over 40 files (pydyn faster on 40; range 1.39x to 96x)
- warm excl. pre: **9.8x** over 40 files (pydyn faster on 40; range 1.11x to 98x)

