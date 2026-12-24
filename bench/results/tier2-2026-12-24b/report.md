# Tier-2 timing, 24 December 2026, afternoon: before and after the round that changes the order of sums

Default path, one idle machine, same hour, one BLAS thread; seconds of a repeat call (median). Before: `pydyn-b0d228b/`; after: `pydyn/` (27bda42). Octave: 16 December, another machine (`tier2-2026-12-16b`), so those ratios are rough.

| | Before | After | Octave |
|---|---|---|---|
| First call, sum of 40 files | 163 | 87 | 2,218 |
| Repeat call, sum of 40 files | 154 | 71 | 2,283 |
| Repeat call, geometric mean over Octave | 19.5x | 36.3x | |

`lola_solve_one_boundary` is slower on purpose: the solver now follows Dynare's path where a block meets complex numbers.

| File | Before | After | Ratio | Octave |
|---|---|---|---|---|
| `occbin/model_irrcap_twoconstraints/dynrbc` | 2.18 | 0.17 | 12.59x | 62.1 |
| `occbin/filter/NKM_0_std_shocks` | 1.52 | 0.18 | 8.50x | 16.8 |
| `ep/zeroshocks/rstrue` | 19.52 | 2.47 | 7.90x | 91.5 |
| `ep/hybrid/rs` | 39.56 | 5.29 | 7.47x | 222.6 |
| `ep/rbc2` | 0.38 | 0.11 | 3.50x | 6.0 |
| `gradient/fs2000_numgrad_5` | 1.63 | 0.48 | 3.42x | 37.5 |
| `data/mod1a` | 1.47 | 0.52 | 2.82x | 79.7 |
| `deterministic_simulations/linear_approximation/sw` | 1.63 | 0.59 | 2.73x | 93.6 |
| `optimizers/fs2000_2` | 7.15 | 2.70 | 2.65x | 278.0 |
| `moments/fs2000_post_moments` | 4.82 | 1.86 | 2.59x | 208.0 |
| `stochastic_simulations/pruning/fs2000k3_p` | 0.22 | 0.09 | 2.54x | 1.3 |
| `filter_step_ahead/trend_cycle_decomposition` | 3.92 | 1.57 | 2.50x | 59.0 |
| `conditional_forecasts/3/fs2000_conditional_forecast_initval` | 1.94 | 0.87 | 2.22x | 18.8 |
| `conditional_forecasts/4/fs2000_conditional_forecast_histval` | 1.88 | 0.92 | 2.03x | 19.2 |
| `decision_rules/first_order/walsh` | 19.18 | 9.72 | 1.97x | 89.9 |
| `estimation/hssmc/dsge_base_hssmc` | 9.27 | 4.73 | 1.96x | 167.8 |
| `estimation/fs2000_with_weibull_prior` | 3.58 | 2.03 | 1.76x | 108.3 |
| `model-inversion/nk-1/simulate` | 0.61 | 0.36 | 1.70x | 40.3 |
| `decision_rules/third_order/FV2011` | 1.18 | 0.70 | 1.69x | 11.2 |
| `model-inversion/nk-2/simulate` | 0.52 | 0.31 | 1.65x | 50.1 |
| `smoother2histval/fs2000_smooth_stoch_simul` | 1.99 | 1.24 | 1.61x | 34.8 |
| `conditional_forecasts/6/fs2000_cal` | 0.46 | 0.31 | 1.48x | 5.6 |
| `steady_state_operator/use_dll` | 0.06 | 0.04 | 1.46x | 1.2 |
| `discretionary_policy/dennis_1` | 0.06 | 0.04 | 1.44x | 0.2 |
| `gsa/ls2003prior` | 9.54 | 6.81 | 1.40x | 66.7 |
| `identification/correlated_errors/fs2000_corr` | 5.94 | 4.50 | 1.32x | 94.6 |
| `steady_state/fs2000_ssfile` | 0.09 | 0.07 | 1.31x | 1.4 |
| `identification/as2007/as2007_QT_equal_autocorr` | 0.78 | 0.61 | 1.29x | 17.0 |
| `optimal_policy/OSR/osr_example_obj_corr_non_stat_vars` | 1.56 | 1.22 | 1.28x | 23.6 |
| `stochastic_simulations/example2_simul_replic` | 0.09 | 0.07 | 1.26x | 4.5 |
| `shock_decomposition/shock_decomp_backward` | 2.42 | 1.95 | 1.24x | 113.2 |
| `identification/forward_looking/forward_looking_varobs_x` | 0.34 | 0.28 | 1.21x | 23.6 |
| `deterministic_simulations/pfwee_homotopy_linearization` | 1.89 | 1.61 | 1.18x | 40.5 |
| `particle/dsge_base_cpf` | 1.01 | 0.89 | 1.13x | 93.7 |
| `pac/trend-component-5/example1` | 0.46 | 0.41 | 1.13x | 19.3 |
| `conditional_variance_decomposition/example3` | 0.11 | 0.10 | 1.13x | 0.4 |
| `decision_rules/k_order/burnside_k_order` | 0.26 | 0.24 | 1.08x | 4.9 |
| `pac/trend-component-1/example1` | 0.39 | 0.38 | 1.01x | 16.4 |
| `pac/trend-component-2/example1` | 0.41 | 0.41 | 1.00x | 19.0 |
| `block_bytecode/lola_solve_one_boundary` | 3.49 | 14.25 | 0.25x | 41.1 |
