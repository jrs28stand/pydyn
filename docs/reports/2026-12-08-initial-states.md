# estimate_initial_states_endogenous_prior: scoping only, not ported (8 Dec 2026)

Status: no code was changed. The option stays refused (`pydyn/results_est.py`, `pydyn/analytic_derivation.py`).

## What was done

- Ran the target under Octave 8.4 with Dynare 7.2 (`tests/estimation/slice/fs2000_estimate_initial_states.mod`): 3 min 27 s, completes. The
  output has a new table "initial state variables" (m, k, y, P; prior `unif`, prior mean 0, pstdev 57735026.9190, i.e. bounds of +-1e8) and
  posterior means such as k 25.6236 (HPD 9.65 to 42.99), so the chain is not near-degenerate and the result depends on the random stream.
- Counted the touch points in Dynare 7.2 `matlab/`: lines mentioning `endo_init_vals`, `endo_initial_state`, `nendoinit` or
  `init_state` are in 17 files (dynare_estimation_init 19, set_prior 18, prior_posterior_statistics_core 12, do_parameter_initialization 10,
  get_all_parameters 8, GetPosteriorParametersStatistics 7, and 11 others with 2 to 6 each), plus the new files
  `init_state_endogenous_prior.m` (78 lines), `draw_init_state_from_smoother.m` (357), `set_init_state.m` (122), `get_init_state.m` (55),
  `get_init_state_prior.m` (58). `draw_init_state_from_smoother.m` uses `randn` and `rand` (lines 241, 274) and is called from
  `rotated_slice_sampler.m` (line 203) and, via `check_posterior_sampler_options.m` (lines 351-355), is forced on.
- The reference verdict of the target in `sweep_wb/_verdicts.json` is `refused` with no rows; the `_log` variant is `dynare-failed`.

## Why it is not done

Matching Octave's 50-draw slice chain needs every part to agree to the bit from the first likelihood evaluation: the parameter layout with
the initial states, the conditional likelihood and smoother start from `M_.endo_initial_state.values`, the endogenous prior (Lyapunov, SVD
rank cut), and the sampler's extra draws from the smoother with the same stream order. These cut across the estimation core that the
`skipped-partials` branch has just changed, and a partial port would change likelihood values for models that do not use the option.
I did not start the port rather than leave the core half changed. No claim in README or docs/CAPABILITIES_EVIDENCE.md changes.

## Suggested order for the port

1. `dynare_estimation_init.m` lines 95-120 (`endo_init_vals`, `nendoinit`, `lik_init = 2`, `Harvey_scale_factor = 0`), `set_prior.m`,
   `get_all_parameters.m`, `set_parameters_locally.m`, `do_parameter_initialization.m`: parameter layout; test against Octave dumps of
   `xparam1`, `bayestopt_`, `estim_params_`.
2. `dsge_likelihood.m` with `init_state_endogenous_prior.m` and `set_Kalman_starting_values.m`: likelihood at fixed parameters, compare
   to Octave to the bit.
3. `DsgeSmoother.m` start from `M_.endo_initial_state.values`.
4. `check_posterior_sampler_options.m`, `posterior_sampler_initialization.m`, `draw_init_state_from_smoother.m`: the stream-consuming part,
   compared draw by draw with Octave logs (a copy of the .m with logging, as done for `solve1.m`).
5. Result tables (`display_estimation_results_table.m`, `GetPosteriorParametersStatistics.m`, `fill_mh_mode.m`,
   `prior_posterior_statistics_core.m`).
