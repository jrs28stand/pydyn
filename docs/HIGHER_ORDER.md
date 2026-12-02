# Perturbation orders 3 and above: audit and status

Jacob's decision (2 Dec): offer every Dynare 7.2 feature that accepts `order >= 3` (in particular `> 3`) in full, as Dynare 7.2
does it under Octave 8.4. This file lists every place of Dynare 7.2's MATLAB code (`matlab/`), its MEX files
(`mex/sources/`) and its preprocessor that accepts or branches on a perturbation order of 3 or more, with what Dynare does,
what pydyn did before this pass, and what pydyn does now.

Sources read: `matlab/**/*.m` (grep for `options_.order`, `order >`, `order ==`, `k_order_*`, `local_state_space_iteration_*`,
`hybrid_order`, `pruning`), `mex/sources/{k_order_perturbation,k_order_simul,k_order_mean,k_order_welfare,
folded_to_unfolded_dr,local_state_space_iterations,libkordersim}`, `preprocessor/src/{ComputingTasks.cc,ModFile.cc,
ModelTree.hh}`.

## How Dynare computes and uses higher-order rules

- **Derivatives.** The preprocessor computes the dynamic model's derivatives up to the highest order any statement asks for
  (`stoch_simul`/`estimation`/... `order=k`, `extended_path(hybrid=k)` via `mod_file_struct.extended_path_hybrid_order`,
  `ModFile.cc`) and writes them as `dynamic_g1 ... dynamic_gk` (JSON: `hessian`, `third_derivative`, `4th_derivative`, ...;
  `ModelTree.hh`). The planner objective gets the same orders (`objective_g1 ... objective_gk`).
- **`k_order_solver`.** `stochastic_solvers.m` errors with "You need to set k_order_solver for order>2" unless
  `options_.k_order_solver` is set. The preprocessor sets it for any statement with `order >= 3` (`ComputingTasks.cc`:
  "implicit when order >= 3") and for `extended_path` with `hybrid > 2` (written *before* the call, so it stays set for the
  rest of the file).
- **Solution.** `k_order_pert.m` calls the `k_order_perturbation` MEX (C++ library) and stores `dr.g_0 ... dr.g_k` (folded
  tensors, Taylor coefficients pre-multiplied, `sigma` summed out), `dr.pruning` (unfolded `g_0..g_k` of the pruned
  rule) with `pruning`, and the named matrices `ghx ... ghuss` up to order 3 only.
- **Simulation (`simult_.m`).** `iorder > 3` or (`iorder == 3` and no pruning): the `k_order_simul` MEX (Fortran,
  `libkordersim`: Horner evaluation of the unfolded rule with BLAS `dgemv`; with pruning the pruned recursion over integer
  partitions, `simulate_pruning`, any order). Orders 1, 2 and pruned 3: MATLAB code. `k_order_simul` requires
  `options_.order == iorder`.

## Audit

Status: **done** = implemented as Dynare does it and tested against Octave 8.4; **as Dynare** = Dynare refuses or does
nothing and pydyn does the same; **parked** = left refused by decision; **gap** = not done (reason given).

| # | Feature (Dynare 7.2 file) | What Dynare does at order >= 3 | pydyn before | pydyn now |
|---|---|---|---|---|
| 1 | Model derivatives (`ModelTree.hh`, JSON) | orders 1..k as asked by the .mod file | orders 1-3 read; `max_deriv_order` counted g2, g3 only | (pending) |
| 2 | `k_order_perturbation` / `k_order_pert.m` | `dr.g_0..g_k`, `dr.pruning`, `ghx..ghuss` (to order 3) | C API took any order; model limited to 3 | (pending) |
| 3 | `stochastic_solvers.m` | error without `k_order_solver` at order > 2; `hessian_eq_zero` forces order 1 | preprocessor sets the option; checked | (pending) |
| 4 | `simult_.m` / `k_order_simul` MEX | Fortran MEX at order 3 unpruned and any order > 3 (pruned or not); error if `options_.order ~= iorder` | Python port at orders 1-3 (order 3 unpruned: same polynomial, different rounding, <= 7e-18); > 3 refused | (pending) |
| 5 | `stoch_simul` (`stoch_simul.m`) | solve, simulate (`periods`, `simul_replic`), simulated moments (`disp_moments.m`, variance decomposition by one-shock simulations), GIRFs (`irf.m`, `replic`), no `disp_dr` above order 2, theoretical moments: none at order 3 unpruned and none at any order > 3 (with or without pruning; `periods=0` then computes no moments) | refused above 3 | (pending) |
| 6 | Theoretical moments (`th_autocovariances.m`, `disp_th_moments*.m`) | `th_autocovariances` errors at order >= 3; pruned state space only for orders 2-3 (`+pruned_SS`, errors above 3) | as Dynare at 2-3 | (pending) |
| 7 | Pruning above order 3 | `stoch_simul`: accepted, `dr.pruning` computed, simulations through `simulate_pruning`; particle filters/estimation: error ("Pruning is not available for orders > 3", `dynare_estimation_init`, `initial_estimation_checks`); `pruned_state_space_system`: orders 1-3 only | refused above 3 | (pending) |
| 8 | `UnivariateSpectralDensity.m` | order > 1: message, nothing computed | as Dynare | as Dynare (order-independent above 1) |
| 9 | `disp_dr.m` (decision-rule printout) | only for order <= 2 | as Dynare | as Dynare |
| 10 | Forecasts (`+forecasts/stochastic_classical.m`, `+forecasts/run.m`) | order > 1: `forecast_replic` simulations through `simult_` (so `k_order_simul` at 3 unpruned and > 3); with `varexo_det` order > 2 errors (`simult_varexo_det.m`, `+forecasts/run.m`) | orders 1-3 (Python simulation) | (pending) |
| 11 | `evaluate_planner_objective.m` at order > 2 (Ramsey) | `k_order_welfare` MEX (C++: welfare derivatives `W_0..W_k`), `k_order_mean` MEX (Fortran: simulated unconditional mean over `ramsey.periods` minus `ramsey.drop`, draws `chol_S*randn(nxs,periods)`), conditional welfare by one-step `k_order_mean` from the two initial states; requires `ramsey_policy` ("The considered model must be a Ramsey-typed model !") | refused above 2 | (pending) |
| 12 | `k_order_welfare(dr, M_, options_)` called from .mod files | same MEX | not available | (pending) |
| 13 | Discretionary policy | `discretionary_policy.m` forces order 1; `stoch_simul` errors for `discretionary_policy` at order ~= 1 | as Dynare | as Dynare |
| 14 | `osr` (`+osr/run.m`) | order ~= 1: error | as Dynare | as Dynare |
| 15 | Extended path, `hybrid_order > 2` (`extended_path_initialization.m`, `solve_stochastic_perfect_foresight_model_{0,1}.m`) | `resol` at `options.order = hybrid_order` (k-order solver; the preprocessor set `k_order_solver`), correction `dr.g_0(inv_order_var)` on the lead block | refused (`hybrid >= 4`) | (pending) |
| 16 | Extended path `ep.stochastic.order` (tree depth) | not a perturbation order (any value) | done (rf3) | unchanged |
| 17 | Particle filters at order 3 (`non_linear_dsge_likelihood.m`, `iterate_law_of_motion.m`) | `local_state_space_iteration_3` MEX (Fortran; pruned with the 3-block state) for `sis`, `apf`, `cpf`, `gf`, `nlkf`, `gmf` | refused ("only order 2") | (pending) |
| 18 | Particle filters at order > 3 | `ReducedForm.use_k_order_solver`: `local_state_space_iteration_k` called with `zeros(exo_nbr,1)` as shocks: the MEX stops ("epsilon and yhat don't have the same number of columns") whenever there is more than one particle — **Dynare bug** | refused | (pending) |
| 19 | `local_state_space_iteration_k`, `folded_to_unfolded_dr` from .mod files | Fortran MEX | Python ports (rf7b) | (pending) |
| 20 | `local_state_space_iteration_3` from .mod files | Fortran MEX | Python port (rf4) | (pending) |
| 21 | `nonlinear_filter_initialization=2` at order >= 3 | `simult` of 5000 periods (so `k_order_simul` at 3 unpruned, > 3) | order 2 only | (pending) |
| 22 | Online estimation (`posterior_sampling_method='online'`, `online_auxiliary_filter.m`; `particle/dsge_base_Liu_West` at order 3) | Liu-West filter with `lssi_2/3/k` | not implemented at any order | (pending) |
| 23 | Posterior IRFs at order > 1 (`PosteriorIRF_core1.m`) | GIRFs through `irf.m` (`k_order_simul` at 3 unpruned / > 3) | order 2 (rf4) | (pending) |
| 24 | `moments_varendo` at order > 1 (`compute_moments_varendo.m`) | needs pruning (orders 2-3 via pruned state space); without pruning prints "Skipping computations" | order 2 | (pending) |
| 25 | `dynare_estimation_1.m` | no smoother at order > 1; no forecast at order > 2 with `varexo_det` | as Dynare at 2 | (pending) |
| 26 | Identification (`+identification`) | orders 1-3 (`get_perturbation_params_derivs`) | refused above 1 | **parked** (decision) |
| 27 | Method of moments (`+mom`): GMM orders 1-3 (pruning forced), SMM any order (`k_order_solver` forced above 2) | `method_of_moments` | not implemented at any order | gap (not an order question: the command is not ported) |
| 28 | `get_mean` (`get_mean_no_globals.m`) | order > 2: error "get_mean: order>2 not implemented" | (pending check) | (pending) |
| 29 | `simult_varexo_det.m` | order > 2: error | refused at 3 | as Dynare |
| 30 | `model_diagnostics.m` | order >= 2: evaluates `dynamic_g2` (no higher) | — | as Dynare (order-independent above 2) |
| 31 | Shock decompositions, conditional forecasts, smoother | first-order objects only (`ghx`, `ghu`); order-independent | — | unchanged |
| 32 | `endogenous_prior_restrictions.m`, `cli/prior.m` (`prior moments/irfs`) | set or test order 1 | — | unchanged |
| 33 | GSA (`+gsa/run.m`), OccBin (`+occbin/solver.m`), `partial_information`, `dr1_PI.m` | force order 1 | — | unchanged |

## Dynare bugs met

(filled in below as they are traced)

## Speed

(filled in below)
