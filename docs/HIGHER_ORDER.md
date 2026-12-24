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
| 1 | Model derivatives (`ModelTree.hh`, JSON) | orders 1..k as asked by the .mod file | orders 1-3 read; `max_deriv_order` counted g2, g3 only | **done**: every `<k>th_derivative` of the dynamic model and of the planner objective (`model._build`, `dynamic_sparse_derivs(k)`); values bit for bit Octave's `dynamic_gk` (checked to order 4 on `ho_rbc`) |
| 2 | `k_order_perturbation` / `k_order_pert.m` | `dr.g_0..g_k`, `dr.pruning` (unfolded), `ghx..ghuss` to order 3; error at order > 2 without `k_order_solver` | C API took any order; model limited to 3; `dr.pruning` refused | **done**: any order; `oo_.dr.pruning` with pruning (also at order 2 with `k_order_solver`), stale fields kept as Dynare keeps them |
| 3 | `stochastic_solvers.m` | error without `k_order_solver` at order > 2; `hessian_eq_zero` forces order 1 | as Dynare | as Dynare |
| 4 | `simult_.m` / `k_order_simul` MEX | Fortran MEX at order 3 unpruned and any order > 3, pruned or not (`simulate_pruning`); error if `options_.order ~= iorder` | Python port at orders 1-3 (order 3 unpruned: the same polynomial in another order of operations, <= 7e-18 apart); > 3 refused | **done**: Dynare's Fortran `k_order_simul` compiled into the library (`korder/build.sh`, `mex_capi.cc`), called by `pydyn.simulate` (hence stoch_simul's simulations, GIRFs, simulated moments and their one-shock variance decompositions, forecasts, `nonlinear_filter_initialization=2`) and by the interpreter's `simult_` / `k_order_simul`; orders 1, 2 and pruned 3 unchanged (Dynare's MATLAB recursions). Bit for bit on `ho_burnside` (orders 3-6, pruned and not) |
| 5 | `stoch_simul` (`stoch_simul.m`) | solve, simulate (`periods`, `simul_replic`), simulated moments (`disp_moments.m`, variance decomposition by one-shock simulations), GIRFs (`irf.m`, `replic`, `relative_irf`, `irf_shocks`), no `disp_dr` above order 2; theoretical moments: none at order 3 unpruned, none above 3 (with or without pruning) | refused above 3 | **done** (`decision_rules/k_order/burnside_k_order`, `optimal_policy/neo_growth_k_order`, `ho_burnside`, `ho_rbc`) |
| 6 | Theoretical moments (`th_autocovariances.m`, `disp_th_moments*.m`) | `th_autocovariances` errors at order >= 3; `stoch_simul` uses the pruned state space at orders 2-3 only | as Dynare at 2-3 | as Dynare (none above 3; `pydyn.theoretical_moments` refuses order > 3) |
| 7 | Pruning above order 3 | `stoch_simul`: accepted (`dr.pruning`, `simulate_pruning`); `pruned_state_space_system`: the order-3 system (its `if order > 2` branches); particle filters: error (`dynare_estimation_init.m`: "Higher order nonlinear filters are not compatible with pruning option.") | refused | **done**, as Dynare in each place |
| 8 | `UnivariateSpectralDensity.m` | order > 1: nothing | as Dynare | as Dynare |
| 9 | `disp_dr.m` | only for order <= 2 | as Dynare | as Dynare |
| 10 | Forecasts (`+forecasts/stochastic_classical.m`, `+forecasts/run.m`) | order > 1: `forecast_replic` simulations through `simult_`; with `varexo_det` order > 2 errors | orders 1-3 (Python simulation) | **done** (`k_order_simul` at 3 unpruned and above; `ho_burnside` order 4 bit for bit); `varexo_det` above order 2: Dynare's error |
| 11 | `evaluate_planner_objective.m` at order > 2 (Ramsey) | `k_order_welfare` MEX (C++), then `k_order_mean` MEX (Fortran): unconditional welfare = mean over `ramsey.periods` after `ramsey.drop` with `chol_S*randn(nxs,periods)`, conditional welfare from `get_initial_state`; non-Ramsey: "The considered model must be a Ramsey-typed model !" | refused above 2 (and `ramsey.periods/drop` refused) | **done**: Dynare's welfare classes (`approximation_welfare.cc`, `k_ord_objective.cc`) behind `pydyn_korder_welfare`, the planner objective's derivatives from the JSON (`objective_precomputed.cc` replaces `objective_m.cc`), `k_order_mean` compiled; `ramsey.periods/drop` honoured (`optimal_policy/neo_growth_ramsey_k_order`, `ho_ramsey` orders 3-4 incl. histval) |
| 12 | `k_order_welfare(dr, M_, options_)` from .mod files | same MEX | not available | **done** (interpreter builtin; `options_.ramsey_policy` now set as the preprocessor sets it) |
| 13 | Discretionary policy | `discretionary_policy.m` forces order 1; `stoch_simul` errors at order ~= 1 | as Dynare | as Dynare |
| 14 | `osr` (`+osr/run.m`) | order ~= 1: error | as Dynare | as Dynare |
| 15 | Extended path, `hybrid_order > 2` | `resol` at `options.order = hybrid_order` (k-order solver; the preprocessor sets `k_order_solver` for the rest of the file), correction `dr.g_0(inv_order_var)` | refused | **done** (`ep/burnside`, `ep/hybrid/rs`); hybrid 2 after a hybrid > 2 statement uses the k-order library, as Dynare |
| 16 | Extended path `ep.stochastic.order` (tree depth) | not a perturbation order | done (rf3) | unchanged |
| 17 | Particle filters at order 3 (`non_linear_dsge_likelihood.m`, `iterate_law_of_motion.m`) | `local_state_space_iteration_3` MEX, pruned with the three-block state (sis, apf, gf, nlkf, cpf, gmf) | refused ("only order 2") | **done**: Dynare's Fortran MEX; `ho_particle` (sis, pruned sis, apf, gf, nlkf, initialization 1 and 2) and `particle/local_state_space_iteration_3_test` bit for bit in Octave mode |
| 18 | Particle filters at order > 3 | `use_k_order_solver`: `folded_to_unfolded_dr` + `local_state_space_iteration_k`, but called with `zeros(exo_nbr,1)` as shocks: **Dynare bug** (below) | refused | **done**, bug fixed (`replicate_dynare_bugs` reproduces Dynare's stop) |
| 19 | `local_state_space_iteration_k`, `folded_to_unfolded_dr` from .mod files | Fortran MEX | Python ports (rf7b) | **done**: Dynare's MEX files (the Python ports remain as a fallback for a library built without gfortran) |
| 20 | `local_state_space_iteration_3` from .mod files | Fortran MEX | Python port (rf4) | **done**: Dynare's MEX file (fallback as above) |
| 21 | `nonlinear_filter_initialization=2` at order >= 3 | `simult` of 5000 periods on the full rule | order 2 only | **done** (`ho_particle`: pruned order 3, global stream continued bit for bit) |
| 22 | Online estimation (`posterior_sampling_method='online'`, `online_auxiliary_filter.m`; `particle/dsge_base_Liu_West` at order 3) | Liu-West filter with `lssi_2/3/k` | not implemented at any order | **gap**: the online (Liu & West) sampler is not ported at any order; the order-3 pieces it needs (`lssi_3`, `lssi_k`, the order-3 reduced form) are now there. Size: M (the filter, `parameters_particles_final.mat`, the posterior analysis of the particles as for hssmc) |
| 23 | Posterior IRFs at order > 1 (`PosteriorIRF_core1.m`) | GIRFs through `irf.m` | particle estimation at order 2 (rf4) | **done** at the estimation's order (not validated against Octave above 2: no reference MCMC run) |
| 24 | `moments_varendo` at order > 1 (`compute_moments_varendo.m`) | needs pruning: `pruned_state_space_system` (order-3 system above 3); else "Skipping computations" | order 2 | **done** (same remark as 23) |
| 25 | `dynare_estimation_1.m` | no smoother at order > 1; no forecast at order > 2 with `varexo_det` | as Dynare at 2 | as Dynare |
| 26 | Identification (`+identification`) | orders 1-3 | orders 1-3 | **done** (`tests/test_identification_order.py`; mistakes of Dynare's derivatives at order 3: `docs/METHOD_OF_MOMENTS.md`) |
| 27 | Method of moments (`+mom`): GMM orders 1-3 (pruning forced), SMM any order | `method_of_moments` | not implemented at any order | **done** (`docs/METHOD_OF_MOMENTS.md`; Dynare 7.2 itself stops at order 3, see there) |
| 28 | `get_mean` | order > 2: error | not ported (any order) | unchanged |
| 29 | `simult_varexo_det.m`; `varexo_det` with the k-order solver | order > 2: error; `k_order_perturbation` cannot evaluate a model with `varexo_det` (**Dynare bug**, below) | refused at 3 | as Dynare for the forecasts; the rule is computed (bug fixed, `replicate_dynare_bugs` reproduces it) |
| 30 | `model_diagnostics.m` | order >= 2: evaluates `dynamic_g2` | — | unchanged |
| 31 | Shock decompositions, conditional forecasts, smoother | first-order objects only | — | unchanged |
| 32 | `endogenous_prior_restrictions.m`, `cli/prior.m` | order 1 | — | unchanged |
| 33 | GSA, OccBin, `partial_information` | force order 1 | — | unchanged |

## Dynare bugs met

Fixed in pydyn and reproduced under `replicate_dynare_bugs`:

- `iterate_law_of_motion.m` (order > 3, `use_k_order_solver`) calls `local_state_space_iteration_k(yhat, zeros(exo_nbr, 1),
  ...)`: the MEX file stops with "epsilon and yhat don't have the same number of columns" as soon as there is more than one
  particle (and with one particle the shocks are ignored). Particle filters above order 3 therefore never run in Dynare 7.2;
  pydyn passes the shocks. (`online_auxiliary_filter.m` has the same call in its first stage, where the zero shocks are meant.)
- `auxiliary_particle_filter.m` at order 3 with `particle.pruning`: `mf0_(mask2) = mf0_(mask2)+size(ghx,1)` with no variable
  `ghx` in the function: Octave stops ("'ghx' undefined", seen in the reference run of `ho_particle`); pydyn uses the rows of
  `ReducedForm.ghx`, as `sequential_importance_particle_filter.m` does.
- with `particle.pruning` at order 3 the three components of the pruned state all start at the whole initial state, so the filter starts at
  three times the deviation from the steady state (`particle-pruned-initial-state`). The other defects of the nonlinear filters, at every
  order, are in `docs/NONLINEAR_FILTERS.md`.
- `objective_m.cc` (k_order_welfare) asserts that the index of every planner-objective derivative, mapped to the decision-rule
  order, is sorted: with several variables in the objective whose decision-rule order differs from their declaration order,
  Octave aborts; pydyn sorts the (symmetric) index.

- `k_order_perturbation` with `varexo_det` (order 3 and above, or `k_order_solver`): the MEX file evaluates the dynamic model
  with the `exo_nbr` stochastic exogenous values only, so the M-file stops at the first deterministic exogenous variable
  ("x(2): out of bound 1"), which `k_order_pert.m` turns into info 9: `stoch_simul` then computes nothing (silently with
  `noprint`). pydyn solves the model with the deterministic exogenous variables at their steady state (the decision rule of the
  stochastic part; Dynare's simulations at these orders ignore `varexo_det` anyway); `replicate_dynare_bugs` stops with the
  error. Forecasts with `varexo_det` above order 2 are Dynare's error in both.

Not bugs, but easy to trip over (pydyn does as Dynare):

- `particle_filter_options=('pruning', true)` and the `pruning` option of `stoch_simul` persist in `options_` until reset:
  a later statement without them is still pruned.
- `pruned_state_space_system` at order > 3 silently computes the order-3 pruned system.
- The `extended_path(hybrid > 2)` statement switches `options_.k_order_solver` on for the rest of the file (order-2 rules then
  come from the C++ library, not from `dyn_second_order_solver.m`).

## Rounding

With one thread (the default of `pydyn.k_order`) the k-order library gives the same bits in every run and process
(`korder/build.sh` runs the jobs of Dynare's thread pool in the order they were made; `tests/test_korder_repeatable.py`). With
`threads=2` or more the last bits vary from call to call (checked 24 December: 12 solutions of a four-variable model at order 4
were all different). A library built before this change, and Dynare itself, vary in the last bits whatever the number of
threads, because the pool orders its jobs by address (about 1e-16 relative on `g_2`, more on the higher tensors: `ho_rbc` at
order 4, the same inputs give `g_4` 1e-15 apart). The inputs (the derivatives of every order) are Octave's bit for bit.
Simulated moments (`disp_moments.m`: means and products of the simulated series): in Octave mode the moment formulas follow
Octave's order of operations (`tests/test_sim_moments_octave.py`, one stored series, bit for bit); on the default numpy path they
do not (the earlier measurement, <= 2e-12 relative on `ho_burnside`'s skewness, was made before that change and is not
re-measured). Bit-identity with Octave of the simulated series, and so of the moments of a whole higher-order run, is not claimed
above order 2.

## Speed

Measured on this machine (2 shared cores; the second set while the full test suite ran on the other core, so about twice
the unloaded time). One thread for the k-order library (`threads=1`, as Dynare's default `options_.threads.k_order_perturbation`
on two cores).

- Preprocessor: derivatives to order 7 cost nothing noticeable (`ho_rbc` at order 7: 0.013 s, 50 kB of JSON; `ep/hybrid/rs`
  at order 4, 23 variables: 0.04 s, 275 kB). Code generation of the extra derivative functions is included in the model load
  (0.04 s for `ho_rbc`).
- Solution (`pydyn.k_order`, Dynare's C++ library): `ho_rbc` (9 variables, 4 states, 2 shocks) order 3 0.02 s, order 5 1.3 s,
  order 7 275 s (loaded); Burnside order 7: 9 s (5.5 s with 2 threads).
- Simulation (`k_order_simul`, Fortran): `ho_rbc` 1000 periods: order 3 0.05 s, order 5 0.9 s, order 7 85 s (the unfolded
  order-7 tensor has 6^7 = 280k columns per variable; Dynare runs the same code).
- Whole files, pydyn (Octave mode, run time after the load) vs Octave 8.4: `decision_rules/k_order/burnside_k_order` 4.4 s vs
  10.4 s; `optimal_policy/neo_growth_k_order` 1.6 s vs 6.5 s; `optimal_policy/neo_growth_ramsey_k_order` 10.6 s vs 42 s;
  `ep/burnside` 58 s vs 739 s; `ep/hybrid/rs` 183 s vs 227 s; `particle/local_state_space_iteration_3_test` 13 s vs 16 s.
