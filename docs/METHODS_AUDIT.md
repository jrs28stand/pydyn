# Methods audit: which algorithm pydyn runs where Dynare 7.2 chooses one

Audit of `main` at 8529a0a7 (PRs up to #73), 14-15 December 2026, branch `methods-audit`. Audit only: no behaviour was changed in the audit commit. Fixes follow on branch `methods-fixes-1`; each row's "pydyn now", "Current" and "Action" cells say what changed, and "Status" lines under the mismatch list sum it up.

**Question.** At every place where Dynare chooses a numerical method (an option value, or an Octave routine it calls), does pydyn
run that method (1, EXACT), the same algorithm in another implementation, documented and warned (2, EQUIVALENT), or stop with
an error naming the option (3, REFUSED)? A passing acceptance test is not taken as evidence of the method. Each row says how
the "pydyn now" column is known:

- **code**: the code path was read;
- **probe**: a script under `tools/audit/` was run (`probe_steady_solve_algo.py`, `probe_option_effect.py`);
- **test**: a named unit test checks the method itself.

`tools/audit/tests_using.py REGEX` lists the Dynare 7.2 test files that use an option, with their verdict in
`/home/claude/sweep_wb`.

**Current behaviour** codes:

| Code | Meaning |
|---|---|
| EXACT | Dynare's own method: a port of its .m code, Dynare's own C++/Fortran, or the same Octave/LAPACK routine. Last-bit differences are ignored. |
| EQUIV-W | The same algorithm in another implementation, warned once per run and documented. |
| EQUIV-U | The same algorithm class in another implementation, without a warning. |
| SUBST | A different algorithm runs: pydyn's own or scipy's. |
| IGNORED | The option is accepted and has no effect. |
| REFUSED | pydyn stops with an error that names the option and value. |
| UNREACHED | pydyn never gets there. |

**Target**: 1, 2 or 3 as above. "2?" means category 2 is proposed and needs Jacob's approval.

Decisions already taken by Jacob are recorded as they stand and not reopened:

- `stack_solve_algo` 2/3: approved, category 2.
- `stack_solve_algo` 8-10: refused.
- `stack_solve_algo` 1/6/7: ported.
- Identification at orders 2-3: refused (parked).
- OccBin performance work: out of scope.
- optim `UseParallel`: now being implemented.
- `bandwidth=-2`: refused.
- `replicate_dynare_bugs` corrections: documented departures, not method mismatches.

Unit tests named `tests/...` are pydyn's. Paths such as `steady_state/ramst_solve_algo_0` are Dynare test files, with their
sweep verdict after `=`.

## 1. Steady state and `dynare_solve` (`solve_algo`)

Dynare: `matlab/optimization/dynare_solve.m`, called by `evaluate_steady_state.m`, `sim1_purely_*.m`, `dyn_ramsey_static.m`
and the stacked solver (`stack_solve_algo=7`). Values `[0:4, 6:14]`; anything else is an error. pydyn: `steady._numerical`,
which runs `steady.dynare_solve` (a port that handles 0, 1, 2, 3, 4, 6, 9, 12, 13 and 14: `DYNARE_SOLVE_ALGOS`). As audited, only
`PORTED_SOLVE_ALGOS = (2, 4, 9, 13, 14)` were sent there and every other value went to pydyn's own search, `steady._solve_from`
(Newton steps, then `scipy.optimize.root(hybr)`); on `methods-fixes-1` every value of `DYNARE_SOLVE_ALGOS` is dispatched, 5 gives
Dynare's error 7/8 run `newton_solve.m` with the ported `gmres.m`/`bicgstab.m` (row 8) and 11 is refused.

| # | Dynare (option=value; file) | Dynare's method | pydyn now (how known) | Current | Target | Evidence | Action |
|---|---|---|---|---|---|---|---|
| 1 | `solve_algo=0`; dynare_solve.m to Octave `fsolve` | Octave fsolve (trust-region dogleg), TolFun/TolX/MaxIter from options, `fsolve_options` | `steady._numerical` runs `steady.dynare_solve(algo=0)` = `pydyn/fsolve.py` (port of Octave 8.4 `fsolve.m`) with Dynare's `options4fsolve` (MaxFunEvals 50000, MaxIter, TolFun, TolX, Jacobian on), `fsolve_options` applied last. Values equal Octave's to 1e-11 (probe, `tests/test_steady_solve_algo_dispatch.py`) | EXACT | 1 | `steady_state/ramst_solve_algo_0`=match, now bit-identical (was 5.3e-8) | Done on `methods-fixes-1`. |
| 2 | `solve_algo=1` | `solve1.m`: Newton with line search, whole system | `steady.dynare_solve(algo=1)` (`_solve1`) (probe) | EXACT | 1 | none for steady (PF uses are with ssa=7: row 23) | Done on `methods-fixes-1`. |
| 3 | `solve_algo=2` | dmperm blocks + `solve1.m` | `steady.dynare_solve(algo=2)`, Octave-exact dmperm (probe) | EXACT | 1 | `tests/test_solve_algo2_rf5.py` | none |
| 4 | `solve_algo=3` | `csolve.m` (Sims) | `steady.dynare_solve(algo=3)` (`pydyn/csolve.py`) (probe) | EXACT | 1 | `decision_rules/third_order/FV2011`=match (largest inexact 1.4e-10, was 5.9e-10) | Done on `methods-fixes-1`. |
| 5 | `solve_algo=4` (default) | dmperm blocks + `trust_region.m`, then whole system | `steady.dynare_solve(algo=4)` (probe) | EXACT | 1 | almost every steady state | none |
| 6 | `solve_algo=5` (no bytecode) | not valid: "option solve_algo must be one of [0:4,6:14]" | `steady._validate_solve_algo`: 'DYNARE_SOLVE: option solve_algo must be one of [0:4,6:14]' (non-block), "STEADY: you can't use solve_algo = 5 without bytecode option" (block) (test) | REFUSED (Dynare's error) | 3 | none | Done on `methods-fixes-1`. |
| 7 | `solve_algo=6`; `newton_solve.m` | Newton, sparse LU inner solve | `steady._newton_solve`, port of `newton_solve.m` (sparse LU inner solve), dispatched from `dynare_solve` (test) | EXACT | 1 | none for steady | Done on `methods-fixes-1`. Block models with 6 are refused (Dynare uses `solve_one_boundary` there). |
| 8 | `solve_algo=7` / `8`; `newton_solve.m` | Newton, inner GMRES / BiCGStab with `ilu` (`options_.steady.incomplete_lu`) | `steady.dynare_solve` -> `steady._newton_solve` -> `iter_solve.newton_inner_solve`: `ilu` of `options_.steady.incomplete_lu` (default ilutp, droptol 1e-10, udiag) with the ports of Octave 8.4's `gmres.m` / `bicgstab.m` (`pydyn.krylov`, bit for bit) through `iter_solve.krylov`, the one-output convergence printout included; `ilu` of `type='nofill'` is Octave's ILU(0), ported bit for bit (`iter_solve.ilu0`, `tests/test_krylov.py`); `type='ilutp'` (the default) is scipy's `spilu`: category 2, Jacob 15 Dec (same family of algorithm, no exact port); `type='crout'` and `milu` are refused with a message (also for `options_.simul.incomplete_lu`); `stack_solve_algo` 2/3's full `lu` preconditioner is SuperLU (COLAMD) instead of UMFPACK: category 2, Jacob 15 Dec; Octave's defaults (tol 1e-6, min(n,10) / min(n,20) iterations, no restart); once-per-run notice about the `ilu` factors. Block models refused (`solve_one_boundary`) (test, Octave 8.4 `newton_solve.m` reference) | EQUIV-W (Krylov exact, ilu factors not) | 2 | none for steady | Done on `methods-fixes-1` (Jacob, 15 Dec: approved as category 2). |
| 9 | `solve_algo=9` | `trust_region.m`, whole system | `steady.dynare_solve(algo=9)` (probe) | EXACT | 1 | | none |
| 10 | `solve_algo=10`, model with complementarity tags | `lmmcp` with the MCP bounds | `perfect_foresight.lmmcp` port via `steady._numerical` (code) | EXACT | 1 | `lmmcp/SMOPEC`=match | none |
| 11 | `solve_algo=10`, no complementarity tags | `lmmcp` with infinite bounds | `lmmcp` with infinite bounds (`complementarity_conditions` always exist: the preprocessor writes them) (test) | EXACT | 1 | none | Done on `methods-fixes-1`. The own-search path and its warning are gone. |
| 12 | `solve_algo=11` | `mcppath` (PATH, separately installed) | `SteadyStateError` naming PATH, with or without MCP tags (test) | REFUSED | 3 | none | Done on `methods-fixes-1`. |
| 13 | `solve_algo=12` | `solve1.m` on the whole system (steady state) | `steady.dynare_solve(algo=12)` (`_solve1`) (probe) | EXACT | 1 | | Done on `methods-fixes-1`. |
| 14 | `solve_algo=13` / `14` | `block_trust_region` MEX (Fortran), with/without dmperm | `steady._trust_region_f08` port via `dynare_solve` (probe) | EXACT | 1 | `solve_algo_12_14/*`=match | none |
| 15 | `model(block)` steady with 2/4/9/13/14 | per-block solves of the preprocessor's decomposition | `blocks.solve_static_blocks` (code) | EXACT | 1 | `block_bytecode/*` | other `solve_algo` values with block fall to rows 1-13 |
| 16 | `model(bytecode)` steady | bytecode MEX: solve_algo 5/6 inside the MEX, the others via dynare_solve | Dynare's MEX compiled unchanged (`bytecode.steady_state_solve`). Every value of `DYNARE_SOLVE_ALGOS` (0, 1, 2, 3, 4, 6, 9, 12, 13, 14) runs `dynare_solve` on the MEX residual and Jacobian; 5-8 are the MEX's own (7/8 refused) (test) | EXACT | 1 | `steady_state_operator/bytecode_test`, `block_bytecode/*` | Done on `methods-fixes-1`. |
| 17 | `fsolve_options` | passed to Octave fsolve (`solve_algo=0`) | honoured: read from `options_.fsolve_options` (`results._pull_options`), applied last in `dynare_solve(algo=0)`; unsupported names (`Updating`/`ComplexEqn` on, `OutputFcn`, unknown) are refused by `fsolve.fsolve_kwargs` (test) | EXACT | 1 | none | Done on `methods-fixes-1`. |
| 18 | `solve_tolf`, `solve_tolx`, `steady.maxit`, `markowitz` | tolerances; markowitz is used by the bytecode MEX only | honoured (`option_policy` honoured; bytecode passes markowitz) (code) | EXACT | 1 | | none |
| 19 | random restarts (`solve_randomize_initial_guess`) | non-finite guess: random guesses from the run's stream | `steady._random_draws` with the run's Octave stream under `pydyn.dynare()`; outside a run, pydyn's own draws with a warning (code) | EXACT | 1 | `tests/test_steady_random_guess.py` | none |
| 20 | `steady(homotopy_mode=1/2/3)`, `homotopy_steps`, `homotopy_force_continue`; steady.m | `homotopy1/2/3` continuation | `pydyn/homotopy_steady.py` port; the inner solves follow rows 1-14 (code) | EXACT | 1 | `steady_state/homotopy/homotopy{1,2,3}_test`=match, `tests/test_homotopy_steady.py`, `tests/data/review/solution/ho_*` (values at the block, `from_initval_to_endval`, `varexo_det`, failures) | inherits rows 1-13 |
| 21 | `steady_state_model`; `<fname>_steadystate.m` | preprocessor's static code; the user's MATLAB file | the preprocessor's code is evaluated; the .m file is run by pydyn's MATLAB interpreter (code) | EXACT | 1 | many | numerical builtins in such files: rows 140-141 |
| 22 | Ramsey steady state (`dyn_ramsey_static.m`, jacobian_flag false) | dynare_solve with numerical Jacobian | `optimal_policy._dynare_solve_nojac` with `jacobian_flag=False`: 0 (fsolve finite differences), 1, 2, 3 (csolve numerical gradient), 4, 6, 9, 12 run `dynare_solve`; 13/14 give Dynare's own error; 5/7/8/10/11 refused (test) | EXACT / REFUSED | 1 | `optimal_policy/Ramsey*` | Done on `methods-fixes-1`. |

## 2. Perfect foresight

Dynare: `perfect_foresight_solver.m`, `perfect_foresight_solver_core.m`, `sim1.m`, `lin_solve.m`,
`solve_block_decomposed_problem.m`, `sim1_lbj.m`, `sim1_purely_*.m`. pydyn: `perfect_foresight._Sim.core`, `block_decomposed.py`,
`lbj.py`, `stacked_solve.py`, `iter_solve.py`.

| # | Dynare (option=value; file) | Dynare's method | pydyn now (how known) | Current | Target | Evidence | Action |
|---|---|---|---|---|---|---|---|
| 23 | `stack_solve_algo=7` + `solve_algo` | dynare_solve on the stacked system | `stacked_solve._solve`: `SOLVE_ALGOS = (0,1,2,3,4,9,12,13,14)` through `steady.dynare_solve`, 13/14 dense up to 6000 unknowns, 10 via `lmmcp`, 11 refused, others `NotImplementedError` (code) | EXACT / REFUSED | 1 | `deterministic_simulations/rbc_det_stack_solve_algo_7*`=match, `ramst_pf_controlled_paths_ssa7`=match | 6/7/8: follows rows 7-8 |
| 24 | `stack_solve_algo=0` (default); `sim1.m` + `lin_solve.m` | Newton, `A\b` sparse (UMFPACK) | `_sim1` Newton loop. Default path: `_lu_solve` (SuperLU after UMFPACK-style singleton elimination, `_solve_peeled`). Octave mode: `reflapack.sparse_mldivide`, Octave's own solver (code) | EQUIV-U (default) / EXACT (Octave mode) | 1 | `deterministic_simulations/*`=match | none: Jacob accepted UMFPACK-vs-SuperLU last-bit differences (8 Dec). Optionally say so in a once-per-run note Jacob, 15 Dec: documented, no warning (README, "Two arithmetic modes"; batch 2 item 4). |
| 25 | `stack_solve_algo=1` / `6`; `sim1_lbj.m` | LBJ | `perfect_foresight._Sim._lbj` (pydyn/lbj.py) (code) | EXACT | 1 | `deterministic_simulations/lbj/rbc`=match, `tests/test_lbj_block.py` | none |
| 26 | `stack_solve_algo=2` / `3`; lin_solve.m | GMRES / BiCGStab with `first_iter_lu`, `block_diagonal_lu`, `incomplete_lu` preconditioners | `iter_solve.lin_solve`: scipy `gmres`/`bicgstab` with lin_solve.m's preconditioners, `_iter.NOTICE` warning (code) | EQUIV-W | 2 (approved) | no Dynare test; `tests/test_stack_solve_algo.py` | none |
| 27 | `stack_solve_algo=4` (block only); `solve_two_boundaries_stacked.m` | Newton, sparse LU, optimal path length | `block_decomposed.solve_two_boundaries_stacked` (code) | EXACT | 1 | no coverage | none |
| 28 | `stack_solve_algo=5` (bytecode only) | bytecode MEX | Dynare's MEX (`bytecode.simulate`); without bytecode `ValueError("Invalid value of stack_solve_algo option!")`, as Dynare (code) | EXACT | 1 | `steady_state_operator/bytecode_test`=match | none |
| 29 | `stack_solve_algo=8/9/10` | ParU / PARDISO / PARDISO+CGS | `NotImplementedError` with the reason (code) | REFUSED | 3 (decided) | | none |
| 30 | `model(block)` without bytecode, any supported value | `solve_block_decomposed_problem.m` | `_Sim._block_decomposed`; 2/3 inside blocks with the GMRES/BiCGStab warning (code) | EXACT (0,1,4,6,7) / EQUIV-W (2,3) | 1 / 2 | `block_bytecode/*` | none |
| 31 | `model(block)`, a block function that computes a complex number | Dynare goes on in complex arithmetic | the whole model is re-solved by pydyn's stacked Newton, with a warning (`BlockComplexError`) (code) | SUBST (warned) | 3 | no coverage | refuse instead, or ask Jacob to approve as 2 (S) Jacob, 15 Dec: REFUSE (batch 2 item 3). |
| 32 | purely backward/forward/static model, `solve_algo` 2/4/9/13/14; `sim1_purely_*.m` | dynare_solve per period | `perfect_foresight._solve_period` with `steady.dynare_solve` (code) | EXACT | 1 | `stochastic-backward-models`, `solve_algo_12_14/*` | none |
| 33 | same, `solve_algo` 12/14 | time-recursive blocks (`setup_time_recursive_block_simul`) + dynare_solve | `_sim1_recursive_blocks` (code) | EXACT | 1 | `solve_algo_12_14/purely_*_12`=match | none |
| 34 | same, `solve_algo` 0,1,3,5,6,7,8,10 | dynare_solve with that algorithm | `_solve_period` runs `steady.dynare_solve` for every `DYNARE_SOLVE_ALGOS` value; 5 gives Dynare's error; 7/8/10/11 are refused (`steady.check_dynare_solve_algo`). The own Newton loop and the scipy `hybr` fallback are removed (test) | EXACT / REFUSED | 1 (3 for 5) | no coverage | Done on `methods-fixes-1`. Backward-model `static_simulate` and `invert` use the same check. |
| 35 | `linear_approximation`; `sim1_linear.m` | linearised stacked solve | `_sim1_linear` (code) | EXACT | 1 | `deterministic_simulations/linear_approximation/sw`=match | none |
| 36 | `robust_lin_solve`; sim1.m `lin_solve_robust` | `\`, then Octave bicgstab / gmres, then pinv | `perfect_foresight._lin_solve_robust`: sim1.m's sequence statement for statement: `A\b` (Octave's sparse solver, `reflapack.sparse_mldivide`, non-finite entries zeroed unless `allow_nonfinite_values`), `bicgstab` from it and from zero, `gmres` from the better and from zero (the ports of Octave 8.4's `bicgstab.m`/`gmres.m`, `pydyn.krylov`), then `pinv (full (A)) * b` (`reflapack.pinv`, Octave's SVD and tolerance), singular-matrix warning off as in Dynare (Octave mode; the numpy path keeps the fast `_backslash`) (`tests/test_sparse_exact.py`: 13 sparse systems, singular, inconsistent, NaN, near singular, bit for bit against Octave 8.4 incl. the bicgstab, gmres and pinv stages) | EXACT | 1 | `deterministic_simulations/Irreversible_investment*`=match (largest difference of `endo_simul` to Octave 4.9e-15, was 3.7e-10) | Jacob, 15 Dec 10:51: make exact. Done on `sparse-exact`. The remaining 5e-15 is not the solver (the Jacobian entries of pydyn's model functions differ from Dynare's in the last bit, `tests/test_stack_solve_algo.py` header). |
| 37 | singular sparse `A\b` (Octave warns, UMFPACK result) | Octave's `\` on a singular matrix | Octave mode: `reflapack.sparse_mldivide` (UMFPACK as Octave calls it; where UMFPACK finds the matrix singular: Octave's warning "matrix singular to machine precision" and `dmsolve`'s SPQR minimum-norm result), returned as it is by `block_decomposed._spsolve` and `perfect_foresight._octave_backslash`; the numpy path keeps `_backslash` (LU of A+delta I, lstsq) (`tests/test_sparse_exact.py`, 13 systems, bit for bit incl. the warning) | EXACT (Octave mode) / SUBST (numpy path) | 1 | `Irreversible_investment`=match | Jacob, 15 Dec 10:51: make exact. Done on `sparse-exact`. |
| 38 | homotopy (`simul.homotopy_*`, `endval_steady`, `homotopy_linearization_fallback`, `homotopy_marginal_linearization_fallback`, `homotopy_exclude_varexo`) | perfect_foresight_solver.m continuation | ported (`_check_homotopy_options`, `_Sim.scenario`) (code) | EXACT | 1 | `deterministic_simulations/homotopy_*`=match (5), `tests/test_homotopy_endval_rf5.py` | none |
| 39 | `markowitz`, `minimal_solving_periods` | used by the bytecode MEX only | MEX with bytecode; otherwise no effect in either (pydyn notes it) (code) | EXACT | 1 | | none |
| 40 | `simul.preconditioner`, `iter_tol`, `iter_maxit`, `gmres_restart`, `block_diagonal_lu_*` | lin_solve.m tuning | honoured by `iter_solve`; `option_policy` now lists them as honoured for `perfect_foresight_with_expectation_errors_solver` too (test) | EXACT | 1 | | Done on `methods-fixes-1`. |
| 41 | `check_jacobian_singularity`, `endogenous_terminal_period`, `lmmcp` | as named | ported with Dynare's compatibility errors (code) | EXACT | 1 | `lmmcp/*` | none |

## 3. Extended path

| # | Dynare | Dynare's method | pydyn now | Current | Target | Evidence | Action |
|---|---|---|---|---|---|---|---|
| 42 | `extended_path`, `ep.stack_solve_algo=7`, `ep.solve_algo=9` (defaults) | stacked problem by `trust_region.m` | `extended_path.trust_region` (sparse port) (code) | EXACT | 1 | `ep/*` (13 match) | Done on `methods-fixes-1`. The module docstring now names `trust_region` (`ep.solve_algo=9`). `ep.use_first_order_solution_as_initial_guess` ported (`extended_path.first_order_guess` = `simult_` of resol's rule, bit for bit; `print_info` failures reproduced; `ep_fo1`, `ep_fo2`, `tests/test_ep_first_order.py`). |
| 43 | `ep.stack_solve_algo=0`; `ep.solve_algo=10` | sim1 Newton; lmmcp | `pf._Sim` Newton; lmmcp (code) | EXACT | 1 | `ep/rbc_mc` etc. | none |
| 44 | other `ep.*solve_algo` combinations, `ep.solve_algo=11` | | `NotImplementedError` / `Unsupported` (code) | REFUSED | 3 | | none |
| 45 | stochastic EP (`order>0`): Tensor-Gaussian, Unscented, Stroud cubature | `setup_integration_nodes.m`, `gauss_hermite_weights_and_nodes.m` | `extended_path_stoch.integration_nodes` (Golub-Welsch eig, as Dynare) + trust region (code) | EXACT | 1 | `ep/*` | none |

## 4. First-order solution (`dr`, `aim_solver`, QZ)

| # | Dynare | Dynare's method | pydyn now | Current | Target | Evidence | Action |
|---|---|---|---|---|---|---|---|
| 46 | `dr=default`; `dyn_first_order_solver.m`, `mjdgges` | QR of static part, LAPACK `dgges` with selection callback | `perturbation._ordered_qz`: `scipy.linalg.lapack.dgges` with the same criterion. Falls back to `ordqz` (dgges+dtgsen) on Windows or on info=n+2/n+3 (code). In the default mode, equations whose largest derivatives differ in size by more than 1e6 are first scaled to the same size (`_balanced_equations`, `balance` in `regroup.c`), and solved as they are where the scaled ones give no solution; Octave mode never does this | EXACT | 1 | all | none |
| 47 | `qz_criterium`, `qz_zero_threshold` | stability cut; coincident-zero check | honoured (code; probe: accepted, no change on a regular model as expected) | EXACT | 1 | | none |
| 48 | `stoch_simul(dr=cycle_reduction / logarithmic_reduction)` + tol/maxiter | `cycle_reduction.m` / `logarithmic_reduction.m` | `pydyn/reduction.py` ports (probe: 2.8e-14 / 1.9e-14 from QZ) | EXACT | 1 | `decision_rules/first_order/walsh`=match, `tests/test_reduction.py` | none |
| 49 | `dr=cycle_reduction / logarithmic_reduction` in `estimation`, `osr`, `ramsey_policy`, `discretionary_policy` | the reduction at every parameter draw | `estimation` and `osr` solve with the reduction at every evaluation (`perturbation.first_order` and `Estimation._solve_from_steady_state` take it from `model._reduction_default`, set by `results_oo._set_reduction_default` inside `st_estimation` / `st_osr`; fs2000, 114 `cycle_reduction` calls, log posterior within 1.3e-9 of QZ). `ramsey_policy` already ran it through `stoch_simul`'s solver. `discretionary_policy` ignores `dr=` as Dynare does (`discretionary_policy_1` replaces `dyn_first_order_solver`, test). Order >= 2 with a reduction in estimation / osr is refused. Analytic derivation with a reduction is not handled (the derivatives are those of the QZ solution) (code, tests `tests/test_reduction.py`) | EXACT | 1 | no coverage (`decision_rules/first_order/walsh`=match) | Jacob, 15 Dec: PORT (batch 2 item 5). Done on `methods-fixes-1`. Octave's Dynare stops on `osr` with `dr=cycle_reduction` for the audit's model (the MEX file's NaN info reaches `if info`, `dyn_first_order_solver.m` line 165), so there is no reference optimum there. |
| 50 | `aim_solver` (order 1); `AIM_first_order_solver.m` (`dynAIMsolver1`, `SPAmalg`) | Anderson-Moore AIM | QZ solution; only `oo_.dr.eigval` imitates AIM's (`results_oo` line 622). No warning (probe: identical oo_, no message) | SUBST | 2? | no test uses it outside the excluded MoM files | warn and document (the unique stable solution is the same), or port AIM (L) NOT DECIDED (left as is). |
| 51 | `aim_solver` with order ≥ 2 | Dynare error "incompatible with order >= 2" | not checked in this audit | not yet examined | 3 | | check |
| 52 | `partial_information`; `dr1_PI.m` | partial-information solution: `svd`, complex `qz`, Sims's reordering, doubling algorithm for the Riccati equation (default: iteration of the Riccati equation with a pseudo-inverse and no added measurement error; Dynare's algorithm with `replicate_dynare_bugs`), `lyapunov_solver` | `pydyn.partial_info`; Octave mode: the same LAPACK routines (`reflapack.qz_complex`, `zinv`); default: numpy and scipy (`zgges`) with the same reordering and iterations. The plain API function `first_order` warns that it solves under full information | EXACT / EQUIV-U | 1 | `tests/test_partial_info.py`; `partial_information/*` 4 match, bit-identical (Dynare bugs reproduced) | none |
| 53 | `sylvester` | no such option in Dynare 7.2's grammar (`DynareBison.yy`); order 2 calls the `gensylv` MEX | `second_order.gensylv`: Dynare's C++ (libkorder/sylv) (code) | EXACT | 1 | `tests/test_second_order.py` | none (the option is unknown to the 7.2 preprocessor) |
| 54 | `discretionary_policy`; `discretionary_policy_1.m`, `discretionary_policy_engine.m` (`discretionary_tol`, maxit) | iterative solution from the persistent previous one | `optimal_policy.discretionary_policy` port (code) | EXACT | 1 | `discretionary_policy/*` | none |

## 5. Higher order, simulations, IRFs

| # | Dynare | Dynare's method | pydyn now | Current | Target | Evidence | Action |
|---|---|---|---|---|---|---|---|
| 55 | `order=2` without `k_order_solver`; `dyn_second_order_solver.m` | MATLAB + `gensylv`, Kronecker MEX kernels | `second_order.py` with Dynare's C++ kernels (default `order2_solver='dynare'`) (code) | EXACT | 1 | `decision_rules/second_order/*` | none |
| 56 | `k_order_solver`, `order≥3`; `k_order_pert` | Dynare's k-order C++ library | Octave mode: `korder.k_order` (library compiled from Dynare's sources). Default mode, orders 2 and 3: the same equations by matrix products (`pydyn/third_order.py`; the library where that gives no answer) (code) | EXACT / EQUIV-U | 1 | `decision_rules/third_order/*`, `tests/test_korder.py`, `tests/test_third_order.py` | none |
| 57 | `pruning`, `simul_replic`, `periods` at order>1; `simult_.m` | MATLAB recursions (orders 1-2, pruned 3), `k_order_simul` MEX (others) | `simulate.simulate` ports + `k_order_simul` MEX (code) | EXACT | 1 | `stochastic_simulations/*` | none |
| 58 | IRFs at order>1 (GIRF: `irf.m` with `replic`, `drop`); `relative_irf` | simulation-based GIRF | `simulate.irf` port (code) | EXACT | 1 | `irfs/*`, `tests/test_irf_higher_order.py` | none |
| 59 | `irf_opt.*` (EM, analytical_GIRF, ergodic_mean_irf, ...) | accepted by the preprocessor, read by no Dynare 7.2 code | harmless (option_policy) | EXACT | 1 | | none |
| 60 | `k_order_welfare` | k-order library | `korder.k_order_welfare` (code) | EXACT | 1 | | none |

## 6. Theoretical and simulated moments

| # | Dynare | Dynare's method | pydyn now | Current | Target | Evidence | Action |
|---|---|---|---|---|---|---|---|
| 61 | variances (`th_autocovariances.m` → `lyapunov_symm.m`) | Schur-based Lyapunov | `moments.lyapunov_symm` port (code) | EXACT | 1 | `moments/*` | none |
| 62 | `hp_filter` (theoretical: frequency domain; simulated: `sample_hp_filter.m`) | | `moments._th_autocovariances` filtered branch; `moments.hp_filter` (code) | EXACT | 1 | `moments/example1_hp_test`=match | none |
| 63 | `bandpass_filter` | ideal band-pass (theoretical), Baxter-King (simulated) | ported (code) | EXACT | 1 | `moments/example1_bp_test`=match | none |
| 64 | `one_sided_hp_filter` | Kalman local linear trend | `moments.one_sided_hp_filter` (code) | EXACT | 1 | `moments/example1_one_sided_hp_test`=match | none |
| 65 | pruned moments (order 2/3, `pruned_state_space_system.m`) | | Octave mode: ported (`moments._pruned_order2/3`, `pydyn/pruned_ss.py`). Default mode: the same moments from tensor equations in place of the big Lyapunov equation (`pydyn/pruned_moments.py`), equal to about 1e-13 (code) | EXACT / EQUIV-U | 1 | `tests/test_pruned_ss_rf4.py` | none |
| 66 | `disclyap_fast` (doubling MEX) | Fortran doubling | `moments._disclyap_fast_f08` port (code) | EXACT | 1 | | none |

## 7. Kalman filter, likelihood initialisation, smoother

| # | Dynare | Dynare's method | pydyn now | Current | Target | Evidence | Action |
|---|---|---|---|---|---|---|---|
| 67 | `kalman_algo=0..4`; `kalman_filter.m`, `univariate_kalman_filter*.m`, `missing_observations_*` | multivariate/univariate, with the switch on singular F | `kalman.py` / C kernel (bit-identical by test) ports (code) | EXACT | 1 | `kalman_filter_smoother/algo*`=match | none |
| 68 | `use_univariate_filters_if_singularity_is_detected` | switch to univariate | ported (`smoother.py` line 1413, `kalman.py`) (code) | EXACT | 1 | `estimation/slice/bf`=match | none |
| 69 | `use_univariate_smoother_if_singularity_is_detected` | | not examined | not yet examined | 1 | | check |
| 70 | `lik_init=1`, likelihood; `lyapunov_solver.m` | `lyapunov_symm.m` (Schur) | `kalman.lyapunov_solver` → `lyapunov_symm` port (code) | EXACT | 1 | | none |
| 71 | `lik_init=1`, smoother (`DsgeSmoother.m` → `lyapunov_solver.m`) | `lyapunov_symm.m` | `lyapunov_solver` on every path (`lyapunov_symm` Schur method; Octave's operations in Octave mode). The unit-root error is gone; with the default `qz_criterium=1-1e-6` a unit root is not projected out and the singular solve is reported as `SmootherError`, as Dynare solves a singular system there (test) | EXACT | 1 | `kalman_filter_smoother/*` (to tolerance) | Done on `methods-fixes-1`. |
| 72 | `lik_init=2` | Harvey scale factor | ported (code) | EXACT | 1 | `kalman/lik_init/fs2000_lik_init_2`=match | none |
| 73 | `lik_init=3` / `diffuse_filter`; `compute_Pinf_Pstar.m` | Dynare's recursive Pstar | `smoother.compute_Pinf_Pstar` delegates to `kalman.compute_Pinf_Pstar` (Dynare's Schur back-substitution; Octave mode: the m-file's operations) (test) | EXACT | 1 | `kalman/lik_init/*_3`=match | Done on `methods-fixes-1`. |
| 74 | `lik_init=4` / `5` | steady-state (Riccati) initialisation; diffuse with unit roots | Ported (`methods-fixes-1`). `lik_init=4`: `kalman.kalman_steady_state`, SLICOT's SB02OD through the system libslicot with the `kalman_steady_state` MEX file's arguments and tolerance (`reflapack.sb02od_discrete`; scipy's `solve_discrete_are` with a once-per-run notice where libslicot is missing); where SLICOT stops, `dsge_likelihood.m`'s message and fallback to `lik_init=1` for that evaluation; `DsgeSmoother` stops with the MEX file's message. `lik_init=5`: `kalman.unit_root_initial_covariance` (eig-based stable set, `Harvey_scale_factor` on the unit-root part, Matlab's growing indexed assignment; the likelihood's and the smoother's versions). `initial_estimation_checks` now evaluates the likelihood at the initial (or mode-file) values with the univariate switch off: info 50 and a NaN stop the run as in Dynare, `debug` fills `oo_.likelihood_at_initial_parameters`. Tests `tests/test_lik_init.py`: fs2000 and fs2000_ns likelihoods at xparam1 equal Octave 8.4's to 1e-13 relative for `lik_init` 1, 2, 4, 5 and the diffuse files; smoothed values for 4 and 5 | EXACT | 1 | `kalman/lik_init/fs2000_lik_init_4/5`, `fs2000_ns_lik_init_5`=match (bit-identical to the same 11 init fields; the likelihood they were never compared on is now evaluated and equals Octave's, see the test) | Jacob, 15 Dec: PORT. Done on `methods-fixes-1`. Also fixed: `dynare_estimation_init` now reads `options_.x = ...` lines written before it (they were lost, so `options_.diffuse_filter=1` did not reach the filter). |
| 75 | `lyapunov=fixed_point / doubling / square_root_solver` | `lyapunov_symm` fp with persistent warm start; `disclyap_fast`; `dlyapchol` (SLICOT SB03OD) | `kalman.lyapunov_solver` ports (code) | EXACT | 1 | `kalman/lyapunov/fs2000_lyap`=match, `tests/test_lyapunov_fp_rf5.py` | none |
| 76 | `fast_kalman_filter`, `kalman_tol`, `riccati_tol`, `diffuse_kalman_tol`, `heteroskedastic_filter`, `filter_initial_state` | | honoured (code) | EXACT | 1 | `tests/test_heteroskedastic.py` | none |
| 77 | `kalman_algo=5` (skewed) | `kalman_filter_pruned_skewed.m`, `kalman_smoother_pruned_skewed.m`: closed skew normal prediction and update, pruning, `pinv` | `skewed_kalman.py`, `_ckernels/csn.c` ports; default mode: products regrouped, one triangle | EXACT / EQUIV-U | 1 | `kalman_skewed/*`=match; `tests/test_skewed_shocks.py` | the smoother depends on rounding in Dynare (corrected: `skew-smoother-rounding`); missing data and `lik_init` 2, 4, 5 corrected (`skew-missing-data`, `skew-lik-init-double-prediction`) |
| 77a | Gaussian distribution function in the skewed filter | `gaussian_log_mvncdf_mendell_elston.m`; option `mvncdf` (Octave's statistics 1.6.3: Genz, `quadgk`, quasi-Monte Carlo) | `skew_normal.py` ports; default mode: the approximation on unscaled covariances, column by column | EXACT / EQUIV-U | 1 | same, errors against extended precision in the test | `mvncdf` fails in the filter under Octave with two or more skewness dimensions (corrected: `skew-mvncdf-columns`, `skew-mvncdf-scaling`) |
| 77b | draws of skewed shocks | `rand_multivariate_csn.m`: rejection with `randn`, `chol` | `skew_normal.rand`: the same normals in blocks | EXACT | 1 | `kalman_skewed/ireland2004_stoch_simul`=match | none |

## 8. Mode finding (`mode_compute`, `optim`, Hessian)

Dynare: `dynare_minimize_objective.m`. pydyn: `Estimation.mode` (`estimation.py` lines 2830-3135), `optimal_policy._osr_*`.

| # | Dynare | Dynare's method | pydyn now | Current | Target | Evidence | Action |
|---|---|---|---|---|---|---|---|
| 78 | `mode_compute=0` (+ `mode_file`) | no optimiser | as Dynare (code) | EXACT | 1 | | none |
| 79 | `1` | optim-package `fmincon` (octave_sqp; lm_feasible with analytic gradient) | `pydyn/fmincon.py` port (test) | EXACT | 1 | `optimizers/fs2000_1`, `tests/test_optimisers.py` | none |
| 80 | `2` | `simulated_annealing.m` | `pydyn/simulated_annealing.py` (test) | EXACT | 1 | `optimizers/fs2000_2` | none |
| 81 | `3` | Octave `fminunc` | `pydyn/fminunc.py` (test) | EXACT | 1 | `optimizers/fs2000_3` | none |
| 82 | `4` | `csminwel1.m` | `estimation.csminwel` port (test) | EXACT | 1 | many | none |
| 83 | `5` (default) | `newrat.m` | `pydyn/newrat.py` (test) | EXACT | 1 | `tests/test_newrat*.py` | none |
| 84 | `6` | `gmhmaxlik` (Monte-Carlo) | `pydyn/gmhmaxlik.py`, a statement-by-statement port of `gmhmaxlik.m` and `gmhmaxlik_core.m` on Octave's `rand`/`randn` stream (`Estimation.mode`, step 6; `Results` saves `<fname>_optimal_mh_scale_parameter.mat`, sets `options_.mh_jscale`; the sampler of the same run takes the scale; `scale_file` reads it) (test) | EXACT | 1 | `tests/test_mc6.py`: 18 calls of Dynare's `gmhmaxlik` on a synthetic objective and 7 short variants of `fs2000_6` (`tests/data/mc6/`), each with its own Octave 8.4 run: mode, covariance, `log_density`, scale and number of evaluations bit for bit; Dynare's `optimizers/fs2000_6` stays `dynare-failed` (timeout in the Octave reference run) | Done on `ports-fzero-mc6-tarb`. `UseParallel` refused (gmhmaxlik does not know it). |
| 85 | `7` | Octave `fminsearch` | `pydyn/fminsearch.py` (test) | EXACT | 1 | `optimizers/fs2000_7` | none |
| 86 | `8` | `simplex_optimization_routine.m` | `pydyn/simplex.py` (test) | EXACT | 1 | | none |
| 87 | `9` | `cmaes.m` | `pydyn/cmaes.py` (reference-BLAS order, reference dsyev) (test) | EXACT | 1 | `optimizers/fs2000_9` | none |
| 88 | `10` | `simpsa.m` | `pydyn/simpsa.py` (test) | EXACT | 1 | `optimizers/fs2000_10` | none |
| 89 | `11` | warning only (online filter withdrawn) | refused (code) | REFUSED | 3 | | none |
| 90 | `12` (particleswarm), `13` (lsqnonlin, MoM only), `102` (simulannealbnd) | MATLAB toolboxes / MoM | refused (code) | REFUSED | 3 | `optimizers/fs2000_102`=match (the branch is MATLAB-only) | none |
| 91 | `101` | `solvopt.m` | `pydyn/solvopt.py` (test) | EXACT | 1 | `optimizers/fs2000_101` | none |
| 92 | `mode_compute=<function name>` | `feval(name, ...)` | `results_est._user_minimizer`, interpreted (code) | EXACT | 1 | `optimizers/fs2000_w`=match | none |
| 93 | `additional_optimizer_steps` | sequence | honoured (code) | EXACT | 1 | | none |
| 94 | `optim` sub-options | per routine (dynare_minimize_objective.m) | unknown keys refused for 1/3/7 (`NotImplementedError`); csminwel/simpsa/solvopt give Dynare's own warning; csminwel `SaveFiles` accepted with "no effect" warning (no files); `CMAESResume=1` refused (code) | EXACT (IGNORED warned for SaveFiles: file output only) | 1 | | none |
| 95 | `optim('UseParallel', ...)` | parallel evaluations, same result as serial | being implemented (Sonnet, use-parallel branch) | being implemented | 1 | | not counted as a mismatch |
| 96 | `gradient_method`, `NumgradAlgorithm`, `NumgradEpsilon`, `gstep` | `numgrad2/3/5.m` | ported (estimation.py header) (code) | EXACT | 1 | | none |
| 97 | `analytic_derivation` (modes 1,3,4,5,101) and the Hessian (`analytic_Hessian='full'`) | analytic score; second-derivative filters | `pydyn/analytic_derivation*.py`, `analytic_hessian.py` (test) | EXACT | 1 | `analytic_derivatives/fs2000_analytic_derivation*`=match | none |
| 98 | `analytic_derivation_mode=-2` (estimation; set by `dynare_estimation_init` when the steady-state file changes parameter values), or a model the Hessian port does not cover | `hessian_sparse` of the likelihood's steady state and dynamic Jacobian | `analytic_hessian.hessian_sparse` and `numerical_d2_dynamic_model`: `hessian_sparse` of `[Yss; vec(g1)]` (the 'dynamic_model' numerical objective) gives `d2Yss` and `d2g1`; `dYss` and `dg1` are the `fjaco` differences (`params_derivs.numerical_dys_dJ`); the rest is the mode-0 chain. `Estimation.add_hessian` keeps its warned numerical derivative of the analytic score only for models the port does not cover (code, test `test_mode_minus_2_hessian_is_dynares_hessian_sparse_path`: Octave 8.4's `dsge_likelihood` Hessian of fs2000 with `delp = del` in the steady-state file, bit-identical in Octave mode, 6e-15 relative on the default path) | EXACT | 1 | no coverage | Jacob, 15 Dec: PORT (batch 2 item 7). Done on `methods-fixes-1`; actual size: about two hours. |
| 99 | Hessian at the mode (`cova_compute`, `hessian.m`, penalized variant) | Dynare's `hessian.m` | `Estimation.hessian` (not re-verified in this audit) | EXACT (not re-verified) | 1 | | none |
| 100 | `osr(opt_algo=1,3,4,7,8,9)` | dynare_minimize_objective | ports as in rows 79-87 (code) | EXACT | 1 | `optimal_policy/OSR/*`=match (10) | none |
| 101 | `osr(opt_algo=2,5,10,101,...)` | the same routines | `optimal_policy._osr_equivalent`: 2 (`simulated_annealing`, Octave stream) and 101 (`solvopt`) run the estimation ports with Dynare's `optim` handling; 5, 6, 10, 11 give Dynare's own error 'OSR does not support opt_algo=N' (test) | EXACT | 1 | no coverage | Done on `methods-fixes-1`. |
| 102 | TaRB block optimiser `posterior_sampler_options.tarb.mode_compute` | any mode_compute (default 4) | 4 (csminwel, the original path) and now 1, 2, 3, 5, 6, 7, 8, 9, 10, 101 through `samplers._tarb_block_minimizer`: `BlockEstimation` (a problem of the block) runs `Estimation.mode` with the sampler's `optim` (else the estimation's), the block's sampler bounds and the chain's random stream; 0, 11-13, 102 and user functions refused with a message (code) | EXACT / REFUSED | 1 | `estimation/TaRB/fs2000_tarb`=match; `tests/data/tarb/tarb_{1,2,3,5,7,7_est_optim,8,9,10}` match Octave (acceptance verdict `match`, means to 1e-9 relative in `tests/test_tarb_block_optimisers.py`); `tarb_6` and `tarb_101` fail in Dynare itself and pydyn raises the same messages | newrat in a block needs `dsge_likelihood`'s per-observation contributions of the FULL vector (it reads only the first n_block entries of `bayestopt_.p2`, as Dynare); `mode_compute=6` with a block smaller than the vector fails in Dynare with `operator *: nonconformant arguments`, and `101` (solvopt) with a single-parameter block with `'f' undefined near line 1, column 13`: both reproduced. |

## 9. Posterior sampling

| # | Dynare | Dynare's method | pydyn now | Current | Target | Evidence | Action |
|---|---|---|---|---|---|---|---|
| 103 | `random_walk_metropolis_hastings` (normal / Student proposals) | `posterior_sampler_iteration.m` | `samplers.py` / estimation (code, test) | EXACT | 1 | `estimation/*` | none |
| 104 | `tailored_random_block_metropolis_hastings` | TaRB | ported (code) | EXACT | 1 | `estimation/TaRB/fs2000_tarb`=match | none |
| 105 | `independent_metropolis_hastings` | IMH | ported (code) | EXACT | 1 | `estimation/independent_mh/fs2000_independent_mh`=match | none |
| 106 | `slice` (rotated, `slice_initialize_with_mode`, `mode_files`) | slice sampler | ported (`draw_init_state_with_rotated_slice` with modes: `slice-modes-rotated-initial-states`) | EXACT | 1 / 3 | `estimation/MH_recover/fs2000_slice_recover`=match | none |
| 107 | `hssmc`, `dsmh` | SMC samplers | `samplers.hssmc`, `samplers.dsmh` (code) | EXACT | 1 | `estimation/hssmc/dsge_base_hssmc`=match | none |
| 108 | `dime_mcmc`; `online` | DIME; Liu-West | ported (sections 13e, 13f) | EXACT | 1 | `tests/test_dime.py`, `tests/test_online.py` | |
| 109 | `mh_tune_jscale` | `tune_mcmc_mh_jscale.m` | `posterior.tune_jscale` port (code) | EXACT | 1 | `tests/test_posterior.py::test_tune_jscale_matches_dynare` | none |
| 110 | `mh_initialize_from_previous_mcmc`, `load_mh_file`, `mh_recover` | | ported (code) | EXACT | 1 | `estimation/fs2000_init_from_previous`=match, `estimation/MH_recover/*` | none |
| 111 | `MCMC_jumping_covariance` | hessian / prior_variance / identity / file | `posterior.jumping_covariance` (bug correction documented) (code) | EXACT | 1 | | none |
| 112 | `estimation.moments_posterior_density.bandwidth` 0 / -1, `kernel_function`; `mh_optimal_bandwidth.m` | Silverman / Sheather-Jones, Skold-Roberts correction | ported; repeated-draws correction is a registered Dynare-bug correction; -2 refused (decided) (test) | EXACT | 1 | `tests/test_kernel_density_correction.py` | none |

## 10. Nonlinear (particle) estimation

| # | Dynare | Dynare's method | pydyn now | Current | Target | Evidence | Action |
|---|---|---|---|---|---|---|---|
| 113 | `filter_algorithm=sis/apf/cpf/gf/nlkf/gmf` | the filters of `matlab/nonlinear-filters`; `apf`, `cpf`, `gf`, `gmf`, `nlkf` have wrong likelihoods or proposals | corrected filters by default (`pydyn/nonlinear_filters_corrected.py`), with missing observations; Dynare 7.2's with `replicate_dynare_bugs` (`pydyn/nonlinear_filters.py`) (test) | CORRECTED / EXACT with replication | 1 | `tests/test_nonlinear_missing.py`; replication: `tests/test_nonlinear_estimation.py`, `particle/dsge_base_{sis,apf,cpf,gf,gmf,nlkf}`=match | none; `docs/NONLINEAR_FILTERS.md` |
| 114 | resampling (`none/systematic/generic`, `kitagawa/stratified/smooth`, threshold) | | ported; `generic`, `stratified` and `smooth` corrected (registry); `apf`+`smooth` refused (Dynare stops) (code) | CORRECTED / EXACT with replication | 1 | `particle/*`, `tests/test_nonlinear_missing.py` | none |
| 115 | `proposal_approximation`, `distribution_approximation` (cubature / unscented / montecarlo), `cpf_weights` | | all combinations; with `replicate_dynare_bugs`, `gmf`+montecarlo and murrayjonesparslow with cubature/montecarlo are refused (Dynare stops or is wrong) (test) | CORRECTED / EXACT with replication | 1 | `tests/test_gmf_rf7.py`, `tests/test_nonlinear_missing.py` | none |

## 11. Forecasts, shock decompositions

| # | Dynare | Dynare's method | pydyn now | Current | Target | Evidence | Action |
|---|---|---|---|---|---|---|---|
| 116 | `forecast` (`dyn_forecast.m`, order 1; simulations at 2-3) | | `pydyn/forecast.py`; quantiles by Octave's method 5 (`forecast.octave_quantile`) (code) | EXACT | 1 | `forecast/*` | none |
| 117 | `conditional_forecast` (`imcforecast.m`) | | `forecast.conditional_forecast` (code) | EXACT | 1 | `conditional_forecasts/*` | none |
| 118 | `shock_decomposition`, `use_shock_groups`, `init2shocks`, `realtime_shock_decomposition`, `forecast_type` | | ported (`results_*`, `forecast_decomp.py`); headers read, options not examined one by one | EXACT (shallow) | 1 | `shock_decomposition/*` | none |
| 119 | posterior IRFs / moments / forecasts | | ported (`posterior.posterior_irf`, `posterior_moments.py`) (code) | EXACT | 1 | | none |

## 12. OccBin

| # | Dynare | Dynare's method | pydyn now | Current | Target | Evidence | Action |
|---|---|---|---|---|---|---|---|
| 120 | `occbin_solver` (`occbin.solver`: one/two constraints, `simul.maxit`, `check_ahead_periods`, `periodic_solution`, ...) | guess-and-verify regime sequences | `pydyn/occbin.py` follows `solve_one_constraint`/`solve_two_constraints` (code, docstring). Options not examined one by one | EXACT (shallow) | 1 | `occbin/*`, `tests/test_occbin_bitwise.py` | none |
| 121 | `occbin_setup` smoother / likelihood (IVF/PKF) | | `occbin_filter.py`, `occbin_estimation.py` (code); `filter.particle.*` and `posterior_importance_sampling`: `occbin_ppf.py`, `results_occis.py` | EXACT | 1 | `occbin/*`, `tests/test_occbin_ppf.py` | none |
| 121b | OccBin particle filter: singular vectors (`dgesvd`), Sobol normals (`qmc_scrambled`, `norminv`), Kitagawa resampling, slice sampler, harmonic mean | | the same routines in both modes; the particle update and the slice sampler compiled | EXACT up to the sign of singular vectors that rounding decides | 1 | `tests/test_occbin_ppf.py`, `docs/OCCBIN_PPF.md` | none |

## 13. Identification

| # | Dynare | Dynare's method | pydyn now | Current | Target | Evidence | Action |
|---|---|---|---|---|---|---|---|
| 122 | identification order 1 (`analytic_derivation_mode` 0, 1, -1, -2; `advanced`, `checks_via_subsets`, `prior_mc`) | `+identification` | `pydyn/identification.py` ports (code) | EXACT | 1 | `identification/*` | none |
| 123 | Lyapunov solves inside identification (`pruned_state_space_system.m` and the asymptotic Hessian: `lyapunov_symm`, method 1 then 2 reusing the Schur form) | Schur-based | `identification._lyap` = `kalman.lyapunov_symm` (`lyapunov_symm_octave` in Octave mode); the derivatives of Pstar reuse one Schur factor (`kalman.lyapunov_symm_reuse`) (test) | EXACT | 1 | `identification/*`=match (to tolerance) | Done on `methods-fixes-1`. |
| 124 | identification orders 2-3 | pruned state space, `get_perturbation_params_derivs.m` | `perturbation_params_derivs.py` (complex-step right-hand sides), `pruned_octave.pruned_system`, `identification.get_jacobians` | SAME METHOD, other rounding (1e-8 relative) | 1 | `identification/as2007/as2007_order_1_2_3`, `as2007_order3_no_stoch_simul`; `tests/test_identification_order.py` | five bugs of Dynare at order 3 corrected by default (registry `ident-*`); the rank of the spectrum criterion is taken from the stacked derivatives, not from their summed product (`ident-spectrum-rank-rounding`) |

## 13b. Method of moments (`+mom`)

| # | Dynare | Dynare's method | pydyn now | Current | Target | Evidence | Action |
|---|---|---|---|---|---|---|---|
| 124a | `mom_method=gmm`, orders 1-3 | `pruned_state_space_system.m` | `pruned_octave.pruned_system`, statement for statement (Octave mode); `pruned_moments` (default mode, tensor equations, same numbers to about 1e-13) | EXACT | 1 | `AFVRR/*`, `AnScho/*`, `RBC/*`; `tests/test_mom.py` | none |
| 124b | `analytic_standard_errors`, `analytic_jacobian` | `get_perturbation_params_derivs.m` (Sylvester equations, preprocessor's derivative files) | `perturbation_params_derivs.py`: the same equations, right-hand sides and total derivatives of the model by complex step; orders 1 and 2 in Octave mode: the port of the m-files (`analytic_derivation_octave`, `pruned_octave._derivatives_octave`) | EXACT (orders 1, 2); order 3 SAME METHOD, other rounding | 1 | `RBC_MoM_GMM_gradient_optim`, `AnScho_GMM_*` bit-identical, `tests/test_mom_exact.py`; true derivatives of `BrockMirman_PertParamsDerivs.mod` to 1e-14 | none |
| 124c | `mom_method=smm` | `simult_.m`, chol, Octave's `randn`; HP, one-sided HP, Baxter-King filters | the same, Octave's operators in Octave mode (`_ckernel.simult23_ref`, `hp_ref`) | EXACT | 1 | `AnScho_SMM_*`, `RBC_MoM_SMM_ME*` bit-identical | none; by default the standard errors and J test of SMM carry `1+1/tau` (`mom-smm-variance-factor`) and IRF matching above order 1 uses one set of shocks (`mom-irf-new-shocks-each-evaluation`) |
| 124d | `mom_method=irf_matching` | `irf.m`, `mom.matched_irfs_blocks`, Gaussian quasi-likelihood | the same | EXACT | 1 | `CET/*`, `rbc_irf_matching` | none |
| 124e | `mode_compute=13` | Octave optim package's `lsqnonlin` (`lm_svd_feasible`) | `pydyn/lsqnonlin.py` (port) | EXACT | 1 | `RBC_MoM_optimizer`, `RBC_MoM_prefilter` | none |

## 13b. Global sensitivity analysis (rows added 24 December 2026)

| # | Option / place | Dynare | pydyn now | Current | Target | Evidence | Action |
|---|---|---|---|---|---|---|---|
| G1 | `ilptau`, `morris` sampling | `qmc_sequence` MEX (Sobol), `randperm`, Latin hypercube, `Sampling_Function_2.m` | `pydyn/gsa_stability.py`, `gsa.sampling_function`: the same points and order of random numbers (test) | EXACT | 1 | `tests/test_gsa.py` g_lhs, g_scr2, g_scr3t | none |
| G2 | draws from the priors | `prior_draw.m` of `+gsa`: `betainv`, `gaminv`, `norminv`, `wblinv` of the statistics package | Octave mode: `octave_specfun` (vector versions); default: scipy's quantiles | EXACT / EQUIV-U | 1 | g_lhs, g_cal | none |
| G3 | Smirnov test | `smirnov_test.m` | `gsa.smirnov_test` (port) | EXACT | 1 | all cases | none |
| G4 | reduced-form mapping without `threshold_redform` | external SS-ANOVA-R toolbox | stops with Dynare's error | REFUSED | 3 | `test_errors` | none |
| G5 | moments and responses at the draws | `th_autocovariances.m`, `T^(t-1)*R` | `moments._th_autocovariances` (Octave's operators in Octave mode), `endogenous_restrictions` | EXACT | 1 | g_cal, g_ide, g_pri | none |
| G6 | smoother at the draws (`rmse`) | `DsgeSmoother.m` | `pydyn/smoother.py`: multivariate and univariate stationary filters statement for statement in Octave mode; diffuse, heteroskedastic and `smoother_redux` with numpy's products | EXACT / EQUIV-U | 1 | g_two, g_opt, g_dif | none |

## 13c. Bayesian VARs a la Sims (rows added 24 December 2026)

| # | Option / place | Dynare | pydyn now | Current | Target | Evidence | Action |
|---|---|---|---|---|---|---|---|
| V1 | OLS with dummy observations, `inv(X'X)` | `rfvar3`: `svd(X,0)` | `bvar.regression`: dgesvd (Octave mode: reference LAPACK) | EXACT | 1 | `tests/test_bvar.py` | none |
| V2 | inverse Wishart and matrix normal draws | `randn`, `svd`, `kron` | `bvar.rand_inverse_wishart`, `rand_matrix_normal`; default mode: all draws at once, same random numbers in the same order | EXACT | 1 | same | none |
| V3 | `bvar_irf(.., 'SquareRoot')` | Octave's `sqrtm` (complex Schur form) | Octave mode: `reflapack.sqrtm` (port); default: symmetric eigenvalues | EXACT / EQUIV-U | 1 | b_csv, `test_sqrtm_is_octaves` | none |
| SS1 | OLS (`dyn_ols`, `pooled_ols`) | `qr(X,0)`, `r\(q'*y)`, `(r'*r)\eye` | `semistructural.ols`: LAPACK dgeqrf/dorgqr, Octave's solves (both modes) | EXACT | 1 | `tests/test_semistructural.py` | none |
| SS2 | FGLS (`sur`, `pooled_fgls`) | `kron(inv(chol(V))', eye(T))*X`, QR | Octave mode: the same sums block by block in BLAS order; default: `kron_left` without the large matrix | EXACT / EQUIV-U | 1 | same | none |
| SS3 | Gibbs draws (`olsgibbs`, `surgibbs`) | `chol(inv(.))`, `randn`, `randg` | Octave mode: same operations and order; default: factorisations reused, same random numbers | EXACT / EQUIV-U | 1 | same | none |
| SS4 | kernel density of the draws | FFT (FFTW) | `semistructural.kde` in Octave mode (FFTW); `posterior.kernel_density_estimate` otherwise | same bits in Octave mode; EQUIV-U (rounding) otherwise | 1 | same | none |
| SS5 | `equation.evaluate`, `plot_contributions` | `eval` of dseries expressions | own evaluator of the same string | EXACT | 1 | same | none |

## 13c2. Markov-switching SBVARs (rows added 25 December 2026)

| # | Option / place | Dynare | pydyn now | Current | Target | Evidence | Action |
|---|---|---|---|---|---|---|---|
| MS1 | estimation, simulation, densities, responses (`ms_*`) | C programs of Waggoner and Zha as MEX files | the same sources as separate programs (`msbvar/build.sh`), same flags, seeds and libraries | EXACT | 1 | `tests/test_ms_sbvar.py`: every file the same bytes | none |
| MS2 | mode of the constant-parameter SBVAR (`ms_estimation`'s start, `sbvar`) | `TZcode/csminwel.m` with analytic gradient (not `csminwel1.m`) | `ms_sbvar.numerics.csminwel`, Octave's arithmetic in both modes | EXACT | 1 | same | none |
| MS3 | restrictions | `null` (`svd`) | `numerics.null`: dgesvd, Octave's tolerance | EXACT | 1 | same | none |
| MS4 | marginal data density of `sbvar` | Gibbs sampler `fn_gibbsrvar.m` (`lu`, `qr`), Chib's identity | `_ckernels/ms_gibbs.c`, the same operations with the reference LAPACK; Python without it | EXACT | 1 | same; closed form for one variable | none |

## 13c3. Heterogeneous agents (rows added 25 December 2026)

| # | Option / place | Dynare | pydyn now | Current | Target | Evidence | Action |
|---|---|---|---|---|---|---|---|
| HA1 | choices at each point (`time_iteration_*`) | Fortran trust region on the Fischer-Burmeister form, all points in turn | `_ckernels/hank.c`, the same steps; the model's equations run from the preprocessor's generated functions | EXACT | 1 | `tests/test_heterogeneity.py` | none |
| HA2 | calibration (`calibration_*`) | Broyden with bounds, `dgesv` | `heterogeneity.steady.broyden`; Octave mode: reference LAPACK | EXACT | 1 | same | none |
| HA3 | distribution (`forward_*`) | iteration on the transition matrix | `hank.c` | EXACT | 1 | same | none |
| HA4 | responses to news (`solve.m`) | all horizons of all variables in memory | horizon by horizon, only the variables needed; default mode: shocks first, then the grid | EXACT / EQUIV-U | 1 | same | none |
| HA5 | stacked aggregate system | dense `mldivide` | Octave mode: the same; default: substitution of the equations that define one variable, then a smaller dense solve | EXACT / EQUIV-U | 1 | same; `hank_2a` 1e-12 | none |
| HA6 | random path | double loop | Octave mode: the same order; default: convolution | EXACT / EQUIV-U | 1 | same | none |
| HA7 | `rouwenhorst` | Fortran with gfortran's `matmul` and vector `exp` | the same operations up to 30 points; beyond, the library's fused products are not copied (1e-15) | EXACT up to 30 points | 1 | same | none |

## 13d. Balanced growth path (row added 25 December 2026)

| # | Option / place | Dynare | pydyn now | Current | Target | Evidence | Action |
|---|---|---|---|---|---|---|---|
| BG1 | `bgp.write`, the generated `bgpfun` | the text of `+<fname>/bgpfun.m`, run by MATLAB | the same text, interpreted (the model's `dynamic_resid`/`dynamic_g1` from the preprocessor); `pydyn.bgp.bgpfun` for Python (compiled residuals and Jacobian) | EXACT | 1 | `tests/test_bgp.py` | none |

## 13e. DIME sampler

| # | Option / place | Dynare | pydyn now | Current | Target | Evidence | Action |
|---|---|---|---|---|---|---|---|
| D1 | `posterior_sampling_method='dime_mcmc'` | `smc/dime.m`, `logsumexp.m`, `randi`, `chol`, `cov` | `pydyn/dime.py`, statement for statement; Octave's generators and `randi` algorithm | EXACT | 1 | `tests/test_dime.py` | 4 behaviours of Dynare kept and keyed (`dime.AS_DYNARE`) |

## 14. Implicit choices: Octave built-ins and toolbox routines

| # | Routine Dynare calls (where) | Octave's method | pydyn now | Current | Target | Evidence | Action |
|---|---|---|---|---|---|---|---|
| 125 | `rand`, `randn`, `randi`, `randperm` | Mersenne Twister, ziggurat | `pydyn/octave_rng.py`, bit-exact (test) | EXACT | 1 | `tests/test_octave_rng.py` | none |
| 126 | `randg`, `rande` (via `gamrnd`, `betarnd`, `wblrnd` in `prior_draw`) | Octave's unseeded generators | recorded Octave numbers replayed (`pydyn.replay`); without a recording, numpy's `standard_gamma`, no warning (code) | EQUIV-U | 2? | `tests/test_replay.py` | warn when no recording is active (S) Jacob, 15 Dec: category 2, numpy's gamma generator with a once-per-run warning that it is not Octave's stream (batch 2 item 2). |
| 127 | prior draws on the API path (`posterior_moments.prior_draws`, `_prior_draw`, used by `prior_theoretical_moments` without `params`) | `prior_draw.m` (randn / randg-based gamrnd / betarnd) | `prior_sampler.draw` (`@dprior/draw.m`) with an Octave stream (default seed 0; a numpy Generator is wrapped); the gamma-type draws use row 126's generator (test) | EXACT (uniform/normal) / row 126 (the others) | 1 | no coverage | Done on `methods-fixes-1`. |
| 128 | `norminv`, `gaminv`, `betainv`, `chi2inv`, `wblinv` (statistics package): prior bounds, HPD, quantiles | Newton iterations to package tolerances | Octave mode: `pydyn/octave_specfun.py` (bit for bit). Default path: scipy `ppf` (code) | EXACT (Octave mode) / EQUIV-U (default) | 1 / accepted | `tests/test_octave_specfun.py` | none (Jacob's default-path policy) Jacob, 15 Dec: documented, no warning (README, "Two arithmetic modes"; batch 2 item 4). |
| 129 | `quantile` (method 5) | | `forecast.octave_quantile`; `np.quantile(method='hazen')` in Raftery-Lewis (code) | EXACT | 1 | | none |
| 130 | `qz` / `mjdgges`, `schur` + `ordschur` | LAPACK dgges / dgees + dtrsen | scipy LAPACK `dgges`, `schur(sort=...)` (= dgees with select → dtrsen); reference LAPACK in Octave mode (code) | EXACT | 1 | | none |
| 131 | dense `\`, `chol`, `lu`, `qr`, `inv`, `eig`, `svd` | LAPACK (reference BLAS in the Octave build) | numpy/scipy LAPACK on OpenBLAS by default; `pydyn.reflapack`/`lapack_ref` (reference LAPACK) in Octave mode and in cmaes/fmincon (code) | EXACT | 1 | `tests/test_reflapack.py`, `tests/test_octave_la.py` | none |
| 132 | sparse `\` (UMFPACK; Dynare's sim1, lin_solve, solve1 on sparse) | UMFPACK LU | default: SuperLU after singleton elimination (`perfect_foresight._solve_peeled`); Octave mode: Octave's solver port (code) | EQUIV-U (default) / EXACT (Octave mode) | 1 / accepted | `tests/test_pf_singletons_rf7.py`, `tests/test_spqr.py` | none (accepted 8 Dec) Jacob, 15 Dec: documented, no warning (README, "Two arithmetic modes"; batch 2 item 4). |
| 133 | `dmperm` | CSparse | Octave-exact port (`steady.dmperm`) (code) | EXACT | 1 | `tests/test_solve_algo2_rf5.py` | none |
| 134 | `gmres`, `bicgstab`, `ilu` (lin_solve.m, newton_solve.m, robust solve) | Octave's | scipy `gmres`, `bicgstab`, `spilu` (code) | EQUIV-W (stack_solve_algo 2/3) / EQUIV-U (row 36) | 2 | | see rows 26, 36 |
| 135 | `lyapunov_symm` (Schur), `disclyap_fast`, `dlyapchol` | | ports (rows 61, 66, 75, 71, 73, 123) | EXACT | 1 | | Done on `methods-fixes-1`. |
| 136 | `gensylv`, `sylvester3`, `sylvester3a`, Kronecker kernels (`A_times_B_kronecker_C`, `sparse_hessian_times_B_kronecker_C`) | Dynare MEX / .m | Dynare's C++ in the korder library; `analytic_derivation_octave` ports (code) | EXACT | 1 | | none |
| 137 | Gauss-Hermite nodes, unscented / cubature points | `gauss_hermite_weights_and_nodes.m` (eig of Jacobi matrix) etc. | same algorithm (`extended_path_stoch.gauss_hermite`, `nonlinear_filters.unscented_sigma_points`) (code) | EXACT | 1 | | none |
| 138 | Octave `fsolve` (`solve_algo=0`) | fsolve.m | `pydyn/fsolve.py` port, reached through `stack_solve_algo=7`, not through `steady` (row 1) (code) | EXACT where reached | 1 | | row 1 |
| 139 | `fminsearch`, `fminunc`, `fmincon` | Octave / optim 1.6.2 | ports (rows 79, 81, 85) | EXACT | 1 | | none |
| 140 | `fsolve` called by MATLAB code of the .mod file, steady-state files and helpers (interpreter) | Octave fsolve.m | `matlab._fsolve` (interpreter and `rt.multi('fsolve', ...)` of compiled helpers) runs `pydyn/fsolve.py`: `optimset` names TolX, TolFun, MaxIter, MaxFunEvals, Jacobian ('on': the function's second output, interpreter only), FinDiffType, TypicalX, AutoScaling, FunValCheck; outputs `[x, fval, info, output, fjac]`. Non-square systems, `Updating`/`ComplexEqn` on, `OutputFcn`, the MATLAB option names (`FunctionTolerance`...) and complex values are refused (test against Octave 8.4) | EXACT / REFUSED | 1 | `bgp/solow-1/solow`=match; `conditional_variance_decomposition/example3`=match | Done on `methods-fixes-1`. |
| 141 | `fzero` called by MATLAB code (interpreter and compiled helpers) | Octave fzero.m (Alefeld-Potra-Shi) | `matlab._fzero` runs `pydyn/fzero.py`, a statement-by-statement port of Octave 8.4's `fzero.m`, for the interpreter and `rt.multi('fzero', ...)`: the bracketing search from a scalar start, two-point and longer `x0`, `[x, fval, info, output]` with the flags 1, 0, -1, -5, options `TolX`, `MaxIter`, `MaxFunEvals`, `FunValCheck`, `OutputFcn` (a handle) as `optimget` reads them (exact names; `optimset` completes prefixes in any case), `Display` accepted and nothing printed (`fzero` itself prints nothing); refused: a non-scalar function value without `FunValCheck`, a complex or undefined value the interpreter cannot represent (test) | EXACT | 1 | `tests/test_fzero.py`: 31 calls against Octave 8.4, bit for bit, evaluation counts and final bracket equal; no sweep file calls `fzero` from MATLAB code | Done on `ports-fzero-mc6-tarb`. `priors.octave_fzero` is the same port. |
| 142 | `csolve` called by MATLAB code | Dynare csolve.m | `pydyn/csolve.py` with the interpreter's randn stream (code) | EXACT | 1 | | none |
| 143 | other numerical toolbox calls in MATLAB code (`interp1`, `quadgk`, `integral`, `lsqnonlin`, `gamrnd`, ...) | | not provided by the interpreter: unknown functions and the random generators of row 126 stop with `Unsupported` (code) | REFUSED | 3 | | none |

## pydyn extensions (not counted as mismatches)

| Option | What it does | Default |
|---|---|---|
| `pydyn.dynare(steady_state_reuse=...)` | skip a steady-state recalculation when parameters do not affect it (documented shortcut behind an option, per Jacob's rule) | as documented |
| `heteroskedastic_steady_state_gain` | shortcut in the heteroskedastic filter | as documented |
| `order2_solver='korder'` | Dynare's k-order library instead of the default `dyn_second_order_solver` path at order 2 | `'dynare'` |
| `second_order(route=...)`, `order2_solver='dynare'` given | the steps of Dynare's m-file at order 2 also for models with 12 or more states | matrix products there (equal up to rounding) |
| `options_.occbin.likelihood / smoother / simul.max_rule_size` | a regime guess whose decision rules exceed it is a failed evaluation (docs/OBC_ESTIMATION.md) | 1e10; none with `replicate_dynare_bugs` |
| `obc_enkf_start_periods`, `enkf_start_periods` | length of the simulation of the first ensemble at order 2 (docs/OBC_ENKF.md) | 200 |
| `sample(recover=...)`, `mh_recover` after a chain's process died | go on from the draws kept (docs/MH_FILES.md) | off |
| `parallel_workers` | parallel runs | off |
| `PYDYN_SS_WARMSTART=1` | warm-started Newton from the previous steady state | off |
| `PYDYN_FIRST_ORDER=full` | QZ of the full 2n pencil (cross-check) | `reduced` (Dynare's algorithm) |
| `Estimation.mode(method='scipy')` / `mode_compute='scipy'` (API) | pydyn's own scipy optimiser | API only, never under `pydyn.dynare()` |
| `Estimation.mode()` without `mode_compute` (API) | csminwel, with a warning that Dynare's default is newrat | API only |
| `Model.steady_state()` without `solve_algo` (API) | pydyn's own search, polished to 1e-14 (docs/GAPS.md §3) | API only; `pydyn.dynare()` always passes `options_.solve_algo` |
| `replicate_dynare_bugs`, `octave_exact` | reproduce Dynare's bugs; Octave arithmetic | off |

## Counts (current behaviour, one per row; a row with two states counts under its first)

143 rows (rows 1-143; the extensions table is separate).

| Current behaviour | Rows | Which |
|---|---|---|
| EXACT | 101 | all rows not listed below |
| SUBST | 17 | 1, 2, 4, 6, 7, 8, 11, 13, 31, 34, 37, 49, 50, 98, 127, 140, 141 |
| REFUSED | 13 | 12, 17, 29, 44, 74, 77, 84, 89, 90, 101, 108, 124, 143 |
| EQUIV-U | 7 | 24, 36, 71, 73, 123, 126, 132 |
| EQUIV-W | 2 | 26, 134 |
| IGNORED | 0 | one partial case: csminwel `optim('SaveFiles')` in row 94 is accepted with a "no effect" warning; it affects file output only |
| UNREACHED | 0 | row 74 counts under REFUSED; the MATLAB-call path in that row is UNREACHED |
| not yet examined | 2 | 51, 69 |
| being implemented | 1 | 95 (`UseParallel`) |

Rows with a second state:

- EXACT that are also REFUSED for some values: 16, 22, 23, 102, 106, 115, 121.
- REFUSED that are also SUBST: 12.
- EQUIV-U on the default path but EXACT in Octave mode: 24, 73, 128, 132. Row 128 is counted as EXACT.
- Rows 118 and 120 are EXACT only from the module headers and acceptance; their options were not examined one by one.

## Mismatches (current ≠ target), most likely to be hit first

Each entry gives the row, what happens, the fix and its size (S under a day, M one to three days, L more).

1. **`fsolve` called from MATLAB code (row 140): SUBST, target 1.** Steady-state files and helpers that call `fsolve` get
   scipy's MINPACK `hybr` instead of Octave's `fsolve.m`, with only TolFun read. This is the most common case: any
   `_steadystate.m` with `fsolve`.
   - Fix: route `matlab._fsolve` to the existing port `pydyn/fsolve.py`, with the optimset/optimoptions mapping and Octave's exit flags. (M)
   - Status: done on `methods-fixes-1` (actual size: about an hour, the port of `fsolve.m` having been written for item 2; Octave 8.4 reference in `tests/test_matlab.py`).
2. **`steady` with `solve_algo` 0, 1, 3 or 12 (rows 1, 2, 4, 13): SUBST, silent, target 1.** `steady._numerical` sends only
   2/4/9/13/14 to `dynare_solve`, although `dynare_solve` already runs 0 (the fsolve port), 1, 3 and 12. Every other value
   falls to pydyn's own Newton/hybr search. A warning appears only when Newton fails to confirm the root (probe:
   `tools/audit/probe_steady_solve_algo.py`).
   - Fix: dispatch `DYNARE_SOLVE_ALGOS` in `_numerical` (S).
   - Row 17 (`fsolve_options` refused) follows once 0 runs Octave's fsolve: honour it then (S).
   - Status: done, with row 17 (`fsolve_options` honoured).
3. **Purely backward/forward/static perfect foresight with `solve_algo` outside 2/4/9/12/13/14 (row 34): SUBST, silent.**
   `_solve_period` runs its own Newton loop, then scipy `hybr`.
   - Fix: `dynare_solve` for 0/1/3; refuse 5 (Dynare's error) and the unported 6/7/8/10/11 (S).
   - Status: done (`dynare_solve` for every `DYNARE_SOLVE_ALGOS` value, 5 gives Dynare's error, 7/8/10/11 refused; the silent fallback is removed).
4. **`solve_algo` 5 (no bytecode), 6, 7, 8, and 10 without complementarity tags (rows 6, 7, 8, 11): SUBST, silent or misleadingly warned.**
   - Fix 5: Dynare's error (S).
   - Fix 6: port `newton_solve.m` with sparse LU (S/M).
   - Fix 7/8: see Q1 (M).
   - Fix 10: `lmmcp` with infinite bounds (S).
   - Fix 11 without MCP tags: refuse (row 12) (S).
   - Status: 5, 6, 7, 8, 10, 11 done; 10 runs `lmmcp` with infinite bounds, which is what Dynare does (the preprocessor always writes the complementarity conditions), not an error; 7/8: approved as category 2 (Jacob, 15 Dec) and ported, warned once per run.
5. **Smoother with `lik_init=1` and the diffuse `Pstar` on the default path (rows 71, 73): EQUIV-U, target 1.** These use
   `scipy.linalg.solve_discrete_lyapunov`, not `lyapunov_symm` / `compute_Pinf_Pstar`. Every smoother run on the default path
   reaches them. `_stationary_variance` also raises on a unit root, where `lyapunov_symm` projects it out.
   - Fix: always call `kalman.lyapunov_solver` and the `compute_Pinf_Pstar` port (S).
   - Status: done.
6. **Identification Lyapunov solves (row 123): EQUIV-U, target 1.**
   - Fix: `moments.lyapunov_symm`, reusing the Schur factor as Dynare's method 2 does (S).
   - Status: done (`kalman.lyapunov_symm_reuse`).
7. **`aim_solver` (row 50): SUBST, silent.** QZ runs; only `eigval` imitates AIM's.
   - Fix: a warning and a doc note if approved as 2 (S), or a port of AIM (L). See Q3.
8. **`dr=cycle_reduction` / `logarithmic_reduction` under `estimation`, `osr`, `ramsey_policy`, `discretionary_policy` (row 49): SUBST, target 1.**
   QZ runs; only looser tolerances are refused.
   - Fix: pass `reduction=` through to `first_order`, as `stoch_simul` does (M). See Q11.
9. **Robust and singular sparse solves (rows 36, 37): EQUIV-U / SUBST, unwarned.**
   - Fix: a once-per-run warning and doc note if approved (S). See Q2.
10. **Octave's unseeded `randg`/`rande` without a recording (row 126): EQUIV-U.**
    - Fix: warn (S). See Q5.
11. **`fzero` from MATLAB code (row 141): was SUBST (Brent instead of Octave's fzero.m).**
    - Fix: port fzero.m (M).
    - Status: done on `ports-fzero-mc6-tarb` (`pydyn/fzero.py`; EXACT).
12. **`model(block)` with a complex block value (row 31): SUBST (warned).** The stacked Newton re-solves the model.
    - Fix: refuse, or approve (Q8) (S).
13. **`analytic_derivation_mode=-2`, or a model the Hessian port does not cover (row 98): SUBST (warned).**
    - Fix: see Q6 (M).
    - Status: `analytic_derivation_mode=-2` done on `methods-fixes-1` (row 98); models outside the analytic-Hessian port still get the warned numerical derivative of the score.
14. **`lik_init=4/5` (row 74).** Refused in estimation. The MATLAB-call `initial_estimation_checks` path never evaluates the
    likelihood, so `kalman/lik_init/fs2000_lik_init_4/5` and `fs2000_ns_lik_init_5` "match" without exercising the method.
    - Fix: evaluate the likelihood in `fn_initial_estimation_checks` and port or refuse `lik_init` 4/5 (S to M). See Q4.
    - Status: done on `methods-fixes-1` (row 74): ported, the likelihood is evaluated, and the three files' likelihoods now equal Octave 8.4's (tests); their acceptance verdicts are unchanged (match on the same 11 init fields).
15. **REFUSED where a port already exists (target 1): rows 16 (bytecode with `solve_algo` 0/3), 22 (Ramsey steady state with
    0/1/2/3/12), 101 (`osr` `opt_algo` 2/5/10/101), 102 (TaRB block `mode_compute` other than 4), and the backward-model
    `solve_algo` refusals (`backward.py`).**
    - Fix: wire the existing ports (S each).
    - Status: bytecode 0/3, Ramsey steady state, `osr` 2/101 and the backward-model refusals done; `osr` 5/10 already give Dynare's own error. TaRB `mode_compute` other than 4: done (1, 2, 3, 5, 6, 7, 8, 9, 10, 101; the others refused).
16. **Prior draws on the plain API (row 127): SUBST (inverse-CDF sampling).** `pydyn.dynare()` already uses Dynare's draws.
    - Fix: use `prior_sampler.draw` (S).
    - Status: done.
17. **Documentation only.**
    - `extended_path.py`'s docstring still describes Newton+LU (row 42) (S).
    - `option_policy` calls the PFWEE iterative-solver tuning options "harmless" although they are honoured (row 40) (S).
    - Status: both done.
18. **Not yet examined.**
    - `aim_solver` with order ≥ 2 (row 51): should give Dynare's error.
    - `use_univariate_smoother_if_singularity_is_detected` (row 69).

## Questions for Jacob

1. **`solve_algo` 7/8 (row 8).** Approve scipy `gmres`/`bicgstab` with `spilu` (Octave `ilu` options) as category 2, warned,
   as for `stack_solve_algo` 2/3? Or refuse them? No Dynare test uses them for a steady state; under `stack_solve_algo=7`
   they are already refused.
2. **`robust_lin_solve` and the singular-matrix `A\b` fallback (rows 36, 37).** Approve as category 2 with a warning?
   `deterministic_simulations/Irreversible_investment*` match and reach these paths, so refusing would turn two matching
   files into refusals.
3. **`aim_solver` (row 50).** Approve QZ as category 2 with a warning (AIM and QZ give the same unique stable solution;
   `eigval` already imitates AIM's), or port AIM (`dynAIMsolver1`, `SPAmalg`: large)? No compared test uses it.
4. **`lik_init` 4/5 (row 74).** Port them or keep refused? Should the MATLAB-call `initial_estimation_checks` evaluate the
   likelihood as Dynare does? If it does and 4/5 stay refused, `kalman/lik_init/fs2000_lik_init_4`, `fs2000_lik_init_5` and
   `fs2000_ns_lik_init_5` change from match to refused.
5. **Octave's unseeded `randg`/`rande` (row 126).** Dynare itself cannot be repeated here. Approve numpy's gamma generator
   as category 2, with a warning when no recording is replayed?
6. **`analytic_derivation_mode=-2` and models outside the analytic-Hessian port (row 98).** Keep the warned numerical
   derivative of the analytic score as category 2, port Dynare's `hessian_sparse` path, or refuse?
7. **`mode_compute=6` (gmhmaxlik, row 84).** Ported (decided: port) on `ports-fzero-mc6-tarb`; see row 84.
8. **`model(block)` with complex block values (row 31).** Refuse, or approve the warned stacked-Newton re-solve as category 2?
9. **Fixing the steady-state dispatch (mismatch 2) changes the method behind two matching files:**
   `steady_state/ramst_solve_algo_0` (then Octave's fsolve port) and `decision_rules/third_order/FV2011` (`solve_algo=3`,
   then csolve). Their verdicts could move at the last digits. OK to proceed?
10. **Default-path equivalents already accepted** (rows 24, 128, 132: SuperLU vs UMFPACK, scipy quantiles; exact in Octave
    mode). Should they also get a once-per-run note, or stay silent as now?
11. **`dr=cycle/logarithmic_reduction` in `estimation`/`osr`/`ramsey_policy`/`discretionary_policy` (row 49).** Port, by
    running the reduction there as `stoch_simul` does? Or approve QZ as category 2 with a warning? Looser tolerances are
    refused already.

## 13f. Online sampler (Liu and West)

| # | Method or option | Dynare | pydyn | Class | Octave mode | Evidence | Note |
|---|---|---|---|---|---|---|---|
| O1 | `posterior_sampling_method='online'`, orders 1-2 | `online/online_auxiliary_filter.m`, `solve_model_for_online_filter.m` | `pydyn/online.py`, statement for statement | EXACT | 1 | `tests/test_online.py` | 5 behaviours of Dynare kept and keyed (`online.AS_DYNARE`) |
| O2 | the same at order 3 | the same, k-order solver | the same | EXACT up to the solver's rounding | 1 | `tests/test_online.py` (1.2e-14) | last bits of the order-3 solver; resampling amplifies them on larger models (`docs/ONLINE.md`) |
