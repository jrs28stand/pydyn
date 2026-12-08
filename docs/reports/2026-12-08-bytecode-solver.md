# Dynare's bytecode solver in pydyn (8 Dec 2026)

Task: `model(bytecode)` and `model(block, bytecode)` models are simulated and have their steady states solved by Dynare's bytecode MEX
file, not by pydyn's solvers. Trigger: `deterministic_simulations/rbc_det5` was 5.3e-5 from Dynare because Dynare runs its block Newton
and pydyn ran a stacked Newton (traced in the earlier report: both stop under `dynatol.f` = 1e-5, along different iterates).

## What was built

- `korder/build.sh` compiles Dynare 7.2's `mex/sources/bytecode` (about 7,700 lines of C++: `Interpreter.cc`, `Evaluate.cc`,
  `Mem_Mngr.cc`, `BasicSymbolTable.cc`, `bytecode.cc`) unchanged into `libpydyn_korder.so`: `-std=gnu++20 -O3` (Dynare's flags),
  entry point renamed with `-DmexFunction=pydyn_mex_bytecode`, linked with `-lumfpack`. Without `umfpack.h` the step is skipped and
  the library is built as before.
- `korder/bytecode_stub/mex.h` (the MEX declarations the sources use, mapped as Octave's `mex.h` maps them) and
  `korder/bytecode_stub/octave/quit.h` (`OCTAVE_QUIT` empty).
- `korder/mex_capi.cc` gained what the sources call: `mxMalloc/Calloc/Realloc`, `mxGetFieldNumber/ByNumber`, `mxSetFieldByNumber`,
  `mxAddField`, struct arrays, `mxGetString`, `mxDuplicateArray`, `mexWarnMsgTxt`, `mexEvalString`, a variadic `mexPrintf`
  (`pydyn_mexPrintf`; the Fortran files keep the plain one) and `mexCallMATLAB` (native `svd`, used by `Singular_display`; every other
  MATLAB function is refused). The entry `pydyn_mex_bytecode` is a weak symbol in the dispatch table.
- `pydyn/korder.py`: `mex_call` takes strings, lists of strings (cells) and returns struct arrays; `printed_to=` collects `mexPrintf`.
- `pydyn/bytecode.py`: builds the `M_` and `options_` structs with the fields the MEX file reads, has the preprocessor write
  `<name>/model/bytecode/...` in a scratch folder (`onlymodel` run on the macro-expanded source, removed at exit), and wraps the calls:
  `simulate`, `residuals`, `static_solve`, `static_evaluate`, `static_residual`, `steady_state_solve`, `dynamic_jacobian`, `print_model`.
- Wiring: `perfect_foresight._Sim._core_bytecode` (perfect_foresight_solver_core.m), `steady._numerical` and `steady.static_residuals`
  (evaluate_steady_state.m, evaluate_static_model.m), `optimal_policy` (dyn_ramsey_static.m), `perturbation.first_order`
  (stochastic_solvers.m order 1), `extended_path.core`, `matlab.py` (`print_bytecode_static_model`, `print_bytecode_dynamic_model`),
  `blocks.model_block_options` (now also reads `model_options(...)`).

## What runs where

| piece | where |
|---|---|
| block Newton, Markowitz sparse elimination, UMFPACK stacked solve, line search (`stack_solve_algo` 4), static `solve_algo` 5 and 6, residual/Jacobian evaluation of `.cod` code | Dynare's MEX file, in-process |
| `dynare_solve` for the other static algorithms (1, 2, 4, 9, 12, 13, 14), the per-block loop of `evaluate_steady_state.m` | pydyn's port of the MATLAB code, calling the MEX file for residuals and Jacobians |
| `perfect_foresight_solver.m` homotopy, terminal steady state, `compute_maxerror` norm | pydyn (as before); `maxerror` uses the MEX `evaluate` |
| nothing is hand-ported from the C++ | |

## Refusals (never replaced by pydyn's solver)

`stack_solve_algo` 2, 3 and `solve_algo` 7, 8 (MATLAB `ilu`, `gmres`, `bicgstab` callbacks); `stack_solve_algo` 1, 6 (Dynare runs
`sim1_lbj.m`, or `solve_block_decomposed_problem.m` with `block`: not ported for bytecode); `solve_algo` 0, 3, 10, 11 (not in pydyn's
`dynare_solve`); external functions in the model (callback into MATLAB); a library without the bytecode MEX file.
Reproduced Dynare errors: `linear_approximation`, `endogenous_terminal_period`, controlled paths, `stack_solve_algo` 8 to 10 with
bytecode; `stack_solve_algo=7` fails inside the MEX file (a failed simulation, as in Dynare); `varexo_det` in a static evaluation fails
in the MEX file ("exogenous deterministic not supported"), as in Dynare.

## Options now acted on

`markowitz`, `minimal_solving_periods` (`perfect_foresight_solver`; `markowitz` also from `steady`), `steady_markowitz`
(`simul.steady_markowitz`: set as `markowitz` for the terminal steady-state computation, as `perfect_foresight_solver.m` does; default 0.5). For bytecode
models `dynatol.f` defaults to Dynare's 1e-5.

## Evidence

Acceptance, Octave mode (replicate_dynare_bugs) and `--numpy-path`, after the change (baseline: `/home/claude/sweep_wb/_verdicts.json`):

| file | baseline | now (both modes) |
|---|---|---|
| `deterministic_simulations/rbc_det1`, `rbc_det2` | match | match |
| `rbc_det3`, `rbc_det4` | match, relaxed to 9.4e-7 and 1.2e-5 | match, no relaxation |
| `rbc_det5` | wrong, 5.3e-5 | match |
| `rbc_det_exo_lag_2a`, `2c` | match | match (2c in the same run as 2a, which it loads) |
| `rbc_det4_endval_initval_xfail` | xfail | xfail |
| `block_bytecode/ireland`, `ep/rbc_bytecode`, `stat_functions/ramst_normcdf_and_friends_bytecode`, `optimal_policy/neo_ramsey_det_bytecode`, `steady_state_operator/bytecode_test` | match | match |

`block_bytecode/example1_varexo_det_bytecode` has no Dynare reference (the sweep's reference run failed); pydyn now stops in the MEX file
with Dynare's own message. `block_bytecode/ls2003` is a macro-parameterised driver (no reference); run by hand for block 0/1 with
bytecode, `solve_algo` 1 to 9 and `stack_solve_algo` 0 to 7: paths within 8e-6 (block) and 1e-9 (no block) of the non-bytecode run
(Dynare's driver tolerates 2 `dynatol.x`), with the refusals above where listed. `tests/test_bytecode.py`: 22 tests (rbc_det5 against
Octave's values to 1e-11 relative, refusals, options reaching the MEX file, static solvers, no fallback).

## Open items

- The effect of `markowitz` and `minimal_solving_periods` on the iterates is passed through, not separately compared with an Octave run
  with non-default values (the tests check that the values reach the MEX file).
- `model_diagnostics`, discretionary-policy residual checks and `simul` of backward models do not go through the MEX file.
- `stack_solve_algo` 1, 6 and the iterative algorithms are refused, not ported.
- Bit-for-bit agreement with Octave depends on the system UMFPACK/BLAS being Octave's; the rbc files agree without relaxation here.
- Interrupts (Ctrl-C) are not seen while the MEX file runs.
